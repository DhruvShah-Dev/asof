"""Split a document into numbered clauses, keeping the wording exactly as written."""
import io
import re
from dataclasses import dataclass

LINK = re.compile(r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(((?:[^()\s]|\([^()]*\))+)(?:\s+\"[^\"]*\")?\)")
MARKER = re.compile(r"\[[A-Z]\d+\]\(#commentary[^)]*\)")
EXTENT = r"(?:U\.K\.|E\+W\+S\+N\.I\.|E\+W\+S|E\+W\+N\.I\.|E\+W|S\+N\.I\.|N\.I\.)"
NOTE_HEAD = re.compile(r"^(Textual Amendments|Commencement Information|Modifications etc\..*|Marginal Citations|Subordinate Legislation Made|Editorial Information|Extent Information|Prospective)$")
NOTE_LINE = re.compile(r"^(?:\[[A-Z]\d+\]\(#reference|[CIMPEXF]\d+\s*(?:\[|S\.|Ss\.|Sch|Pt|Act|Words|Word|Para|Cross|Entry|Entries|Heading|By |\d))")


OMITTED = "(omitted: this clause no longer has any text)"


@dataclass
class Clause:
    number: str
    heading: str
    path: str
    text: str
    notes: str = ""

    @property
    def label(self):
        return " ".join(x for x in (self.number, self.heading) if x) or self.path or "Opening text"


class ParseError(ValueError):
    pass


def read_file(name, raw):
    """Bytes to text. Text files and Word and PDF files with real text; never a scan."""
    ext = name.lower().rsplit(".", 1)[-1]
    if ext in ("md", "txt", "markdown"):
        for enc in ("utf-8-sig", "cp1252"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        raise ParseError(f"{name}: could not read the text.")
    if ext == "docx":
        import docx
        lines = []
        for p in docx.Document(io.BytesIO(raw)).iter_inner_content():
            if hasattr(p, "rows"):
                lines += [" | ".join(c.text.strip() for c in r.cells) for r in p.rows]
                continue
            lvl = re.match(r"Heading (\d)", p.style.name if p.style else "")
            lines.append(("#" * int(lvl[1]) + " " if lvl and p.text.strip() else "") + p.text)
        return "\n\n".join(lines)
    if ext == "pdf":
        from pypdf import PdfReader
        pages = [pg.extract_text() or "" for pg in PdfReader(io.BytesIO(raw)).pages]
        text = "\n".join(pages)
        if len(text.strip()) < 40 * max(1, len(pages)):
            raise ParseError(f"{name}: this PDF looks like a scan with no readable text. Please add a text version.")
        return text
    raise ParseError(f"{name}: use a .md, .txt, .docx or .pdf file.")


def plain(s):
    s = MARKER.sub("", s)
    for _ in range(3):
        s = LINK.sub(r"\1", s)
    s = s.replace("**", "").replace("__", "")
    s = re.sub(rf"(?<=[\w\].;:,)—”…]){EXTENT}(?=\s*$|\s*[A-Z“‘\[(…])", " ", s)
    s = re.sub(rf"^{EXTENT}\s*", "", s)
    return re.sub(r"[ \t]+", " ", s).strip()


def is_legislation(text):
    return "legislation.gov.uk" in text[:800]


def _legislation(text):
    """Text from legislation.gov.uk. Editors' notes describe later amendments, so they are kept apart from the law itself."""
    body = text.split("\n---\n", 1)[-1]
    # Markers can wrap a clause number, such as [[F5](...)42AFurther provision
    out, heads, cur, in_note = [], {}, None, False

    def start(number, heading):
        nonlocal cur
        cur = {"number": number, "heading": heading, "path": " > ".join(h for _, h in sorted(heads.items())), "text": [], "notes": []}
        out.append(cur)

    schedule = bool(re.match(r"#[^\n]*Schedule", text))
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        if NOTE_HEAD.match(plain(line)) or re.match(r"^(Valid from|Prospective)\b", plain(line)):
            in_note = True
            if cur is not None and not NOTE_HEAD.match(plain(line)):
                cur["notes"].append(plain(line))
            continue
        h = re.match(r"^(#{1,6})\s+(.*)", line)
        if h and re.match(r"^\W*[“\"]", plain(h[2])) and not re.match(r"^\W*“[^”]+”(?:$|\s+and\b)", plain(h[2])):
            line, h = h[2], None  # a heading quoted inside an amendment is part of the text
        if NOTE_LINE.match(line) and not h:
            if cur is None:
                start("", "")
            cur["notes"].append(plain(line))
            continue
        if h:
            in_note = False
            lvl, t = len(h[1]), re.sub(r"[\[\]]", "", plain(h[2])).strip()
            t = re.sub(rf"{EXTENT}$", "", t).strip()
            m = re.match(r"^(\d+[A-Z]{0,4}\d*[A-Z]{0,3})(?=[^\d\s.,)]|\s|\.)\s*(.*)$", t)
            if m and not re.match(r"^(Part|Chapter)", t, re.I):
                for k in [k for k in heads if k >= lvl]:
                    del heads[k]
                num, rest = split_number(m[1], m[2])
                start(num, rest)
            else:
                for k in [k for k in heads if k >= lvl]:
                    del heads[k]
                t = re.sub(r"^((?:Part|Chapter)\s+\w+?)(?=[A-Z][a-z])", r"\1 ", t, flags=re.I)
                heads[lvl] = t
                cur = None
            continue
        t = plain(line)
        t = re.sub(r"[\[\]]", "", t).strip()
        if not t:
            continue
        # In schedules a paragraph starts with its number and no heading: "6(1)The scheme must..."
        gap = r"|\s+[A-Z“‘]" if re.match(rf"^\[*\d+[A-Z]*{EXTENT}", MARKER.sub("", line)) else ""
        m = re.match(rf"^(\d+[A-Z]{{0,4}})(?=\(\d|[A-Z“‘]|\s*\.\s*\.{gap})(.*)$", t)
        if m and (schedule or cur is None):
            num, rest = split_number(m[1], m[2])
            start(num, heads[max(heads)] if heads and len(heads) > 1 else "")
            t = rest
        if cur is None:
            start("", heads[max(heads)] if heads else "")
        t = re.sub(r"(?:\s*[.…]){4,}", " (omitted)", re.sub(rf"{EXTENT}$", "", t)).strip()
        cur["text"].append(t)
    res = []
    for c in out:
        body_ = "\n".join(x for x in c["text"] if x)
        if re.fullmatch(r"[\s.…\-UK]*(\(omitted\))?", body_):
            body_ = ""
        if body_ or c["number"]:
            res.append(Clause(c["number"], c["heading"], c["path"], body_ or OMITTED, "\n".join(c["notes"])))
    return res


def split_number(num, rest):
    """'29P' + 'rocessing' is section 29, 'Processing'. '42AF' + 'urther' is 42A, 'Further'."""
    if rest and rest[0].islower() and num[-1].isalpha():
        return num[:-1], num[-1] + rest
    m = re.match(r"^(\d+[A-Z]*?)(A)$", num)
    if m and rest.startswith(" ") and rest[1:2].islower():  # "44A company" is 44, "A company"
        return m[1], "A" + rest
    return num, rest.strip()


NUM = r"(?:(?:section|clause|article|rule|§)\s*)?(\d+(?:\.\d+)*[A-Za-z]?|[IVXL]+(?=\.))"
HEAD_NUM = re.compile(rf"^{NUM}[.):]?\s+(.*)$", re.I)
LINE_NUM = re.compile(r"^(?:(?:section|clause|article|rule|§)\s*)?(\d+(?:\.\d+)*)[.):]?\s+(\S.*)$", re.I)


def _general(text):
    out, heads, cur = [], {}, None

    def start(number, heading):
        nonlocal cur
        cur = {"number": number, "heading": heading, "path": " > ".join(h for _, h in sorted(heads.items())), "text": []}
        out.append(cur)

    fence = False
    last = (0,)
    for line in text.splitlines():
        s = line.rstrip()
        if s.strip().startswith("```"):
            fence = not fence
        h = None if fence else re.match(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*$", s)
        if h:
            lvl, t = len(h[1]), plain(h[2])
            for k in [k for k in heads if k >= lvl]:
                del heads[k]
            m = HEAD_NUM.match(t)
            start(m[1] if m else "", m[2].strip() if m else t)
            heads[lvl] = t
            continue
        t = plain(s)
        if not t:
            continue
        m = None if fence else LINE_NUM.match(t)
        if m:
            key = tuple(int(x) for x in m[1].split("."))
            # A new clause only if it carries on the numbering, so "30 days after booking" or a list inside a clause does not split it.
            nested = cur is not None and cur["number"] and "." in m[1] and m[1].startswith(cur["number"].split(".")[0] + ".")
            follows = nested or (len(key) == 1 and not (cur and cur["heading"] and "." not in m[1] and cur["number"]) and key[0] == last[0] + 1) or (len(key) > 1 and key > last and key[0] - last[0] in (0, 1))
            if follows and re.match(r"^\S*\d[.):]\s|^(section|clause|article|rule|§)|^\d+(\.\d+)+\s", t, re.I) and not (cur and cur["number"] == "" and cur["heading"] and len(key) == 1):
                last = key
                rest = m[2]
                short = len(rest) < 70 and not re.search(r"[.;:,]$", rest) and not re.search(r"\b(must|may|will|is|are|shall)\b", rest)
                start(m[1], rest if short else (HEAD_NUM.sub(r"\2", heads[max(heads)]) if heads else ""))
                if not short:
                    cur["text"].append(rest)
                continue
        if cur is None:
            start("", "")
        cur["text"].append(t)
    return [Clause(c["number"], c["heading"], c["path"], "\n".join(c["text"])) for c in out if c["text"]]


def parse(text):
    text = text.replace("\r\n", "\n").replace("\u00a0", " ")
    clauses = _legislation(text) if is_legislation(text) else _general(text)
    if not clauses:
        raise ParseError("No readable text was found.")
    return clauses


def title(text, filename=""):
    m = re.search(r"^#\s+(.+)$", text, re.M)
    if m:
        t = plain(m[1])
        return t.replace(" - ", " ") if is_legislation(text) else t
    return re.sub(r"[_-]+", " ", filename.rsplit(".", 1)[0]).strip() or "Document"


def pieces(text, size=1100):
    """Cut a long clause at line breaks for searching. Every piece is an exact run of lines."""
    out, cur = [], ""
    for line in text.split("\n"):
        while len(line) > size:
            cut = line.rfind(" ", 0, size)
            cut = cut if cut > 200 else size
            if cur:
                out.append(cur)
                cur = ""
            out.append(line[:cut])
            line = line[cut:].lstrip()
        if cur and len(cur) + len(line) + 1 > size:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n{line}" if cur else line
    return out + ([cur] if cur else [])
