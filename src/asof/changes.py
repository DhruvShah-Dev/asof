"""What changed between two versions. The differences come from an exact comparison, never from a language model."""
import re
from difflib import SequenceMatcher

from .align import align
from .parse import OMITTED
from .store import sha

TOKEN = re.compile(r"\w+(?:[.,]\d+)*|[^\w\s]|\s+")
CONTEXT = 12


def norm(t):
    """Ignore differences nobody can see: spacing and curly or straight quotes."""
    return re.sub(r"\s+", " ", t.translate(str.maketrans("“”‘’–—", "\"\"''--"))).strip()


def word_diff(old, new):
    """[(op, old words, new words)] covering both texts exactly."""
    a, b = TOKEN.findall(old), TOKEN.findall(new)
    out = []
    # Compare line by line first, then word by word inside changed lines. Much faster on long clauses.
    la, lb = old.splitlines(keepends=True), new.splitlines(keepends=True)
    if len(a) + len(b) > 1500 and len(la) > 3 and len(lb) > 3:
        for op, i1, i2, j1, j2 in SequenceMatcher(None, la, lb, autojunk=False).get_opcodes():
            x, y = "".join(la[i1:i2]), "".join(lb[j1:j2])
            if op == "replace" and len(TOKEN.findall(x)) + len(TOKEN.findall(y)) < 6000:
                out += _words(TOKEN.findall(x), TOKEN.findall(y))
            else:
                out.append((op, x, y))
        return out
    return _words(a, b)


def _words(a, b):
    raw = [(op, "".join(a[i1:i2]), "".join(b[j1:j2])) for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes()]
    out = []  # join edits separated only by a space, so "14 days" -> "7 working days" reads as one edit
    for op, x, y in raw:
        if out and op != "equal" and out[-1][0] != "equal":
            out[-1] = ("replace", out[-1][1] + x, out[-1][2] + y)
        elif len(out) > 1 and op != "equal" and out[-1][0] == "equal" and not out[-1][1].strip() and out[-2][0] != "equal":
            gap = out.pop()[1]
            out[-1] = ("replace", out[-1][1] + gap + x, out[-1][2] + gap + y)
        else:
            out.append((op, x, y))
    return [("insert" if not x else "delete" if not y else op, x, y) if op != "equal" else (op, x, y) for op, x, y in out]


def hunks(old, new, context=CONTEXT):
    """Each edit with a few words either side: [{'before','old','new','after'}]."""
    d, out = word_diff(old, new), []
    for k, (op, x, y) in enumerate(d):
        if op == "equal" or norm(x) == norm(y):
            continue
        before = " ".join(d[k - 1][1].split(" ")[-context:]) if k and d[k - 1][0] == "equal" else ""
        after = " ".join(d[k + 1][1].split(" ")[:context]) if k + 1 < len(d) and d[k + 1][0] == "equal" else ""
        out.append({"before": before, "old": x, "new": y, "after": after})
    return out


def passages(old, new, context=30, limit=1500):
    """The edits as (before, after) passages: unchanged words far from any edit become "…", and long texts are cut between edits."""
    d = [(op == "equal" or norm(x) == norm(y), x, y) for op, x, y in word_diff(old, new)]
    if all(same for same, _, _ in d):
        return []
    out, a, b, edited = [], "", "", False

    def close():
        nonlocal a, b, edited
        if edited:
            out.append((a.strip(), b.strip()))
        a, b, edited = "", "", False

    for i, (same, x, y) in enumerate(d):
        if not same:
            a, b, edited = a + x, b + y, True
            continue
        w = x.split(" ")
        first, last = i == 0, i == len(d) - 1
        if len(w) <= (1 if first or last else 2) * context:
            a, b = a + x, b + y
            continue
        head, tail = "" if first else " ".join(w[:context]) + " …", "" if last else "… " + " ".join(w[-context:])
        a, b = a + head, b + head
        if max(len(a), len(b)) > limit * 0.6:
            close()
        elif not first and not last:
            a, b = a + " ", b + " "
        a, b = a + tail, b + tail
    close()
    return out


DEFINED = re.compile(r"[\"“]([^\"”\n]{2,60})[\"”]\s*(?:,[^.\n]{0,80},\s*)?(?:means|has the (?:same )?meaning|includes?|is|are|refers? to|starts?|begins?|runs?|covers?)\b"
                     r"|\((?:the |an? |our |your |each,? an? |together,? )?[\"“]([^\"”\n]{2,60})[\"”]\)"
                     r"|‘([^’\n]{2,60})’\s*(?:means|has the meaning|includes)\b", re.I)


def definitions(text):
    """{term: the line that defines it}, with any (a), (b) lines that follow."""
    out, lines = {}, text.split("\n")
    for i, line in enumerate(lines):
        for m in DEFINED.finditer(line):
            body = [line]
            for nxt in lines[i + 1:i + 12]:
                if DEFINED.search(nxt) or not re.match(r"^\s*(\([a-z]+\)|[-•*]|and\b|or\b)", nxt):
                    break
                body.append(nxt)
            out[(m[1] or m[2] or m[3]).strip().lower()] = "\n".join(body)
    return out


REF = re.compile(r"\b(?:sections?|clauses?|articles?|paragraphs?|rules?)\s+(\d+(?:\.\d+)*[A-Z]{0,3})\b(?!\s*(?:\([^)]*\)\s*)*(?:of|to)\s+(?!this\b|these\b))", re.I)


def uses(term, text):
    return re.search(rf"(?<!\w){re.escape(term)}(?:s|es)?(?!\w)", text, re.I)


def compare(old, new):
    """Direct and indirect changes between two lists of clauses."""
    pairs, out, untouched = align(old, new), [], []
    for o, n in pairs:
        if o is None or n is None:
            c = n or o
            out.append({"kind": "added" if o is None else "removed", "old": o, "new": n,
                        "removed": "" if o is None else c["text"], "added": "" if n is None else c["text"]})
            continue
        gone = n["text"] == OMITTED != o["text"]
        if gone or o["text"] == OMITTED != n["text"]:
            out.append({"kind": "removed" if gone else "added", "old": o, "new": n, "removed": o["text"] if gone else "", "added": "" if gone else n["text"]})
            continue
        h = hunks(o["text"], n["text"]) if o["text"] != n["text"] else []
        head = norm(o["heading"]) != norm(n["heading"])
        if h or head:
            out.append({"kind": "modified", "old": o, "new": n,
                        "removed": " … ".join([o["heading"]] * head + [x["old"].strip() for x in h if x["old"].strip()]),
                        "added": " … ".join([n["heading"]] * head + [x["new"].strip() for x in h if x["new"].strip()])})
            continue
        if o["number"] != n["number"]:
            out.append({"kind": "renumbered", "old": o, "new": n, "removed": o["number"], "added": n["number"]})
        untouched.append((o, n))
    direct = list(out)
    for c in direct:
        if c["kind"] in ("renumbered",):
            continue
        a, b = definitions(c["old"]["text"]) if c["old"] else {}, definitions(c["new"]["text"]) if c["new"] else {}
        terms = [t for t in a | b if norm(a.get(t, "")) != norm(b.get(t, ""))]
        num = (c["new"] or c["old"])["number"]
        for o, n in untouched:
            t = next((t for t in terms if uses(t, n["text"])), None)
            if t:
                out.append({"kind": "indirect", "old": o, "new": n, "removed": a.get(t, ""), "added": b.get(t, ""), "via": c,
                            "reason": f"The wording here is the same, but the meaning of “{t}” changed in {_name(c['new'] or c['old'])}."})
            elif num and c["old"] and num in REF.findall(n["text"]):
                out.append({"kind": "indirect", "old": o, "new": n, "removed": c["removed"], "added": c["added"], "via": c,
                            "reason": f"The wording here is the same, but it relies on {_name(c['new'] or c['old'])}, which changed."})
    return out


def _name(c):
    return f"clause {c['number']}" + (f" ({c['heading']})" if c["heading"] else "") if c["number"] else f"“{c['heading'] or c['path']}”"


def build(store, doc_id, labeller=None):
    """Compare each version with the next and save the results. labeller(old text, new text) -> (label, confidence)."""
    vs = [v for v in store.versions(doc_id) if v["effective_from"]]
    if store.one("select 1 x from changes where doc_id=?", doc_id):
        return
    with store.db:
        for a, b in zip(vs, vs[1:]):
            ids, found = {}, compare(store.clauses(a["id"]), store.clauses(b["id"]))
            for c in found:
                o, n = c["old"], c["new"]
                label, conf = None, None
                if c["kind"] in ("added", "removed"):
                    label = "rule change"
                elif c["kind"] == "renumbered":
                    label = "wording only"
                elif c["kind"] == "modified" and labeller:
                    label, conf = labeller(o["text"], n["text"])
                elif c["kind"] == "indirect":
                    label = "possible effect"
                cl = n or o
                body = f"{cl['number']} {cl['heading']} {c['kind']} added: {c['added']} removed: {c['removed']}"
                key = sha(body) if c["kind"] != "indirect" else None
                cid = store.db.execute("""insert into changes(doc_id,from_version,to_version,old_clause,new_clause,kind,removed,added,label,confidence,hash,via,reason)
                    values(?,?,?,?,?,?,?,?,?,?,?,?,?)""", (doc_id, a["id"], b["id"], o and o["id"], n and n["id"], c["kind"], c["removed"], c["added"],
                                                          label, conf, key, ids.get(id(c.get("via"))), c.get("reason"))).lastrowid
                ids[id(c)] = cid
                if key:
                    store.db.execute("insert into changes_fts(rowid,text) values(?,?)", (cid, f"{cl['path']} {body}"))
