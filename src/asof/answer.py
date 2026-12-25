"""Build answers from stored text. Every quote is copied from the database, so it cannot be invented."""
import re

from .align import shingles, similarity
from .changes import norm, passages, word_diff
from .dates import nice
from .retrieve import focus, sub_block, sub_ref, words


def refuse(message, status="refused"):
    return {"status": status, "answer": message, "quotes": [], "changes": [], "notes": []}


def which(picks):
    d, v = picks[0]
    return f"{d['name']}, {v['label']}" if len(picks) == 1 else "the versions that applied"


def number_lines(hits):
    """Numbered lines for the model, grouped by clause. Returns {number: line} and the text."""
    lines, out, n = {}, [], 0
    for h in hits:
        out.append(f"## {h['doc']} | version {h['label']}, in force from {h['effective_from']} | {h['number']} {h['heading']}".rstrip())
        for t in h["text"].split("\n"):
            n += 1
            lines[n] = {"text": t, "chunk": h}
            out.append(f"[{n}] {t}")
    return lines, "\n".join(out)


CITE = re.compile(r"\s*\(?(?:\b(?:(?:under|in|see|per)\s+)?lines?\s*)?\[(\d+)\](?:\s*(?:,|and)\s*\[(\d+)\])*\)?")


def used_lines(out, lines):
    """The lines the model listed, plus any it cites only inside its answer."""
    cited = [int(x) for m in CITE.finditer(out.answer) for x in re.findall(r"\[(\d+)\]", m.group(0))]
    return [lines[i] for i in dict.fromkeys([*out.lines, *cited]) if i in lines]


def tidy(text, drop_history=False):
    text = CITE.sub("", text).strip()
    if drop_history:  # what changed later is worked out by code, so the model's own remarks about it are dropped
        kept = [x for x in re.split(r"(?<=[.!?])\s+", text) if not re.search(r"\bno (?:later )?changes?\b|\bhas not changed\b|\bchanged? since\b", x, re.I)]
        text = " ".join(kept) or text
    return re.sub(r"^(?:based on|according to) the (?:provided |given )?(?:lines|text|document text|document|clauses?)[^,]{0,30},\s*(\w)", lambda m: m[1].upper(), text, flags=re.I)


def lead(store, version_ids, mentions):
    """Name the version first, in words written by code."""
    if not mentions or len(version_ids) != 1:
        return ""
    v = store.one("select v.*, d.name doc from versions v join documents d on d.id=v.doc_id where v.id=?", version_ids[0])
    when = re.sub(r"^(?:in|on|since|during|for|before|after|year)\s+", "", mentions[0].raw, flags=re.I)
    word = "On" if mentions[0].exact or len(mentions[0].options) > 1 else "In"
    return f"{word} {when}, the version in force was the one from {nice(v['effective_from'])}. "


def quotes(store, used):
    by = {}
    for u in used:
        by.setdefault(u["chunk"]["clause_id"], []).append(u["text"])
    out = []
    for cid, texts in by.items():
        c = store.one("""select l.*, v.label, v.effective_from, d.name doc from clauses l join versions v on v.id=l.version_id
                         join documents d on d.id=v.doc_id where l.id=?""", cid)
        order = sorted(dict.fromkeys(texts), key=c["text"].find)
        out.append({"doc": c["doc"], "version": c["label"], "version_id": c["version_id"], "effective_from": c["effective_from"], "clause_id": cid,
                    "number": c["number"], "heading": c["heading"], "text": "\n".join(order), "full": c["text"]})
    return out


def _numbers(t):
    t = re.sub(r"\(\w{1,4}\)", " ", t)
    return {re.sub(r"[,\s]", "", x).rstrip(".").lstrip("0") or "0" for x in re.findall(r"\d[\d,]*(?:\.\d+)?", t)}


def unsupported_numbers(answer, source):
    """Figures in the answer that appear nowhere in what the model was shown."""
    return sorted(_numbers(answer) - _numbers(source) - {"1", "2", "3"})


SCOPE = re.compile(r"\b(?:appl(?:y|ies|ied)|effective|governed by|remains? subject)\b[^.\n]*\b(?:made|entered into|purchased|bought|signed|booked|bookings?|placed|issued|contracts?|orders?|existing)\b", re.I)
WHEN = re.compile(r"\b(?:on or after|on or before|before|after|prior to|existing|from)\b", re.I)


def scope(store, version_id, today=None):
    """Sentences saying who a version covers, such as 'applies to bookings made on or after 1 June'. Later versions count too."""
    v = store.one("select * from versions where id=?", version_id)
    out = []
    for w in store.versions(v["doc_id"]):
        if (w["effective_from"] or "") < (v["effective_from"] or ""):
            continue
        for c in store.clauses(w["id"]):
            if len(c["text"]) > 20000:
                continue
            for sent in re.split(r"(?<=[.;])\s+|\n", c["text"]):
                if SCOPE.search(sent) and WHEN.search(sent) and re.search(r"\b(?:version|policy|terms|agreement|contract|rules?)\b", sent, re.I) and len(sent) < 400:
                    out.append({"version": w["label"], "number": c["number"], "heading": c["heading"], "text": sent.strip()})
    return out[:4]


def history(store, clause_id):
    """Later changes to this clause, version by version."""
    out, cur = [], clause_id
    while cur:
        cs = store.rows("""select x.*, a.label from_label, b.label to_label, b.effective_from to_date from changes x join versions a on a.id=x.from_version
                           join versions b on b.id=x.to_version where x.old_clause=? order by x.kind='indirect'""", cur)
        out += [saved_card(store, c) for c in cs]
        direct = next((c["new_clause"] for c in cs if c["new_clause"]), None)
        if direct is None and not any(c["kind"] == "removed" for c in cs):  # unchanged here, so look for the same clause in the next version
            me = store.one("select l.*, v.doc_id, v.effective_from from clauses l join versions v on v.id=l.version_id where l.id=?", cur)
            nxt = next((v for v in store.versions(me["doc_id"]) if v["effective_from"] and (v["effective_from"], v["id"]) > (me["effective_from"], me["version_id"])), None)
            same = store.one("select id from clauses where version_id=? and number=? and heading=? and text=?", nxt["id"], me["number"], me["heading"], me["text"]) if nxt else None
            direct = same and same["id"]
        cur = direct
    return out


def saved_card(store, c):
    o = store.one("select * from clauses where id=?", c["old_clause"]) if c["old_clause"] else None
    n = store.one("select * from clauses where id=?", c["new_clause"]) if c["new_clause"] else None
    cl = n or o
    return {"id": c["id"], "kind": c["kind"], "label": c["label"], "confidence": c["confidence"], "from": c["from_label"], "to": c["to_label"], "date": c["to_date"],
            "number": cl["number"], "heading": cl["heading"], "old": o and o["text"], "new": n and n["text"], "removed": c["removed"], "added": c["added"], "reason": c["reason"]}


def change_card(item, labeller=None):
    d, a, b, c = item
    cl, label, conf = c["new"] or c["old"], None, None
    if c["kind"] == "modified" and labeller:
        label, conf = labeller(c["old"]["text"], c["new"]["text"])
    elif c["kind"] in ("added", "removed"):
        label = "rule change"
    elif c["kind"] == "indirect":
        label = "possible effect"
    return {"id": None, "kind": c["kind"], "label": label, "confidence": conf, "from": a["label"], "to": b["label"], "date": b["effective_from"], "number": cl["number"],
            "heading": cl["heading"], "old": c["old"] and c["old"]["text"], "new": c["new"] and c["new"]["text"], "removed": c["removed"], "added": c["added"], "reason": c.get("reason")}


def short(t, n=160):
    t = " ".join((t or "").split())
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "…"


def readable_edits(old, new):
    """Edits as (before, after) phrases. Close edits are joined, and small ones keep a word or two around them so they make sense."""
    d, runs = [x for x in word_diff(old, new)], []
    for op, x, y in d:
        same = op == "equal" or norm(x) == norm(y)
        if runs and same and runs[-1][0] == "edit" and len(x) < 12 and "\n" not in x:
            runs.append(["gap", x, y])
        elif same:
            runs.append(["equal", x, y])
        elif len(runs) > 1 and runs[-1][0] == "gap":
            gap = runs.pop()
            runs[-1] = ["edit", runs[-1][1] + gap[1] + x, runs[-1][2] + gap[2] + y]
        else:
            runs.append(["edit", x, y])
    out = []
    for i, (kind, x, y) in enumerate(runs):
        if kind != "edit":
            continue
        if (not x.strip() or not y.strip()) and len(x + y) < 60 and not (x + y).startswith("\n"):
            before = runs[i - 1][1].split("\n")[-1].split(" ")[-3:] if i else []
            after = runs[i + 1][1].split("\n")[0].split(" ")[:3] if i + 1 < len(runs) else []
            x, y = (" ".join(before) + t + " ".join(after) for t in (x, y))
        out.append((x.strip(), y.strip()))
    return out


def describe_step(c):
    where = f"clause {c['number']}" if c["number"] else f"“{c['heading']}”"
    when = f"From {nice(c['date'])} ({c['to']})"
    if c["kind"] == "removed":
        return f"{when}, {where} was removed."
    if c["kind"] == "renumbered":
        return f"{when}, it became clause {c['added']} with the same wording."
    if c["kind"] == "indirect":
        return f"{when}: {c['reason']}"
    edits = [(short(x, 110), short(y, 110)) for x, y in readable_edits(c["old"] or "", c["new"] or "")]
    bits = [f"“{x}” became “{y}”" if x and y else f"“{y}” was added" if y else f"“{x}” was removed" for x, y in edits[:3]]
    more = f", plus {len(edits) - 3} more edits" if len(edits) > 3 else ""
    return f"{when}, {where}: " + ("; ".join(bits) + more if bits else "the heading changed") + "."


def fact(c, b):
    cl = c["new"] or c["old"]
    name = f"Clause {cl['number']}" if cl["number"] else f"“{cl['heading']}”"
    return f"{name} was {'added in' if c['kind'] == 'added' else 'removed (omitted) in'} {b['label']}."


def exact_words(used, question):
    """The words that were added and removed, written by code so the direction of a change cannot be mixed up."""
    out = []
    for x in used:
        c = x[5]
        if c["kind"] != "modified":
            continue
        old, new, num = c["old"]["text"], c["new"]["text"], c["new"]["number"]
        sub = sub_ref(question, num)
        if sub and norm(sub_block(old, sub)) != norm(sub_block(new, sub)):
            old, new = sub_block(old, sub), sub_block(new, sub)
        for a, b in readable_edits(old, new)[:5]:
            out.append(f"“{short(a, 260)}” became “{short(b, 260)}”" if a and b else f"“{short(b, 260)}” was added" if b else f"“{short(a, 260)}” was removed")
    return "In the exact words: " + "; ".join(out[:5]) + "." if out else ""


DENIES = re.compile(r"\b(?:not (?:mention|state|specif|contain|provide|cover|address|say|include|found)\w*|no (?:information|mention|rule|provision|clause)|cannot (?:tell|determine|answer)|can't tell|unclear|nothing)\b", re.I)


def mixed_up(before, after, used):
    """Did the model swap old and new? True if its 'before' uses more words found only in the new text than only in the old, or the reverse."""
    old = {w for x in used for w in words(x[5]["old"]["text"])} if all(x[5]["old"] for x in used) else set()
    new = {w for x in used for w in words(x[5]["new"]["text"])} if all(x[5]["new"] for x in used) else set()
    if not old or not new:
        return False
    b, a = set(words(before)), set(words(after))
    return len(b & (new - old)) > len(b & (old - new)) + 1 or len(a & (old - new)) > len(a & (new - old)) + 1


def closest_line(line, text):
    """The older wording of a line, if there is one that is clearly the same line."""
    me = shingles(line)
    best = max(((similarity(me, shingles(t)), t) for t in text.split("\n")), default=(0, ""))
    return best[1] if best[0] >= 0.5 else ""


def earlier(store, qs):
    """If the quoted words were different in an older version, say what they were."""
    out = []
    for q in qs[:3]:
        cur = q["clause_id"]
        while cur and len(out) < 2:
            c = store.one("select x.*, a.label from_label, b.label to_label, b.effective_from to_date from changes x join versions a on a.id=x.from_version join versions b on b.id=x.to_version where x.new_clause=? and x.kind!='indirect'", cur)
            if c is None:
                me = store.one("select l.*, v.doc_id, v.effective_from from clauses l join versions v on v.id=l.version_id where l.id=?", cur)
                prev = [v for v in store.versions(me["doc_id"]) if v["effective_from"] and v["effective_from"] < me["effective_from"]]
                same = store.one("select id from clauses where version_id=? and number=? and heading=? and text=?", prev[-1]["id"], me["number"], me["heading"], me["text"]) if prev else None
                cur = same and same["id"]
                continue
            old = store.one("select text from clauses where id=?", c["old_clause"]) if c["old_clause"] else None
            if old and c["kind"] == "modified":
                for line in q["text"].split("\n"):
                    was = closest_line(line, old["text"]) if line not in old["text"] else ""
                    if was and norm(was) != norm(line):
                        out.append(f"Before {nice(c['to_date'])}, clause {q['number']} was different: “{short(was, 260)}”")
            cur = c["old_clause"]
    return " " + " ".join(out[:2]) if out else ""


def change_text(c, question, a, b, sub=""):
    """One change as text for the model: the sub-paragraph asked about in full, or the edited passages with context."""
    if sub:
        x, y = (sub_block(t, sub) if t else "" for t in (c["old"] and c["old"]["text"], c["new"] and c["new"]["text"]))
        if norm(x) != norm(y):
            return f"Earlier, {a['label']}:\n{focus(x, question, 2500) or '(nothing)'}\nLater, {b['label']}:\n{focus(y, question, 2500) or '(nothing: removed)'}"
    if c["kind"] == "added":
        return f"Not in {a['label']}. New in {b['label']}:\n{focus(c['added'], question, 2500)}"
    if c["kind"] == "removed":
        return f"In {a['label']}:\n{focus(c['removed'], question, 2500)}\nRemoved in {b['label']}."
    if c["kind"] == "indirect":
        return c["reason"]
    ps = passages(c["old"]["text"], c["new"]["text"])
    q = set(words(question))
    ps.sort(key=lambda p: -len(q & set(words(p[0] + " " + p[1]))))
    out = ""
    for x, y in ps:
        if out and len(out) + len(x) + len(y) > 4500:
            break
        out += f"Earlier, {a['label']}:\n{focus(x, question, 2500)}\nLater, {b['label']}:\n{focus(y, question, 2500)}\n"
    return out


def list_versions(store, docs):
    parts, rows = [], []
    for d in docs[:5]:
        vs = store.versions(d["id"])
        rows += vs
        names = ", ".join(f"{v['label']}" + (f" (from {nice(v['effective_from'])})" if v["effective_from"] != v["label"] else "") for v in vs)
        parts.append(f"You added {len(vs)} version{'s' * (len(vs) != 1)} of {d['name']}: {names}. The oldest is {vs[0]['label']} and the newest is {vs[-1]['label']}.")
    return {"status": "answered", "answer": " ".join(parts), "quotes": [], "changes": [], "notes": [], "versions": rows}
