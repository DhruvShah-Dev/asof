"""Find the right clause, looking only inside the version that applied."""
import math
import re
from collections import Counter

import numpy as np

from .store import STOP, fts_query

STRUCT = re.compile(r"\b(part|schedule|chapter|annex|appendix)\s+(\d+[A-Z]*|[IVXL]+|[A-Z])\b", re.I)
CLAUSE_REF = re.compile(r"\b(?:sections?|clauses?|articles?|paragraphs?|paras?\.?|rules?|s\.|§)\s*(\d+(?:\.\d+)*[A-Z]{0,4}\d{0,2}[A-Z]?)", re.I)


def struct(text):
    return {(k.lower(), v.upper()) for k, v in STRUCT.findall(text)}


def clause_refs(text):
    return list(dict.fromkeys(x.upper() for x in CLAUSE_REF.findall(text)))


def sub_ref(text, number):
    """The sub-paragraph asked about: '(3)' for 'paragraph 27(3)(a)'. Empty if the question names the whole clause."""
    m = re.search(rf"(?<![\w.]){re.escape(number)}\s*\((\w{{1,4}})\)", text, re.I) if number else None
    return m[1] if m else ""


def sub_block(text, sub):
    """The lines of one sub-paragraph, such as everything under (3)."""
    out, on, digit = [], False, sub[:1].isdigit()
    for line in text.split("\n"):
        m = re.match(r"^\((\w{1,4})\)", line)
        if m and (m[1][0].isdigit() or not digit):
            on = m[1].lower() == sub.lower()
        if on:
            out.append(line)
    return "\n".join(out)


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def match_documents(question, docs):
    """Documents the question names. Empty if it names none."""
    q, qs = set(words(question)), struct(question)
    base = {d["id"]: set(words(STRUCT.sub("", d["name"]))) for d in docs}
    n = Counter(w for b in {frozenset(b) for b in base.values()} for w in b)
    total = len({frozenset(b) for b in base.values()})
    weight = {w: math.log((total + 1) / c) + 0.05 for w, c in n.items()}
    score = {k: sum(weight[w] for w in b & q) / sum(weight[w] for w in b) if b else 0 for k, b in base.items()}
    best = max(score.values(), default=0)
    named = [d for d in docs if best >= 0.5 and score[d["id"]] >= best - 1e-9]
    pool = named or docs
    if not qs:
        return named
    asked = {k for k, _ in qs}

    def fit(d):
        s, p = struct(d["name"]), 0
        for kind, w in (("schedule", 2), ("part", 1), ("chapter", 1), ("annex", 1), ("appendix", 1)):
            mine = {x for x in s if x[0] == kind}
            if kind in asked:
                p += w if mine & qs else -w
            elif mine and kind == "schedule":
                p -= 0.5
        return p
    f = {d["id"]: fit(d) for d in pool}
    top = max(f.values())
    if top <= 0:
        return named
    return [d for d in pool if f[d["id"]] == top]


def rrf(rankings, k=30):
    s = Counter()
    for r, w in rankings:
        for i, x in enumerate(r):
            s[x] += w / (k + i)
    return s


def search(store, vec, text, version_ids, refs=(), k=12):
    """Chunks from these versions only, ranked by meaning and by words together."""
    if not version_ids:
        return []
    marks = ",".join("?" * len(version_ids))
    rows = store.rows(f"""select c.id, c.text, c.hash, l.id clause_id, l.number, l.heading, l.path, l.ord, v.id version_id, v.label, v.effective_from, d.name doc, d.id doc_id
        from chunks c join clauses l on l.id=c.clause_id join versions v on v.id=l.version_id join documents d on d.id=v.doc_id
        where v.id in ({marks})""", *version_ids)
    if not rows:
        return []
    by = {r["id"]: r for r in rows}
    ranks = []
    if vec is not None:
        idx, m = store.matrix()
        have = [r for r in rows if r["hash"] in idx]
        if have:
            q = np.asarray(vec, dtype=np.float32)
            sims = m[[idx[r["hash"]] for r in have]] @ (q / np.linalg.norm(q))
            order = np.argsort(-sims)
            for i, r in enumerate(have):
                r["sim"] = float(sims[i])
            ranks.append(([have[i]["id"] for i in order[:80]], 1.0))
    fq = fts_query(text)
    if fq:
        hit = store.db.execute(f"""select f.rowid from chunks_fts f where chunks_fts match ? and f.rowid in
            (select c.id from chunks c join clauses l on l.id=c.clause_id where l.version_id in ({marks})) order by bm25(chunks_fts) limit 80""", (fq, *version_ids)).fetchall()
        ranks.append(([h[0] for h in hit], 1.0))
    s = rrf(ranks)
    refs = {r.upper() for r in refs}
    if refs:
        for r in rows:
            if r["number"] and r["number"].upper() in refs:
                s[r["id"]] += 0.05
    out = [by[i] for i, _ in s.most_common(k)]
    return out


def whole_clauses(store, hits, budget=15000, longest=5000):
    """Swap the fragments that matched for the whole clause they came from, best first, until the space runs out."""
    out, seen, used = [], set(), 0
    for h in hits:
        if h["clause_id"] in seen:
            continue
        full = store.one("select text from clauses where id=?", h["clause_id"])["text"]
        if len(full) <= longest:
            seen.add(h["clause_id"])
        else:
            full = h["text"]
        if used + len(full) > budget and out:
            continue
        used += len(full)
        out.append({**h, "text": full})
    return out


def search_changes(store, vec, text, doc_ids, refs=(), k=8, kinds=("added", "removed", "modified")):
    marks, km = ",".join("?" * len(doc_ids)), ",".join("?" * len(kinds))
    rows = store.rows(f"""select x.*, d.name doc, coalesce(n.number,o.number) number, coalesce(n.heading,o.heading) heading, coalesce(n.path,o.path) path,
        b.label to_label, b.effective_from to_date, a.label from_label, a.effective_from from_date
        from changes x join documents d on d.id=x.doc_id join versions a on a.id=x.from_version join versions b on b.id=x.to_version
        left join clauses n on n.id=x.new_clause left join clauses o on o.id=x.old_clause where x.doc_id in ({marks}) and x.kind in ({km})""", *doc_ids, *kinds)
    by, ranks = {r["id"]: r for r in rows}, []
    idx, m = store.matrix()
    have = [r for r in rows if r["hash"] in idx]
    if have and vec is not None:
        q = np.asarray(vec, dtype=np.float32)
        order = np.argsort(-(m[[idx[r["hash"]] for r in have]] @ (q / np.linalg.norm(q))))
        ranks.append(([have[i]["id"] for i in order[:80]], 1.0))
    fq = fts_query(text)
    if fq and rows:
        hit = store.db.execute(f"select rowid from changes_fts where changes_fts match ? and rowid in (select id from changes where doc_id in ({marks})) order by bm25(changes_fts) limit 80",
                               (fq, *doc_ids)).fetchall()
        ranks.append(([h[0] for h in hit if h[0] in by], 1.0))
    s, refs = rrf(ranks), {r.upper() for r in refs}
    for r in rows:
        if r["number"] and r["number"].upper() in refs:
            s[r["id"]] += 0.03
    return [by[i] for i, _ in s.most_common(k)]


def focus(text, question, size=900):
    """The part of a long text that shares most words with the question."""
    if len(text) <= size:
        return text
    q, parts = set(words(question)), re.split(r"(?<= … )|\n", text)
    parts = [p[i:i + size] for p in parts for i in range(0, max(1, len(p)), size)]
    score = [len(q & set(words(p))) for p in parts]
    best = max(range(len(parts)), key=lambda i: score[i])
    lo = hi = best
    while True:
        grew = False
        for i in (hi + 1, lo - 1):
            if 0 <= i < len(parts) and sum(len(p) for p in parts[min(lo, i):max(hi, i) + 1]) <= size:
                lo, hi, grew = min(lo, i), max(hi, i), True
        if not grew:
            return ("… " if lo else "") + "\n".join(parts[lo:hi + 1]).strip() + (" …" if hi < len(parts) - 1 else "")
