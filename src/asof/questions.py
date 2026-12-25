"""Question sets. Development questions are used while building; test questions are run once, after settings are frozen.

python -m asof.questions          write questions/dev.json, test.json and dates.json
python -m asof.questions fresh    write dates2.json: new date questions, made after the first test showed a bug
"""
import csv
import json
import random
import sys
from datetime import date, timedelta

from . import DATA, ROOT
from .dates import as_date, nice
from .index import LEGAL
from .retrieve import match_documents
from .store import Store

KINDS = {"Content Retrieval": "content", "Content Retrieval Complex": "content, complex", "Version-Specific Content Retrieval": "content at a date",
         "Version Listing & Inquiry": "version list", "Change Retrieval (e)": "what changed", "Change Retrieval (i)": "when changed"}


def fix(t):
    """The released files have broken pound signs and dashes. Only the encoding is repaired."""
    try:
        return t.encode("cp1252").decode("utf-8")
    except UnicodeError:
        return t.replace("Â£", "£")


def benchmark():
    rows = list(csv.DictReader(open(DATA / "legal" / "evaluation" / "evaluation_set.csv", encoding="utf-8-sig")))
    return [{"id": f"L{i:03d}", "kind": KINDS[r["type"]], "question": fix(r["question"]), "gold": fix(r["answer"])} for i, r in enumerate(rows, 1)]


def split(store, share=0.15):
    """Whole documents go to one side, so nothing learned from a development document leaks into the test."""
    docs, groups = store.documents(), {}
    for q in benchmark():
        m = match_documents(q["question"], docs)
        q["group"] = m[0]["name"] if len(m) == 1 else (m[0]["name"].split(" Part ")[0].split(" Schedule ")[0] + " (whole Act)" if m else "not named")
        groups.setdefault(q["group"], []).append(q)
    names = sorted(g for g in groups if "whole Act" not in g and g != "not named")
    random.Random(7).shuffle(names)
    dev, total = [], sum(map(len, groups.values()))
    for g in names:
        if len(dev) >= share * total:
            break
        dev += groups[g]
    used = {q["group"] for q in dev}
    return dev, [q for g, qs in sorted(groups.items()) if g not in used for q in qs]


def by_hand(vs, day):
    """Worked out separately from the app's own date code, so the app is not marking its own homework."""
    started = [v["label"] for v in vs if v["effective_from"] <= day.isoformat()]
    return max(started) if started else None


FORMS = ["On {s}, what did {n} {c} ({h}) of the {d} say?", "My case dates from {s}. What was the rule then in {n} {c} ({h}) of the {d}?",
         "What did {n} {c} of the {d} ({h}) require as of {s}?"]
FRESH_FORMS = [*FORMS, "I signed the papers on {s}. What did {n} {c} ({h}) of the {d} say at that time?", "This happened {s}. Which rule in {n} {c} ({h}) of the {d} covered it?",
               "Tell me about {n} {c} ({h}) of the {d}. The date that matters is {s}.", "Looking back to {s}, what was in {n} {c} ({h}) of the {d}?"]


def date_questions(store, dev_groups, n=150, seed=11, forms=FORMS, skip=frozenset()):
    """Questions whose right answer comes from the version dates themselves, so no one has to judge it."""
    rng, out = random.Random(seed), []
    docs = [d for d in store.documents()]
    shapes = ["between", "between", "boundary", "day before", "before first", "month", "numeric"]
    i = 0
    while len(out) < n:
        d, shape = rng.choice(docs), shapes[i % len(shapes)]
        i += 1
        vs = [v for v in store.versions(d["id"])]
        k = rng.randrange(len(vs) - 1)
        a, b = as_date(vs[k]["effective_from"]), as_date(vs[k + 1]["effective_from"])
        if (b - a).days < 90 or not any(c["number"] for c in store.clauses(vs[k]["id"])):
            continue
        # Ask about a clause that differs between the two versions, so picking the wrong version matters.
        ch = store.rows("select o.number, o.heading from changes x join clauses o on o.id=x.old_clause where x.from_version=? and x.kind='modified' and o.number!='' and o.heading!=''", vs[k]["id"])
        if not ch:
            continue
        c, expect, status = rng.choice(ch), None, "ok"
        if shape == "between":
            day = a + timedelta(rng.randrange(30, (b - a).days - 30))
            said, expect = nice(day), vs[k]["label"]  # the day was picked between these two versions
        elif shape == "boundary":
            said, expect = nice(b), vs[k + 1]["label"]
        elif shape == "day before":
            said, expect = nice(b - timedelta(1)), vs[k]["label"]
        elif shape == "before first":
            said, status = nice(as_date(vs[0]["effective_from"]) - timedelta(rng.randrange(1, 900))), "refused"
        elif shape == "month":
            if b.day == 1:
                continue
            said, status = f"{b:%B} {b.year}", "ask"
        else:
            x = date(b.year, min(b.month, 12), min(b.day, 28))
            p, q = (x.month, x.day) if x.day <= 12 else (rng.randrange(1, 12), rng.randrange(1, 12))
            if p == q:
                continue
            m1, m2 = by_hand(vs, date(b.year, p, q)), by_hand(vs, date(b.year, q, p))
            if not m1 or not m2:
                continue
            said = f"{q:02d}/{p:02d}/{b.year}"
            status, expect = ("ok", m1) if m1 == m2 else ("ask", None)
            starts = [as_date(v["effective_from"]) for v in vs]
            if any(date(b.year, *t) in starts for t in ((p, q), (q, p))) and status == "ok":
                continue
        noun = "paragraph" if "Schedule" in d["name"] else "section"
        form = rng.choice(forms)
        if shape == "month":
            form = form.replace("On {s}", "In {s}")
        if (c["number"], d["name"]) in skip:
            continue
        out.append({"id": f"D{len(out) + 1:03d}", "kind": shape, "question": form.format(s=said, n=noun, c=c["number"], h=c["heading"], d=d["name"]),
                    "status": status, "version": expect, "clause": c["number"], "group": d["name"], "split": "dev" if d["name"] in dev_groups else "test"})
    return out


def main():
    store = Store(LEGAL)
    dev, test = split(store)
    out = ROOT / "questions"
    out.mkdir(exist_ok=True)
    dates = date_questions(store, {q["group"] for q in dev})
    for name, rows in (("dev", dev), ("test", test), ("dates", dates)):
        (out / f"{name}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(name, len(rows), {k: sum(r["kind"] == k for r in rows) for k in sorted({r["kind"] for r in rows})})
    print("dates in dev:", sum(q["split"] == "dev" for q in dates))


def fresh():
    """New clauses and new wordings only."""
    path = ROOT / "questions"
    old = json.loads((path / "dates.json").read_text(encoding="utf-8"))
    rows = date_questions(Store(LEGAL), set(), 100, 12, FRESH_FORMS, {(q["clause"], q["group"]) for q in old})
    (path / "dates2.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(len(rows), {k: sum(r["kind"] == k for r in rows) for k in sorted({r["kind"] for r in rows})})


if __name__ == "__main__":
    fresh() if "fresh" in sys.argv else main()
