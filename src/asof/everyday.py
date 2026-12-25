"""Everyday questions on short policies, half of which the policy does not answer.

python -m asof.everyday write     Claude writes the questions (saved, then fixed)
python -m asof.everyday run       the local app answers them
python -m asof.everyday mark      Claude marks the answers that have a key
Add "fresh" for a second round on the other ten policies, made after the first round showed a bug.
"""
import sys
from datetime import date

from pydantic import BaseModel

from . import ROOT, llm
from .indirect import CASES
from .parse import Clause
from .run import load, pool

FRESH = "fresh" in sys.argv
TAG = "everyday2" if FRESH else "everyday"
QS, OUT, MARKS = ROOT / "questions" / f"{TAG}.jsonl", ROOT / "results" / f"{TAG}.jsonl", ROOT / "results" / f"{TAG}_marks.jsonl"
FIRST, SECOND = "2025-01-01", "2025-07-01"


class Q(BaseModel):
    question: str
    answerable: bool
    answer: str


class Qs(BaseModel):
    questions: list[Q]


WRITE = f"""You get two versions of a policy. Version 1 is in force from 1 January 2025 and version 2 from 1 July 2025.
Write six questions as ordinary people would ask them, each giving the full date of the event (day, month and year in 2025, some before and some after 1 July).
- Three that the version in force on that date clearly answers. Prefer clauses that differ between the versions, and situations where a rule must be applied. Give the correct answer in one or two sentences.
- Three that sound just as reasonable for this topic but that neither version answers, not even partly or by implication. For these set answerable to false and leave answer empty.
Do not mention versions or clause numbers in the questions."""


def cases():
    return [r for r in load(CASES) if (r["id"] > "P10") != FRESH]


def write():
    done = {r["id"][:3] for r in load(QS)}

    def fn(c):
        text = "\n\n".join(f"VERSION {i}\n" + "\n".join(f"{x['number']}. {x['heading']}: {x['text']}" for x in c[k]) for i, k in ((1, "before"), (2, "after")))
        out, _ = llm.ask_claude(WRITE, text, llm.strict(Qs.model_json_schema()), "claude-opus-5-6")
        qs = Qs.model_validate(out).questions
        if sum(q.answerable for q in qs) != 3 or len(qs) != 6:
            raise ValueError("needs three of each")
        return {"id": c["id"], "questions": [q.model_dump() for q in qs]}
    pool([c for c in cases() if c["id"] not in done], fn, QS, 5)


def flat(path=None):
    return [{"id": f"{r['id']}-{i}", "case": r["id"], **q} for r in sorted(load(path or QS), key=lambda r: r["id"]) for i, q in enumerate(r["questions"], 1)]


def run():
    from .graph import make
    from .graph import run as ask
    from .store import Store
    done, stores = {r["id"] for r in load(OUT)}, {}
    for c in cases():
        s = Store()
        for key, day in (("before", FIRST), ("after", SECOND)):
            s.add_version(c["topic"].capitalize() + " policy", f"Version from {day}", [Clause(x["number"], x["heading"], "", x["text"]) for x in c[key]], day)
        llm.fill_vectors(s)
        stores[c["id"]] = make(s)

    def fn(q):
        r = ask(stores[q["case"]], q["question"], date(2026, 12, 25))
        return {"id": q["id"], "status": r["status"], "answer": r["answer"], "versions": sorted({x["version"] for x in r["quotes"]}), "clauses": [x["number"] for x in r["quotes"]]}
    pool([q for q in flat() if q["id"] not in done], fn, OUT)


def mark():
    from .judge import WORKERS
    from .judge import mark as judge
    qs, done = {q["id"]: q for q in flat()}, {r["id"] for r in load(MARKS)}
    pool([r for r in load(OUT) if qs[r["id"]]["answerable"] and r["id"] not in done],
         lambda r: {"id": r["id"], **judge(qs[r["id"]]["question"], qs[r["id"]]["answer"], r["answer"])}, MARKS, WORKERS)


if __name__ == "__main__":
    {"write": write, "run": run, "mark": mark}[sys.argv[1]]()
