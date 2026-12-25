"""Run a system on a question set. Safe to stop and restart: finished answers are kept.

python -m asof.run dev asof            AsOf with the local model
python -m asof.run test plain labelled ordinary RAG, without and with version labels
python -m asof.run dates asof
python -m asof.run sample asof@claude-opus-5-6     hosted comparison on 100 test questions
"""
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

from . import ROOT, llm
from .index import LEGAL

TODAY = date(2026, 12, 25)  # fixed, so "current version" means the same thing on every run


def load(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def questions(name):
    if name == "sample":
        qs = json.loads((ROOT / "questions" / "test.json").read_text(encoding="utf-8"))
        rng, out = random.Random(5), []
        kinds = sorted({q["kind"] for q in qs})
        for k in kinds:
            mine = [q for q in qs if q["kind"] == k]
            out += rng.sample(mine, round(100 * len(mine) / len(qs)))
        return out
    return json.loads((ROOT / "questions" / f"{name}.json").read_text(encoding="utf-8"))


def pool(jobs, fn, path, workers=1, budget_s=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    t0, bad, n = time.time(), 0, 0
    with ThreadPoolExecutor(workers) as ex, open(path, "a", encoding="utf-8", newline="\n") as f:
        futs = {ex.submit(fn, j): j for j in jobs}
        for fu in as_completed(futs):
            if fu.cancelled():
                continue
            try:
                f.write(json.dumps(fu.result(), ensure_ascii=False) + "\n")
                f.flush()
                n += 1
            except Exception as e:  # noqa: BLE001
                bad += 1
                print("FAILED", futs[fu].get("id"), str(e)[:300], flush=True)
            if bad >= 8 or (budget_s and time.time() - t0 > budget_s):
                for x in futs:
                    x.cancel()
    print(f"{path.name}: {n} new, {bad} failed, {len(jobs) - n} left, {time.time() - t0:.0f} s", flush=True)


def flat(r):
    """The answer as a reader sees it: the words, plus the clause or change shown with it."""
    out = r["answer"]
    for q in r.get("quotes", []):
        out += f"\n[Quoted: {q['doc']}, version {q['version']}, clause {q['number']}] {q['text'][:1500]}"
    return out


def main(name, systems, limit=None):
    qs = questions(name)[:limit]
    for system in systems:
        kind, _, model = system.partition("@")
        model = model or llm.LOCAL
        tag = system.replace("@", "_").replace(":", "-")
        path = ROOT / "results" / f"{name}_{tag}.jsonl"
        done = {r["id"] for r in load(path)}
        jobs = [q for q in qs if q["id"] not in done]
        if kind in ("asof", "asof-fixed"):  # the same code; the second name keeps the repeat run apart from the first
            from .graph import make, run
            from .store import Store
            store = Store(LEGAL)
            graph = make(store, model, None)  # simple rules label the edits here, so these results do not depend on the classifier

            def fn(q):
                t = time.time()
                r = run(graph, q["question"], TODAY)
                return {"id": q["id"], "status": r["status"], "intent": r["intent"], "answer": r["answer"], "shown": flat(r),
                        "versions": sorted({x["version"] for x in r["quotes"]} | ({r["version"]} if r.get("version") else set())),
                        "clauses": sorted({x["number"] for x in r["quotes"]}), "seconds": round(time.time() - t, 1)}
        else:
            from .baseline import Baseline
            base = Baseline()

            def fn(q):
                t = time.time()
                r = base.answer(q["question"], kind == "labelled", model)
                return {"id": q["id"], "status": r["status"], "answer": r["answer"], "shown": r["answer"], "sources": r["sources"], "seconds": round(time.time() - t, 1)}
        pool(jobs, fn, path, 4 if model.startswith("claude") else 1)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], [x for x in a[1:] if not x.isdigit()], next((int(x) for x in a[1:] if x.isdigit()), None))
