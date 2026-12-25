"""Work out every number in the README from the saved result files. Nothing here calls a model.

python -m asof.evaluate        prints the report and writes results/summary.json
"""
import json
import random
from math import comb, sqrt

from . import ROOT
from .run import load, questions

R = ROOT / "results"
AUDIT_DROPPED = {"N0016", "N0027", "N0069", "N0097"}  # left out by the paper's authors too


def wilson(k, n, z=1.96):
    if not n:
        return [0.0, 0.0]
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (mid - half), 1), round(100 * (mid + half), 1)]


def share(k, n):
    return {"right": k, "n": n, "percent": round(100 * k / n, 1) if n else None, "range95": wilson(k, n)}


def sign_test(better, worse):
    n = better + worse
    return min(1.0, 2 * sum(comb(n, k) for k in range(max(better, worse), n + 1)) / 2 ** n) if n else 1.0


def paired(a, b, group, rounds=4000):
    """b minus a, resampling whole documents because questions about one document are not independent."""
    ids = sorted(set(a) & set(b))
    by = {}
    for i in ids:
        by.setdefault(group[i], []).append(b[i] - a[i])
    names, rng, d = sorted(by), random.Random(1), []
    for _ in range(rounds):
        pick = [x for _ in names for x in by[rng.choice(names)]]
        d.append(100 * sum(pick) / len(pick))
    d.sort()
    up, down = sum(b[i] > a[i] for i in ids), sum(b[i] < a[i] for i in ids)
    return {"gain_points": round(100 * sum(b[i] - a[i] for i in ids) / len(ids), 1), "range95": [round(d[int(rounds * .025)], 1), round(d[int(rounds * .975)], 1)],
            "fixed": up, "broken": down, "sign_test_p": sign_test(up, down)}


def marks(name, tag, qs):
    """A question with no answer counts as wrong."""
    got = {r["id"]: bool(r["correct"]) for r in load(R / f"{name}_{tag}_marks.jsonl")}
    return {q["id"]: int(got.get(q["id"], False)) for q in qs} if got else None


def table(name, tags):
    qs = questions("test" if name == "sample" else name)
    if name == "sample":
        qs = questions("sample")
    out, group = {}, {q["id"]: q["group"] for q in qs}
    kinds = sorted({q["kind"] for q in qs})
    m = {t: v for t in tags if (v := marks("test" if name == "sample" and "claude" not in t else name, t, qs))}
    for t, v in m.items():
        rows = load(R / f"{'test' if name == 'sample' and 'claude' not in t else name}_{t}.jsonl")
        sec = sorted(r["seconds"] for r in rows)
        st = {r["id"]: r["status"] for r in rows}
        wrong = [i for i in v if not v[i]]
        out[t] = {**share(sum(v.values()), len(v)), "by_kind": {k: share(sum(v[q["id"]] for q in qs if q["kind"] == k), sum(q["kind"] == k for q in qs)) for k in kinds},
                  "median_seconds": sec[len(sec) // 2] if sec else None, "said_cannot_tell": sum(st.get(i) in ("refused", "ask") for i in v),
                  "wrong_but_admitted": sum(st.get(i) in ("refused", "ask") for i in wrong), "no_result": sum(i not in st for i in v)}
    if name == "test" and "asof" in m:  # listing versions is easy for a database, so also show the score without those questions
        rest = [q for q in qs if q["kind"] != "version list"]
        out["without_version_lists"] = {t: share(sum(v[q["id"]] for q in rest), len(rest)) for t, v in m.items()}
    if "asof" in m and name != "sample":
        w = marks(name, "asof_words", qs)
        if w:
            out["asof_words_only"] = {**share(sum(w.values()), len(w)), "minus": {t: paired(m[t], w, group) for t in m if t != "asof"}}
    if "asof" in m:
        out["asof_minus"] = {t: paired(m[t], m["asof"], group) for t in m if t != "asof"}
    return out


def dates(name="dates"):
    """dates2 is the fresh set made after the first test showed a bug."""
    out = {}
    qs = [q for q in questions(name) if q["split"] == "test"]
    got = {r["id"]: r for r in load(R / f"{name}_asof.jsonl")}
    if not got:
        return out

    def ok(q):
        r = got.get(q["id"])
        if not r:
            return False
        if q["status"] != "ok":
            return r["status"] == q["status"]
        return r["status"] == "answered" and r["versions"] == [q["version"]]
    for k in sorted({q["kind"] for q in qs}):
        mine = [q for q in qs if q["kind"] == k]
        out[k] = share(sum(map(ok, mine)), len(mine))
    out["all"] = share(sum(map(ok, qs)), len(qs))
    wrong = [q for q in qs if q["status"] == "ok" and got.get(q["id"], {}).get("versions") not in (None, [], [q["version"]])]
    out["used_wrong_version"] = len(wrong)
    out["answered_when_it_should_not"] = sum(q["status"] != "ok" and got.get(q["id"], {}).get("status") == "answered" for q in qs)
    return out


def everyday(name="everyday"):
    from .everyday import flat
    got, ok = {r["id"]: r for r in load(R / f"{name}.jsonl")}, {r["id"]: r["correct"] for r in load(R / f"{name}_marks.jsonl")}
    if not got:
        return {}
    qs = flat(ROOT / "questions" / f"{name}.jsonl")
    yes, no = [q for q in qs if q["answerable"]], [q for q in qs if not q["answerable"]]
    return {"answered_right": share(sum(bool(ok.get(q["id"])) for q in yes), len(yes)), "refused_when_not_covered": share(sum(got.get(q["id"], {}).get("status") in ("refused", "ask") for q in no), len(no))}


def audit():
    rows = [r for r in load(R / "judge_audit.jsonl") if r["id"] not in AUDIT_DROPPED]
    return {"agree": share(sum(r["human"] == r["correct"] for r in rows), len(rows)), "right_accepted": share(sum(r["correct"] for r in rows if r["human"]), sum(r["human"] for r in rows)),
            "wrong_rejected": share(sum(not r["correct"] for r in rows if not r["human"]), sum(not r["human"] for r in rows))}


def main():
    s = {"judge_check": audit(), "test": table("test", ["plain", "labelled", "asof"]), "sample": table("sample", ["asof", "asof_claude-opus-5-6"]), "dates": dates(), "everyday": everyday(),
         "after_fix": {"dates_fresh": dates("dates2"), "everyday_fresh": everyday("everyday2"), "test_repeat": table("test", ["asof-fixed"])}, "dev": table("dev", ["asof", "asof_phi4-mini", "plain", "labelled"])}
    for extra in ("train", "labels", "indirect"):
        p = R / f"{extra}.json"
        if p.exists():
            s[extra] = json.loads(p.read_text())
    (R / "summary.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
