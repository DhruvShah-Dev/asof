"""Collect real edits to real rules, for training and testing the change classifier.

python -m asof.edits law       UK Acts outside the benchmark (Open Government Licence v3.0)
python -m asof.edits policy    GitHub's site policies (CC0)
python -m asof.edits build     join, remove repeats, split by document
"""
import json
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from . import DATA, ROOT
from .changes import compare, hunks, norm, passages
from .fetch import get
from .parse import parse

OUT = DATA / "edits"
SITE = "https://www.legislation.gov.uk"
# None of these is in the benchmark. The last group is kept for the test set only.
TRAIN = {"Employment Rights Act 1996": "ukpga/1996/18", "Housing Act 2004": "ukpga/2004/34", "Communications Act 2003": "ukpga/2003/21", "Companies Act 2006": "ukpga/2006/46",
         "Licensing Act 2003": "ukpga/2003/17", "Freedom of Information Act 2000": "ukpga/2000/36", "Pensions Act 2008": "ukpga/2008/30", "Road Traffic Act 1988": "ukpga/1988/52",
         "Gambling Act 2005": "ukpga/2005/19", "Immigration Act 2014": "ukpga/2014/22", "Town and Country Planning Act 1990": "ukpga/1990/8", "Social Security Contributions and Benefits Act 1992": "ukpga/1992/4",
         "Financial Services and Markets Act 2000": "ukpga/2000/8", "Education Act 1996": "ukpga/1996/56"}
TEST = {"Consumer Rights Act 2015": "ukpga/2015/15", "National Minimum Wage Act 1998": "ukpga/1998/39", "Care Act 2014": "ukpga/2014/23", "Landlord and Tenant Act 1985": "ukpga/1985/70",
        "Working Time Regulations 1998": "uksi/1998/1833", "Children Act 1989": "ukpga/1989/41"}
POLICY_TEST = ("dmca", "sponsors", "subprocessors", "username", "trademark")
SKIP = {"Metadata", "Commentaries", "CommentaryRef", "Contents", "Versions", "Resources", "Footnotes"}
_gate, _next = threading.Lock(), [0.0]


def polite(url):
    """About two requests a second. If the site says to slow down, wait as long as it asks."""
    with _gate:
        wait = _next[0] - time.time()
        _next[0] = max(time.time(), _next[0]) + 0.5
    if wait > 0:
        time.sleep(wait)
    for _ in range(5):
        try:
            return get(url)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            pause = int(e.headers.get("Retry-After") or 60)
            with _gate:
                _next[0] = max(_next[0], time.time() + pause)
            time.sleep(pause)
    raise OSError("The site is still asking us to slow down.")


def xml_text(raw):
    """The words of a provision, without editors' notes."""
    out = []

    def walk(e, depth):
        tag = e.tag.rsplit("}", 1)[-1] if isinstance(e.tag, str) else ""
        if tag in SKIP or not tag:
            return
        if tag == "Pnumber":
            t = "".join(e.itertext()).strip()
            out.append(f"\n({t})" if depth and t else "")
            return
        if tag in ("P", "Para", "ListItem", "Title") or re.fullmatch(r"P\d(para|group)?", tag):
            out.append("" if out and out[-1].startswith("\n(") else "\n")
        if e.text:
            out.append(e.text)
        for c in e:
            walk(c, depth + (tag in ("P1", "P1para")))
            if c.tail:
                out.append(c.tail)
    root = ET.fromstring(raw)
    for e in root.iter():
        if e.tag.rsplit("}", 1)[-1] in ("P1group", "P1"):
            walk(e, 0)
            break
    lines = [re.sub(r"\s+", " ", x).strip() for x in "".join(out).split("\n")]
    return "\n".join(x for x in lines if x)


def section(act, path, uri):
    raw = polite(f"{SITE}/{uri}/data.xml").decode("utf-8")
    vs = sorted(set(re.findall(r'hasVersion"[^>]*title="(\d{4}-\d\d-\d\d)"', raw)))
    if len(vs) < 2:
        return []
    rng = random.Random(uri)
    if len(vs) > 5:
        k = rng.randrange(len(vs) - 4)
        vs = vs[k:k + 5]
    texts = []
    for v in vs:
        try:
            texts.append((v, xml_text(polite(f"{SITE}/{uri}/{v}/data.xml"))))
        except (OSError, ET.ParseError):
            continue
    return [{"doc": act, "clause": uri.rsplit("/", 1)[-1], "from": a[0], "to": b[0], "old": a[1], "new": b[1], "source": f"{SITE}/{uri}/{b[0]}"}
            for a, b in zip(texts, texts[1:]) if a[1] and b[1] and norm(a[1]) != norm(b[1])]


def law(per_act=28):
    path = OUT / "law.jsonl"
    done = {json.loads(x)["doc"] for x in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    OUT.mkdir(parents=True, exist_ok=True)
    for act, base in {**TEST, **TRAIN}.items():
        if act in done:
            continue
        toc = polite(f"{SITE}/{base}/contents/data.xml").decode("utf-8")
        kind = "regulation" if base.startswith("uksi") else "section"
        uris = sorted(set(re.findall(rf"/id/({base}/{kind}/\w+)\"", toc)))
        random.Random(act).shuffle(uris)
        rows = []
        with ThreadPoolExecutor(6) as ex:
            for f in [ex.submit(section, act, base, u) for u in uris[:per_act]]:
                try:
                    rows += f.result()
                except Exception as e:  # noqa: BLE001
                    print("skip", act, str(e)[:80], flush=True)
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(act, len(uris), "sections,", len(rows), "edits", flush=True)


def policy(repo):
    def git(*a):
        return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True, encoding="utf-8").stdout
    files = sorted({f for f in git("log", "--format=", "--name-only", "--", "Policies/*.md").splitlines() if f.endswith(".md")})
    rows = []
    for f in files:
        log = [x.split(" ") for x in git("log", "--reverse", "--format=%H %cs", "--", f).splitlines()]
        last = None
        for sha, day in log:
            text = git("show", f"{sha}:{f}")
            if not text.strip():
                last = None
                continue
            cur = [{"id": i, "number": c.number, "heading": c.heading, "text": c.text, "path": c.path} for i, c in enumerate(parse(re.sub(r"^---\n.*?\n---\n", "", text, flags=re.S)) if text.strip() else [])]
            if last:
                for c in compare(last, cur):
                    if c["kind"] == "modified" and c["old"]["text"] != c["new"]["text"]:
                        rows.append({"doc": "GitHub " + f.rsplit("/", 1)[-1][:-3], "clause": c["new"]["heading"] or c["new"]["number"], "from": "", "to": day,
                                     "old": c["old"]["text"], "new": c["new"]["text"], "source": f"https://github.com/github/site-policy/commit/{sha}"})
            last = cur
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "policy.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(len(files), "files,", len(rows), "edits")


def passage(old, new, limit=1500):
    """The edited parts with context, short enough to read or classify. None if the edit is too big to show in one piece."""
    p = passages(old, new)
    return p[0] if len(p) == 1 and max(map(len, p[0])) <= limit else None


def _prepare(r):
    if len(r["old"]) + len(r["new"]) > 40000 or re.search(r"(\. ){5}", r["new"] + r["old"]):
        return None
    p, hs = passage(r["old"], r["new"]), hunks(r["old"], r["new"])
    if not p or "](" in "".join(p):
        return None
    law_ = r["source"].startswith(SITE)
    test = r["doc"] in TEST if law_ else any(w in r["doc"].lower() for w in POLICY_TEST)
    return {"id": "", "kind": "law" if law_ else "policy", "split": "test" if test else "train", **{k: r[k] for k in ("doc", "clause", "from", "to", "source")}, "old": p[0], "new": p[1],
            "key": " | ".join(norm(h["old"].lower()) + ">" + norm(h["new"].lower()) for h in hs)}


def build():
    rows = [json.loads(x) for n in ("law", "policy") for x in (OUT / f"{n}.jsonl").read_text(encoding="utf-8").splitlines()]
    random.Random(3).shuffle(rows)
    with ProcessPoolExecutor(5) as ex:
        rows = [r for r in ex.map(_prepare, rows, chunksize=20) if r]
    in_test = {r["key"] for r in rows if r["split"] == "test"}
    seen, per, keep = Counter(), Counter(), []
    for r in rows:
        seen[r["key"]] += 1
        per[r["doc"]] += 1
        limit = 1 if r["split"] == "test" else 2  # the same amendment often repeats across many sections
        if seen[r["key"]] > limit or per[r["doc"]] > 160 or (r["split"] == "train" and r["key"] in in_test):
            continue
        keep.append(r)
    for i, r in enumerate(keep, 1):
        r["id"] = f"E{i:04d}"
        del r["key"]
    (OUT / "pairs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8", newline="\n")
    print(Counter((r["split"], r["kind"]) for r in keep))
    test = {k: [r for r in keep if r["split"] == "test" and r["kind"] == k] for k in ("law", "policy")}
    n = min(100, len(test["policy"]))
    pick = random.Random(4).sample(test["policy"], n) + random.Random(4).sample(test["law"], min(200 - n, len(test["law"])))
    random.Random(5).shuffle(pick)
    (ROOT / "labels" / "to_label.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pick), encoding="utf-8", newline="\n")
    print(len(pick), "pairs to label by hand")


if __name__ == "__main__":
    {"law": law, "policy": lambda: policy(sys.argv[2]), "build": build}[sys.argv[1]]()
