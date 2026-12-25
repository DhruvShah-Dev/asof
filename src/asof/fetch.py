"""Download the public benchmark and the paper's judge audit, at fixed revisions.

python -m asof.fetch
"""
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import DATA

HF = "https://huggingface.co"
REPO, REV = "VersionRAG/VersionQA-Legal", "6490cd770a69ddb451fed57a7cddf8ada9824f16"
AUDIT = "https://raw.githubusercontent.com/jofulab/versionrag/{sha}/analysis/judge_audit/{name}"
AUDIT_SHA = "d19f2cc37d96dd936a2c18fad63618a55c8f43b2"


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=60) as r:
                return r.read()
        except OSError as e:
            if attempt == 3 or getattr(e, "code", 0) in (404, 429):
                raise


def save(url, path):
    if not path.exists():
        body = get(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)


def main():
    out = (DATA / "legal").resolve()
    files = [f["path"] for f in json.loads(get(f"{HF}/api/datasets/{REPO}/tree/{REV}?recursive=true")) if f["type"] == "file"]
    keep = [f for f in files if f.startswith(("corpus/", "evaluation/", "gold_audit/")) or f.endswith("LICENSES.md")]
    jobs = []
    for f in keep:
        path = (out / f).resolve()
        if out not in path.parents:
            raise ValueError(f"Unsafe path {f}")
        jobs.append((f"{HF}/datasets/{REPO}/resolve/{REV}/{urllib.parse.quote(f)}", path))
    jobs.append((f"{HF}/datasets/{REPO}/resolve/{REV}/chunks/chunks.parquet", out / "chunks.parquet"))
    for name in ("audit_sample.csv", "audit_key.csv", "CODEBOOK.md"):
        jobs.append((AUDIT.format(sha=AUDIT_SHA, name=name), DATA / "judge_audit" / name))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: save(*j), jobs))
    print(f"{len(jobs)} files in {DATA}")


if __name__ == "__main__":
    main()
