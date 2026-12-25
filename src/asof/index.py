"""Load the public legal benchmark into its own database, separate from your documents.

python -m asof.index          clauses, versions and changes (about a minute)
python -m asof.index vectors  search vectors too (needs Ollama)
"""
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from . import DATA
from .changes import build
from .parse import parse, title
from .store import Store

LEGAL = DATA / "legal.db"


def _read(path):
    text = path.read_text(encoding="utf-8")
    return title(text), re.search(r"(\d{4}-\d\d-\d\d)\.md$", path.name)[1], parse(text), path.name


def main(vectors=False):
    t0, store = time.time(), Store(LEGAL)
    if not store.documents():
        with ProcessPoolExecutor(5) as ex:
            for name, day, clauses, fn in ex.map(_read, sorted((DATA / "legal" / "corpus").glob("*/*/*.md")), chunksize=8):
                store.add_version(name, day, clauses, day, date_source="filename", filename=fn)
    for d in store.documents():
        build(store, d["id"])
    print(f"{len(store.documents())} documents, {time.time() - t0:.0f} s")
    if vectors:
        from .llm import fill_vectors
        print(fill_vectors(store), f"vectors, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main("vectors" in sys.argv)
