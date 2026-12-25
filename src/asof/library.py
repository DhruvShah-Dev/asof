"""Add files to a store, with a suggested start date for each."""
from . import ROOT
from .changes import build
from .dates import guess_date
from .parse import parse, read_file, title


def inspect(name, raw):
    """Read a file and suggest its title and start date. Nothing is saved yet."""
    text = read_file(name, raw)
    day, source, found = guess_date(text, name)
    return {"name": name, "title": title(text, name), "clauses": parse(text), "date": day, "source": source, "found": found}


def add(store, info, doc=None, day=None, label=None):
    day = day or info["date"]
    source = info["source"] if day == info["date"] else "user"
    return store.add_version(doc or info["title"], label or day or info["name"], info["clauses"], day, date_source=source, filename=info["name"])


def add_example(store, labeller=None):
    for p in sorted((ROOT / "examples").glob("northwind_*.md")):
        info = inspect(p.name, p.read_bytes())
        add(store, info, label=f"Terms from {info['date']}")
    for d in store.documents():
        build(store, d["id"], labeller)
