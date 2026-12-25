"""Everything lives in one SQLite file on this computer: documents, versions, clauses, changes and vectors."""
import hashlib
import re
import sqlite3
from pathlib import Path

import numpy as np

from .parse import pieces

SCHEMA = """
create table if not exists documents(id integer primary key, name text unique not null);
create table if not exists versions(id integer primary key, doc_id integer not null references documents(id) on delete cascade,
  label text not null, published text, effective_from text, date_source text, filename text, sha text, unique(doc_id, sha));
create table if not exists clauses(id integer primary key, version_id integer not null references versions(id) on delete cascade,
  ord integer, number text, heading text, path text, text text not null, notes text);
create table if not exists chunks(id integer primary key, clause_id integer not null references clauses(id) on delete cascade,
  text text not null, hash text not null);
create table if not exists changes(id integer primary key, doc_id integer not null references documents(id) on delete cascade,
  from_version integer references versions(id) on delete cascade, to_version integer references versions(id) on delete cascade,
  old_clause integer, new_clause integer, kind text not null, removed text, added text, label text, confidence real,
  hash text, via integer, reason text);
create table if not exists vectors(hash text primary key, vec blob not null);
create virtual table if not exists chunks_fts using fts5(text, tokenize='porter unicode61');
create virtual table if not exists changes_fts using fts5(text, tokenize='porter unicode61');
create index if not exists i1 on clauses(version_id); create index if not exists i2 on chunks(clause_id);
create index if not exists i3 on changes(doc_id); create index if not exists i4 on chunks(hash);
"""


def sha(s):
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()[:24]


class Store:
    def __init__(self, path=":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("pragma foreign_keys=on")
        self.db.execute("pragma journal_mode=wal")
        self.db.execute("pragma synchronous=normal")
        self.db.execute("pragma secure_delete=on")  # deleted documents are overwritten, not just unlinked
        self.db.executescript(SCHEMA)

    def rows(self, sql, *a):
        return [dict(r) for r in self.db.execute(sql, a)]

    def one(self, sql, *a):
        r = self.db.execute(sql, a).fetchone()
        return dict(r) if r else None

    # documents and versions
    def documents(self):
        return self.rows("select * from documents order by name")

    def versions(self, doc_id):
        return self.rows("select * from versions where doc_id=? order by effective_from is null, effective_from, published, id", doc_id)

    def add_version(self, doc, label, clauses, effective_from=None, published=None, date_source="", filename=""):
        """Save one version. Adding the same text to the same document twice does nothing."""
        body = sha("\x1f".join(f"{c.number}|{c.heading}|{c.text}" for c in clauses) + f"|{effective_from}")
        with self.db:
            self.db.execute("insert or ignore into documents(name) values(?)", (doc,))
            doc_id = self.one("select id from documents where name=?", doc)["id"]
            old = self.one("select id from versions where doc_id=? and sha=?", doc_id, body)
            if old:
                return old["id"]
            vid = self.db.execute("insert into versions(doc_id,label,published,effective_from,date_source,filename,sha) values(?,?,?,?,?,?,?)",
                                  (doc_id, label, published, effective_from, date_source, filename, body)).lastrowid
            for i, c in enumerate(clauses):
                cid = self.db.execute("insert into clauses(version_id,ord,number,heading,path,text,notes) values(?,?,?,?,?,?,?)",
                                      (vid, i, c.number, c.heading, c.path, c.text, c.notes)).lastrowid
                for p in pieces(c.text):
                    head = " ".join(x for x in (c.number, c.heading) if x)
                    k = self.db.execute("insert into chunks(clause_id,text,hash) values(?,?,?)", (cid, p, sha(f"{head}\n{p}"))).lastrowid
                    self.db.execute("insert into chunks_fts(rowid,text) values(?,?)", (k, f"{c.number} {c.heading} {c.path}\n{p}"))
            self.db.execute("delete from changes_fts where rowid in (select id from changes where doc_id=?)", (doc_id,))
            self.db.execute("delete from changes where doc_id=?", (doc_id,))
        return vid

    def set_date(self, version_id, day):
        doc = self.one("select doc_id from versions where id=?", version_id)["doc_id"]
        with self.db:
            self.db.execute("update versions set effective_from=?, date_source='user' where id=?", (day, version_id))
            self.db.execute("delete from changes_fts where rowid in (select id from changes where doc_id=?)", (doc,))
            self.db.execute("delete from changes where doc_id=?", (doc,))

    def delete_document(self, doc_id):
        with self.db:
            ch = "select c.id from chunks c join clauses l on l.id=c.clause_id join versions v on v.id=l.version_id where v.doc_id=?"
            self.db.execute(f"delete from chunks_fts where rowid in ({ch})", (doc_id,))
            self.db.execute("delete from changes_fts where rowid in (select id from changes where doc_id=?)", (doc_id,))
            self.db.execute("delete from documents where id=?", (doc_id,))
            self.db.execute("delete from vectors where hash not in (select hash from chunks union select hash from changes where hash is not null)")
            for t in ("chunks_fts", "changes_fts"):  # rewrite the search index so no deleted words remain
                self.db.execute(f"insert into {t}({t}) values('optimize')")
        self.db.execute("vacuum")
        self.db.execute("pragma wal_checkpoint(truncate)")
        self._cache = None

    def clauses(self, version_id):
        return self.rows("select * from clauses where version_id=? order by ord", version_id)

    # vectors
    def missing_vectors(self):
        """Text that has not been turned into a vector yet. Identical clauses across versions are done once."""
        a = self.rows("""select c.hash, min(l.number||' '||l.heading) head, min(c.text) text from chunks c join clauses l on l.id=c.clause_id
                         where c.hash not in (select hash from vectors) group by c.hash""")
        b = self.rows("select hash, '' head, coalesce(added,'')||' '||coalesce(removed,'') text from changes where hash is not null and hash not in (select hash from vectors) group by hash")
        return [(r["hash"], f"{r['head']}\n{r['text']}".strip()) for r in a + b]

    def save_vectors(self, items):
        with self.db:
            self.db.executemany("insert or replace into vectors values(?,?)", [(h, np.asarray(v, dtype=np.float32).tobytes()) for h, v in items])
        self._cache = None

    _cache = None

    def matrix(self):
        if self._cache is None:
            r = self.db.execute("select hash, vec from vectors").fetchall()
            m = np.frombuffer(b"".join(x[1] for x in r), dtype=np.float32).reshape(len(r), -1) if r else np.zeros((0, 1), np.float32)
            n = np.linalg.norm(m, axis=1, keepdims=True)
            self._cache = {x[0]: i for i, x in enumerate(r)}, m / np.where(n == 0, 1, n)
        return self._cache


def fts_query(text):
    words = list(dict.fromkeys(w for w in re.findall(r"[A-Za-z0-9£$€%]+", text.lower()) if w not in STOP and len(w) > 1))[:40]
    return " OR ".join(f'"{w}"' for w in words)


STOP = set("""a an and are as at be been but by can could did do does for from had has have how i if in into is it its me my no not of on or
our shall so such than that the their them then there these they this those to under until up us was we were what when where which who whom why will with
would you your version versions changed change between made introduced added according act""".split())
