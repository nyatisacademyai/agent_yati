"""Find relevant document passages in the local SQLite index."""

import re
import sqlite3
from contextlib import closing


STOP_WORDS = set(
    "a an and are be by can do does for from how in is it of on or that the "
    "this to was were what when where which who why with would you".split()
)


def retrieve(index, question):
    if not index.is_file():
        raise ValueError("Build the index first with: python rag.py index")
    words = re.findall(r"[^\W_]+", question.casefold())
    terms = list(dict.fromkeys(word for word in words if word not in STOP_WORDS))
    if not terms:
        return []
    query = " OR ".join(f'"{term}"' for term in terms[:40])
    with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute(
            "SELECT source, page, body FROM passages WHERE passages MATCH ? "
            "ORDER BY bm25(passages), rowid LIMIT 6",
            (query,),
        ).fetchall()
