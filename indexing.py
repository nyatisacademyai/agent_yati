"""Extract document text and build the local SQLite index."""

import sqlite3
import sys
from contextlib import closing

from document_readers import READERS


def build_index(docs, index):
    files = []
    unsupported = set()
    for path in sorted(docs.rglob("*")):
        if not path.is_file() or path.resolve() == index.resolve() or path.name.startswith("~$"):
            continue
        suffix = path.suffix.lower()
        if suffix in READERS:
            files.append(path)
        else:
            unsupported.add(suffix or "(no extension)")
    if unsupported:
        print(f"Skipped unsupported file types: {', '.join(sorted(unsupported))}", file=sys.stderr)
    if not files:
        raise ValueError(f"No supported documents found in {docs}")

    total = 0
    indexed_files = 0
    with closing(sqlite3.connect(index)) as db, db:
        db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS passages USING "
            "fts5(body, source UNINDEXED, page UNINDEXED, tokenize='porter unicode61')"
        )
        db.execute("DELETE FROM passages")
        for path in files:
            source = path.relative_to(docs).as_posix()
            empty_sections = 0
            total_before_file = total
            try:
                for location, text in READERS[path.suffix.lower()](path):
                    words = text.split()
                    if not words:
                        empty_sections += 1
                        continue
                    for start in range(0, len(words), 172):
                        chunk = words[start:start + 220]
                        db.execute(
                            "INSERT INTO passages (body, source, page) VALUES (?, ?, ?)",
                            (" ".join(chunk), source, location),
                        )
                        total += 1
                        if start + 220 >= len(words):
                            break
            except Exception as exc:
                raise ValueError(f"Could not extract text from {source}: {exc}") from exc
            if total == total_before_file:
                print(f"{source}: no extractable text", file=sys.stderr)
            else:
                indexed_files += 1
                if empty_sections:
                    print(f"{source}: {empty_sections} section(s) without extractable text", file=sys.stderr)
        if not total:
            raise ValueError("No extractable text found. Image-only PDFs need OCR.")

    print(f"Indexed {total} passages from {indexed_files} documents in {index}")
