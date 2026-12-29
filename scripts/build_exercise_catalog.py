"""Build the read-only exercise catalog file from the tracked spreadsheet. Offline, never opens DATABASE_URL.

Usage: python scripts/build_exercise_catalog.py <new file>

The spreadsheet has no substitute_exercise_ids, so the column stays empty in the file.
"""
import hashlib
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engines.exercise_catalog import COLUMNS, PATH_ENV, SHA256_ENV, load_catalog  # noqa: E402

SOURCE = Path(__file__).resolve().parent / "exercise_tier.xlsx"


def spreadsheet_rows():
    from openpyxl import load_workbook

    book = load_workbook(SOURCE, read_only=True)
    try:
        rows = iter(book.worksheets[0].values)
        headers = next(rows)
        return [dict(zip(headers, row)) for row in rows if row[0] is not None]
    finally:
        book.close()


def write_catalog(rows, target: Path) -> str:
    """Write a new file and return its SHA-256. An existing file is never replaced."""
    target.open("xb").close()
    with closing(sqlite3.connect(target)) as connection, connection:
        connection.execute(f"CREATE TABLE exercise_tier ({', '.join(COLUMNS)})")
        connection.executemany(
            f"INSERT INTO exercise_tier VALUES ({', '.join('?' * len(COLUMNS))})",
            [tuple(row.get(column) for column in COLUMNS) for row in rows])
    return hashlib.sha256(target.read_bytes()).hexdigest()


def main(target: Path) -> None:
    digest = write_catalog(spreadsheet_rows(), target)
    try:
        rows = load_catalog(target, digest)
    except Exception:
        target.unlink()
        raise
    print(f"Verified {len(rows)} exercises\n{PATH_ENV}={target}\n{SHA256_ENV}={digest}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
