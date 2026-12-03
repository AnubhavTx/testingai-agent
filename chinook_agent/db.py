"""Database access for the Chinook SQLite store (D6, D16).

Read access to the canonical ``chinook.sqlite`` via the stdlib ``sqlite3``
module — the deprecated ``langchain-community`` ``SQLDatabase`` wrapper is
intentionally not used (D16).

Connections are **read-only by default** so the canonical database cannot be
mutated by a tool or a stray query. The writable disposable-copy path used by
``update_account`` / the HITL write demo is added later in T3.1 (D6); it will
call :func:`get_connection` with ``read_only=False`` against a copy.
"""

from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# Canonical database file, resolved relative to the repo root so the helper
# works regardless of the current working directory or git worktree.
_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_DB_PATH = _DATA_DIR / "chinook.sqlite"

# Writable disposable copy used by ``update_account`` / the HITL write demo
# (D6). The ``.local.sqlite`` suffix is gitignored, so the canonical DB stays
# tracked while every write lands on a throwaway copy that ``reset`` restores.
DISPOSABLE_DB_PATH = _DATA_DIR / "chinook.local.sqlite"


def get_connection(
    db_path: str | Path | None = None,
    *,
    read_only: bool = True,
) -> sqlite3.Connection:
    """Open a connection to the Chinook database.

    Rows are returned as :class:`sqlite3.Row` (both tuple- and mapping-like) so
    callers can address columns by name. Read-only by default; pass
    ``read_only=False`` for a writable database copy (T3.1).

    A read-only connection also fails fast if the file is missing rather than
    silently creating an empty database, which is the default ``sqlite3``
    behaviour for a plain path.
    """
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    # Read-only uses a file: URI (mode=ro), which also fails fast on a missing
    # file; a plain path would silently create an empty database instead.
    target = f"file:{path}?mode=ro" if read_only else str(path)
    conn = sqlite3.connect(target, uri=read_only)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def connection(
    db_path: str | Path | None = None,
    *,
    read_only: bool = True,
) -> Iterator[sqlite3.Connection]:
    """Context-managed :func:`get_connection` that always closes the handle."""
    conn = get_connection(db_path, read_only=read_only)
    try:
        yield conn
    finally:
        conn.close()


def query(
    sql: str,
    params: Sequence[Any] = (),
    *,
    db_path: str | Path | None = None,
) -> list[sqlite3.Row]:
    """Run a read-only ``SELECT`` and return all rows.

    Always pass identity/user values through ``?`` placeholders (``params``),
    never string-formatted into ``sql`` — the privacy-scoping guarantee (D5)
    depends on parameterized queries.
    """
    with connection(db_path) as conn:
        return conn.execute(sql, params).fetchall()


def reset_disposable_db(
    dest: str | Path | None = None,
    *,
    source: str | Path | None = None,
) -> Path:
    """Restore a pristine writable copy of the canonical database (D6).

    Overwrites ``dest`` (default :data:`DISPOSABLE_DB_PATH`) with a byte-for-byte
    copy of ``source`` (default :data:`DEFAULT_DB_PATH`), so the next write starts
    from a clean state. This is the per-demo-run reset and is safe to
    call repeatably. The canonical database is only ever read.
    """
    src = Path(source) if source is not None else DEFAULT_DB_PATH
    dst = Path(dest) if dest is not None else DISPOSABLE_DB_PATH
    if not src.exists():
        raise FileNotFoundError(f"canonical database not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


def ensure_disposable_db(
    dest: str | Path | None = None,
    *,
    source: str | Path | None = None,
) -> Path:
    """Return the disposable-copy path, creating it once if it is absent (D6).

    Unlike :func:`reset_disposable_db`, an existing copy is left untouched so
    in-session writes survive — callers (e.g. ``update_account``) use this to
    lazily materialize the copy; resetting is an explicit, separate step.
    """
    dst = Path(dest) if dest is not None else DISPOSABLE_DB_PATH
    if not dst.exists():
        reset_disposable_db(dst, source=source)
    return dst


@contextmanager
def disposable_connection(
    dest: str | Path | None = None,
    *,
    source: str | Path | None = None,
) -> Iterator[sqlite3.Connection]:
    """Writable, context-managed connection to the disposable copy (D6).

    Materializes the copy on first use (:func:`ensure_disposable_db`) and opens
    it read-write — the path ``update_account`` mutates without ever touching
    the canonical database.
    """
    path = ensure_disposable_db(dest, source=source)
    conn = get_connection(path, read_only=False)
    try:
        yield conn
    finally:
        conn.close()
