"""``search_catalog`` — keyword search over the store-wide music catalog (D4).

**The deliberate exception to privacy scoping.** Every other data tool reads
``customer_id`` from runtime context and scopes its SQL ``WHERE CustomerId = ?``
(D5). The catalog — tracks, albums, artists, genres — is *store-wide public
data*, not customer data, so this tool is intentionally **not** customer-scoped
and **does** take a model-supplied ``query`` argument. Keeping that exception
explicit (here and in the tool docstring) makes it a conscious decision rather
than a scoping oversight: there is no customer identity to leak through a
catalog lookup.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from chinook_agent import db

# Cap the rows returned to the model so a broad query (e.g. a common word) can't
# flood the context window with the whole catalog.
_DEFAULT_LIMIT = 25

# Escape character for user text used in a LIKE pattern, so literal ``%``/``_``
# in a query are matched as themselves rather than as wildcards. Shared by the
# two halves of the LIKE-escaping contract: ``_like_term`` (Python side) prefixes
# special chars with it, and the SQL ``... LIKE ? ESCAPE ?`` clause is told the
# same char marks a literal. Both halves MUST agree, hence one constant.
_LIKE_ESCAPE = "\\"


def _like_term(query: str) -> str:
    """Wrap ``query`` as a case-insensitive ``%...%`` LIKE term, wildcards escaped.

    The Python half of the ``ESCAPE`` contract (the SQL half is the ``ESCAPE ?``
    clause below). In a LIKE pattern ``%`` matches any run of characters and ``_``
    matches any single one, so a literal ``%``/``_`` in the user's query — or a
    bare ``%`` that would otherwise match the whole catalog — must be escaped to be
    taken literally. We prefix each special char with ``_LIKE_ESCAPE``; the escape
    char itself is escaped **first**, before we introduce new ones, otherwise we'd
    re-escape our own escapes.
    """
    escaped = (
        query.replace(_LIKE_ESCAPE, _LIKE_ESCAPE * 2)
        .replace("%", _LIKE_ESCAPE + "%")
        .replace("_", _LIKE_ESCAPE + "_")
    )
    return f"%{escaped}%"


def _search_catalog(query: str, limit: int = _DEFAULT_LIMIT) -> list[dict[str, Any]]:
    """Return catalog tracks matching ``query`` across track/album/artist/genre.

    Store-wide and **not** customer-scoped by design (catalog is public data).
    ``query`` is a plain argument so the search is unit-testable without a live
    runtime; the :func:`search_catalog` tool passes the model's query straight
    through. The term is matched through a ``?`` placeholder (never formatted
    into the SQL) with wildcards escaped, so the query text is data, not code.
    """
    term = _like_term(query)
    rows = db.query(
        "SELECT t.TrackId AS TrackId, t.Name AS Track, ar.Name AS Artist, "
        "al.Title AS Album, g.Name AS Genre, t.UnitPrice AS UnitPrice "
        "FROM Track t "
        "LEFT JOIN Album al ON al.AlbumId = t.AlbumId "
        "LEFT JOIN Artist ar ON ar.ArtistId = al.ArtistId "
        "LEFT JOIN Genre g ON g.GenreId = t.GenreId "
        # ``ESCAPE ?`` declares which char in the pattern marks a literal ``%``/``_``
        # (see ``_like_term``); passing it as a bound param keeps the SQL fully
        # static. The escape char is repeated once per LIKE — hence ``* 4`` below.
        "WHERE t.Name LIKE ? ESCAPE ? "
        "OR al.Title LIKE ? ESCAPE ? "
        "OR ar.Name LIKE ? ESCAPE ? "
        "OR g.Name LIKE ? ESCAPE ? "
        "ORDER BY ar.Name, al.Title, t.Name "
        "LIMIT ?",
        [term, _LIKE_ESCAPE] * 4 + [limit],
    )
    return [
        {
            "track_id": r["TrackId"],
            "track": r["Track"],
            "artist": r["Artist"],
            "album": r["Album"],
            "genre": r["Genre"],
            "unit_price": r["UnitPrice"],
        }
        for r in rows
    ]


@tool
def search_catalog(query: str) -> list[dict[str, Any]]:
    """Search the store's music catalog by keyword.

    Matches ``query`` against track titles, album titles, artist names, and
    genres, returning the tracks that match (with their artist, album, genre,
    and price). Use this to look up what music the store sells — for example to
    check whether an artist or album is available, or to browse a genre.

    This searches the **whole store catalog**, which is public information; it is
    not limited to the signed-in customer. Use ``recommend_tracks`` for
    personalized suggestions based on the customer's own purchase history.
    """
    return _search_catalog(query)
