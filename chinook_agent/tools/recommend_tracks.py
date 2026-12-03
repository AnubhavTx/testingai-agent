"""``recommend_tracks`` — semantic recommendations grounded in purchase history (D4, D8).

The taste signal is built *only* from the session customer's own purchases —
identity comes from runtime context (never a tool argument), and the SQL that
gathers owned tracks is scoped ``WHERE i.CustomerId = ?``, exactly like
:mod:`chinook_agent.tools.get_invoices`.

From those purchases we derive the customer's top genres and artists and search
the catalog index (:mod:`chinook_agent.recommend`) **once per facet**, then
round-robin merge the hits. We deliberately do *not* embed one concatenated
"Rock, Latin, Reggae …" string: fusing diverse tastes into a single query
vector collapses them toward a blurred midpoint that discriminates poorly (an
out-of-taste genre scores almost as high as the real ones). Searching each
facet independently keeps the tastes distinct and lets a multi-genre customer
get some of each. Tracks the customer already owns are excluded, so
recommendations are always fresh.

The catalog itself is *not* re-embedded per call: the cached index built by
``scripts/build_catalog_index.py`` is loaded once and reused (D8).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from itertools import zip_longest
from typing import Any

import numpy as np
from langchain_core.tools import tool

from chinook_agent import db
from chinook_agent.context import current_customer_id
from chinook_agent.recommend import CatalogIndex, SearchResult, embed_query, get_index

# Defaults for the recommendation count: a sensible handful, hard-capped so the
# model can't request an unboundedly large (and slow) result set.
DEFAULT_LIMIT = 5
MAX_LIMIT = 20

# How many of the customer's top genres / artists become search facets. Enough
# to span a taste without chasing every one-off purchase.
_TOP_GENRES = 3
_TOP_ARTISTS = 5

# One catalog row per track the customer has purchased, scoped to that customer.
# Mirrors the join in build_catalog_index so artist/genre line up with the index;
# DISTINCT because a track bought twice is still one owned track.
_OWNED_SQL = """
SELECT DISTINCT
    t.TrackId   AS track_id,
    t.Name      AS name,
    ar.Name     AS artist,
    g.Name      AS genre
FROM InvoiceLine il
JOIN Invoice i  ON i.InvoiceId = il.InvoiceId
JOIN Track t    ON t.TrackId   = il.TrackId
LEFT JOIN Album al  ON al.AlbumId  = t.AlbumId
LEFT JOIN Artist ar ON ar.ArtistId = al.ArtistId
LEFT JOIN Genre g   ON g.GenreId   = t.GenreId
WHERE i.CustomerId = ?
"""


def _owned_tracks(customer_id: int) -> list[dict[str, Any]]:
    """Return the distinct tracks ``customer_id`` has purchased.

    Scoped ``WHERE i.CustomerId = ?`` so it can only ever surface this
    customer's purchases — the recommender's privacy guarantee is the same
    architectural one as the other data tools (D5). ``customer_id`` is an
    explicit argument so the scoping is unit-testable without a live runtime.
    """
    return [dict(row) for row in db.query(_OWNED_SQL, [customer_id])]


def _taste_profile(owned: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """The customer's top genres and artists, most-common first.

    Summarizes the purchase history into the handful of tastes the customer
    reaches for most, rather than everything they ever bought. Either list may
    be empty (e.g. no purchases, or NULL genres).
    """
    genres = Counter(t["genre"] for t in owned if t.get("genre"))
    artists = Counter(t["artist"] for t in owned if t.get("artist"))
    return (
        [g for g, _ in genres.most_common(_TOP_GENRES)],
        [a for a, _ in artists.most_common(_TOP_ARTISTS)],
    )


def _to_rec(hit: SearchResult, matched: str) -> dict[str, Any]:
    """Shape one search hit into a recommendation, tagged with the matching facet."""
    return {
        "track_id": hit.track_id,
        "name": hit.name,
        "artist": hit.artist,
        "album": hit.album,
        "genre": hit.genre,
        "score": round(hit.score, 4),
        "matched": matched,
    }


def _merge(per_facet: list[tuple[str, list[SearchResult]]], limit: int) -> list[dict[str, Any]]:
    """Round-robin interleave per-facet hits into ``<= limit`` unique recs.

    Takes the rank-0 hit of every facet, then every rank-1 hit, and so on, so
    the spread of the customer's tastes is represented instead of one facet
    dominating the list. A track surfaced by several facets is kept once, at its
    first (best-ranked) appearance, tagged with the facet that surfaced it.
    """
    labels = [label for label, _ in per_facet]
    hit_lists = [hits for _, hits in per_facet]
    seen: set[int] = set()
    recs: list[dict[str, Any]] = []
    for tier in zip_longest(*hit_lists):
        for label, hit in zip(labels, tier, strict=True):
            if hit is None or hit.track_id in seen:
                continue
            seen.add(hit.track_id)
            recs.append(_to_rec(hit, label))
            if len(recs) >= limit:
                return recs
    return recs


def _recommend(
    customer_id: int,
    *,
    limit: int = DEFAULT_LIMIT,
    index: CatalogIndex | None = None,
    embed: Callable[[str], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Recommend ``limit`` catalog tracks for ``customer_id``, excluding owned ones.

    ``index`` / ``embed`` are injectable so the grounding-and-exclusion logic is
    testable without loading the (heavy, downloaded) embedding model; in
    production they default to the process-wide cached catalog index and the
    real query embedder (resolved at call time, so they stay monkeypatch-able).
    """
    embed = embed or embed_query
    limit = max(1, min(limit, MAX_LIMIT))
    owned = _owned_tracks(customer_id)
    owned_ids = {t["track_id"] for t in owned}
    genres, artists = _taste_profile(owned)
    facets = genres + artists

    if not facets:
        # No purchase history to ground on — say so rather than recommending blind.
        return {
            "based_on": {"genres": [], "artists": [], "owned_track_count": 0},
            "recommendations": [],
            "note": "No purchase history yet — ask the customer about genres or "
            "artists they like, or use search_catalog.",
        }

    catalog = index if index is not None else get_index()
    # One independent search per taste facet (rather than one blurred multi-taste
    # query). k=limit per facet leaves enough candidates to fill `limit` after
    # de-duplication and owned-track exclusion.
    per_facet = [
        (facet, catalog.search(embed(facet), k=limit, exclude_track_ids=owned_ids))
        for facet in facets
    ]
    return {
        "based_on": {
            "genres": genres,
            "artists": artists,
            "owned_track_count": len(owned_ids),
        },
        "recommendations": _merge(per_facet, limit),
    }


@tool
def recommend_tracks(limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    """Recommend catalog tracks for the signed-in customer, based on their purchases.

    Builds a taste profile from the customer's own purchase history (their top
    genres and artists) and returns semantically similar catalog tracks they do
    **not** already own. ``limit`` caps how many to return (default 5). Use this
    when the customer asks for recommendations, "what should I listen to next",
    or similar. For searching the catalog by a specific artist/genre the
    customer names, use ``search_catalog`` instead.
    """
    return _recommend(current_customer_id(), limit=limit)
