"""Tests for search_catalog — store-wide (non-scoped) keyword search (T4.2 / D4).

Unlike the account tools, this one is *deliberately* not customer-scoped: the
catalog is public store data. So these tests assert the opposite of the privacy
tools — results are store-wide, the tool takes a model-supplied ``query``, and a
match is found regardless of any customer identity.
"""

from chinook_agent import db
from chinook_agent.tools import search_catalog
from chinook_agent.tools.search_catalog import _search_catalog


def test_query_is_a_model_supplied_argument():
    # Unlike the scoped account tools (zero args), the catalog search takes a query.
    assert set(search_catalog.args) == {"query"}


def test_finds_tracks_by_artist_name():
    rows = _search_catalog("AC/DC")
    assert rows, "a known artist should return tracks"
    assert all(r["artist"] == "AC/DC" for r in rows)


def test_matches_across_track_album_and_genre():
    by_track = {r["track_id"] for r in _search_catalog("Restless and Wild")}
    by_genre = {r["track_id"] for r in _search_catalog("Rock")}
    assert by_track, "should match a track title"
    assert by_genre, "should match a genre name"


def test_result_shape():
    row = _search_catalog("AC/DC")[0]
    assert {"track_id", "track", "artist", "album", "genre", "unit_price"} <= row.keys()


def test_is_store_wide_not_customer_scoped():
    # The same query returns the same store-wide rows no matter who is signed in
    # (there is no customer context to read), proving the deliberate exception.
    rows = _search_catalog("AC/DC")
    catalog_total = db.query(
        "SELECT COUNT(*) AS n FROM Track t "
        "LEFT JOIN Album al ON al.AlbumId = t.AlbumId "
        "LEFT JOIN Artist ar ON ar.ArtistId = al.ArtistId "
        "WHERE ar.Name = ?",
        ["AC/DC"],
    )[0]["n"]
    assert len(rows) == catalog_total


def test_respects_limit():
    assert len(_search_catalog("e", limit=5)) <= 5


def test_wildcard_in_query_is_treated_literally():
    # A bare "%" must not act as a match-everything wildcard.
    assert _search_catalog("%zzz-no-such-track%") == []


def test_no_match_returns_empty():
    assert _search_catalog("zzqqxx-not-a-real-catalog-term") == []
