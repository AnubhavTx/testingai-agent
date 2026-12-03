"""Tests for the semantic recommender index helpers (T3.2 / D8).

The cosine-search helper is exercised with hand-built vectors so the core
ranking logic is verified without the (heavy, downloaded) embedding model or the
on-disk artifact. One end-to-end test builds a real query embedding and is
skipped when the cached index has not been built (e.g. a fresh CI checkout
before ``just build-index``).
"""

import numpy as np
import pytest

from chinook_agent import recommend
from chinook_agent.recommend import INDEX_DIR, CatalogIndex, catalog_text


def _unit(*values: float) -> list[float]:
    """A 2-D unit vector at the given coordinates (helper for fixtures)."""
    vec = np.asarray(values, dtype=np.float32)
    return list(vec / np.linalg.norm(vec))


def _toy_index() -> CatalogIndex:
    # Three tracks placed at distinct angles in a 2-D embedding space.
    embeddings = np.array([_unit(1, 0), _unit(0, 1), _unit(1, 1)], dtype=np.float32)
    metadata = [
        {"track_id": 10, "name": "East", "artist": "A", "album": "AlbumA", "genre": "Rock"},
        {"track_id": 20, "name": "North", "artist": "B", "album": "AlbumB", "genre": "Jazz"},
        {"track_id": 30, "name": "NE", "artist": "C", "album": "AlbumC", "genre": "Pop"},
    ]
    return CatalogIndex(embeddings=embeddings, metadata=metadata)


def test_catalog_text_joins_name_artist_genre():
    row = {"name": "Song", "artist": "Band", "album": "LP", "genre": "Rock"}
    assert catalog_text(row) == "Song — Band — Rock"


def test_catalog_text_omits_missing_fields():
    assert catalog_text({"name": "Solo", "artist": None, "genre": None}) == "Solo"


def test_search_ranks_by_cosine_similarity():
    index = _toy_index()
    results = index.search(np.array([1.0, 0.0], dtype=np.float32), k=3)
    # Nearest to "east" is track 10, then the diagonal 30, then orthogonal 20.
    assert [r.track_id for r in results] == [10, 30, 20]
    assert results[0].score == pytest.approx(1.0, abs=1e-5)


def test_search_respects_k():
    assert len(_toy_index().search(np.array([1.0, 1.0], dtype=np.float32), k=2)) == 2


def test_search_excludes_owned_tracks():
    index = _toy_index()
    results = index.search(np.array([1.0, 0.0], dtype=np.float32), k=3, exclude_track_ids={10})
    ids = [r.track_id for r in results]
    assert 10 not in ids
    assert ids == [30, 20]


def test_search_normalizes_unnormalized_query():
    index = _toy_index()
    # A scaled query must rank identically to its unit version.
    scaled = index.search(np.array([5.0, 0.0], dtype=np.float32), k=3)
    unit = index.search(np.array([1.0, 0.0], dtype=np.float32), k=3)
    assert [r.track_id for r in scaled] == [r.track_id for r in unit]


def test_mismatched_metadata_raises():
    with pytest.raises(ValueError, match="index mismatch"):
        CatalogIndex(embeddings=np.zeros((2, 4), dtype=np.float32), metadata=[{"track_id": 1}])


@pytest.mark.skipif(
    not (INDEX_DIR / "embeddings.npy").exists(),
    reason="catalog index not built (run `just build-index`)",
)
def test_end_to_end_query_returns_plausible_tracks():
    recommend.get_index.cache_clear()
    index = recommend.get_index()
    assert index.embeddings.shape[1] == 384

    results = index.search(recommend.embed_query("heavy metal guitar"), k=5)
    assert len(results) == 5
    # The query is unambiguously metal; the top hit should reflect that genre.
    assert any("metal" in (r.genre or "").lower() for r in results)
