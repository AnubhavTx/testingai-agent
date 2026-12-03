"""Tests for recommend_tracks — privacy scoping, owned-exclusion, shape (T4.3 / D4, D8).

The grounding-and-exclusion logic is exercised with a toy index and a stub
embedder so it runs without the (heavy, downloaded) embedding model. The real
DB supplies purchase history (fast, no model). One end-to-end test uses the
built catalog index and is skipped when it has not been built yet.
"""

import sys

import numpy as np
import pytest
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.runtime import CONF, CONFIG_KEY_RUNTIME, Runtime

from chinook_agent import recommend
from chinook_agent.context import ChinookContext
from chinook_agent.recommend import INDEX_DIR, CatalogIndex, SearchResult
from chinook_agent.tools.recommend_tracks import (
    MAX_LIMIT,
    _merge,
    _owned_tracks,
    _recommend,
    _taste_profile,
    recommend_tracks,
)

# The package __init__ re-exports the `recommend_tracks` *tool* under the same
# dotted name as the submodule, so `import ... as` resolves to the tool. Reach
# the real module through sys.modules to monkeypatch its globals.
recommend_tracks_mod = sys.modules["chinook_agent.tools.recommend_tracks"]


def _runtime_config(customer_id: int | None) -> dict:
    context = ChinookContext(customer_id=customer_id)
    return {CONF: {CONFIG_KEY_RUNTIME: Runtime(context=context)}}


def _index_from(owned_ids: list[int], extra_ids: list[int]) -> CatalogIndex:
    """A 2-D toy index containing some owned and some unowned tracks."""
    ids = owned_ids + extra_ids
    embeddings = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(ids), 1))
    metadata = [
        {"track_id": i, "name": f"T{i}", "artist": "A", "album": "Al", "genre": "Rock"} for i in ids
    ]
    return CatalogIndex(embeddings=embeddings, metadata=metadata)


def _stub_embed(_text: str) -> np.ndarray:
    return np.array([1.0, 0.0], dtype=np.float32)


# --- privacy scoping: owned set is scoped to the context customer -------------


def test_owned_tracks_are_scoped_per_customer():
    a = {t["track_id"] for t in _owned_tracks(1)}
    b = {t["track_id"] for t in _owned_tracks(2)}
    assert a and b and a.isdisjoint(b)


def test_recommendations_exclude_owned_tracks():
    owned = [t["track_id"] for t in _owned_tracks(1)]
    assert owned, "customer 1 should have purchases to ground on"
    index = _index_from(owned_ids=owned[:3], extra_ids=[-1, -2, -3])
    result = _recommend(1, limit=5, index=index, embed=_stub_embed)

    rec_ids = {r["track_id"] for r in result["recommendations"]}
    assert rec_ids.isdisjoint(set(owned)), "must never recommend an owned track"
    assert rec_ids == {-1, -2, -3}


# --- behaviour & shape --------------------------------------------------------


def test_no_identity_parameter_is_exposed():
    # Only the limit knob is model-fillable — there is no slot for a customer_id.
    assert set(recommend_tracks.args) == {"limit"}


def test_limit_is_capped():
    index = _index_from(owned_ids=[], extra_ids=list(range(-50, 0)))
    result = _recommend(1, limit=1000, index=index, embed=_stub_embed)
    assert len(result["recommendations"]) <= MAX_LIMIT


def test_result_shape_and_grounding():
    index = _index_from(owned_ids=[], extra_ids=[-1, -2])
    result = _recommend(1, limit=2, index=index, embed=_stub_embed)
    assert {"based_on", "recommendations"} <= result.keys()
    assert result["based_on"]["owned_track_count"] > 0
    rec = result["recommendations"][0]
    assert {"track_id", "name", "artist", "album", "genre", "score"} <= rec.keys()


def test_taste_profile_ranks_genres_and_artists_by_frequency():
    owned = [
        {"genre": "Rock", "artist": "AC/DC"},
        {"genre": "Rock", "artist": "Metallica"},
        {"genre": "Jazz", "artist": "Miles Davis"},
    ]
    genres, artists = _taste_profile(owned)
    assert genres[0] == "Rock"  # most common genre first
    assert set(artists) == {"AC/DC", "Metallica", "Miles Davis"}


def _sr(track_id: int, score: float) -> SearchResult:
    return SearchResult(
        track_id=track_id, name=f"T{track_id}", artist="A", album="Al", genre="G", score=score
    )


def test_merge_round_robins_across_facets():
    # One result from each facet in turn, so both tastes are represented.
    rock = [_sr(1, 0.9), _sr(2, 0.8), _sr(3, 0.7)]
    latin = [_sr(4, 0.95), _sr(5, 0.85)]
    merged = _merge([("Rock", rock), ("Latin", latin)], limit=4)
    assert [m["track_id"] for m in merged] == [1, 4, 2, 5]
    assert merged[0]["matched"] == "Rock" and merged[1]["matched"] == "Latin"


def test_merge_dedups_keeping_first_facet():
    # Track 1 surfaces in both facets; kept once, tagged with the facet that
    # reached it first in round-robin order.
    rock = [_sr(1, 0.9), _sr(2, 0.8)]
    latin = [_sr(1, 0.99), _sr(3, 0.7)]
    merged = _merge([("Rock", rock), ("Latin", latin)], limit=10)
    assert [m["track_id"] for m in merged] == [1, 2, 3]
    assert merged[0]["matched"] == "Rock"


def test_no_purchase_history_returns_note_not_blind_recs():
    # A customer id with no purchases yields an empty, explained result.
    result = _recommend(0, limit=5, index=_index_from([], [-1]), embed=_stub_embed)
    assert result["recommendations"] == []
    assert "note" in result


# --- runtime context wiring & end-to-end --------------------------------------


def test_tool_reads_customer_from_runtime_context(monkeypatch):
    # Drive the @tool wrapper through the real get_runtime() path; stub the
    # index + embedder so no model download is needed.
    owned = [t["track_id"] for t in _owned_tracks(1)]
    index = _index_from(owned_ids=owned[:2], extra_ids=[-1, -2])
    monkeypatch.setattr(recommend_tracks_mod, "get_index", lambda: index)
    monkeypatch.setattr(recommend_tracks_mod, "embed_query", _stub_embed)

    token = var_child_runnable_config.set(_runtime_config(1))
    try:
        result = recommend_tracks.func(limit=2)
    finally:
        var_child_runnable_config.reset(token)
    assert {r["track_id"] for r in result["recommendations"]} == {-1, -2}


@pytest.mark.skipif(
    not (INDEX_DIR / "embeddings.npy").exists(),
    reason="catalog index not built (run `just build-index`)",
)
def test_end_to_end_recommendations_are_fresh_and_grounded():
    recommend.get_index.cache_clear()
    owned = {t["track_id"] for t in _owned_tracks(1)}
    result = _recommend(1, limit=5)
    rec_ids = {r["track_id"] for r in result["recommendations"]}
    assert len(rec_ids) == 5
    assert rec_ids.isdisjoint(owned)
    assert result["based_on"]["genres"]
