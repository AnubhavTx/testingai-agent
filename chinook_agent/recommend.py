"""Semantic recommender — embedding index + nearest-catalog search (D8).

Local, no-second-vendor backend (D8 amendment, 2026-06-17 / OQ3): the catalog
is embedded offline with ``fastembed`` running ``BAAI/bge-small-en-v1.5`` (ONNX
runtime — no ``torch``, no API key) into an in-memory NumPy matrix cached under
``data/catalog_index/``. There is **no vector DB**: search is a plain cosine
similarity (dot product over L2-normalized vectors).

This module owns the index *contract*: the embedded-text shape
(:func:`catalog_text`), the artifact layout, the loader (:func:`load_index`),
and the search helper (:meth:`CatalogIndex.search`). ``scripts/build_catalog_index.py``
writes the artifact; ``recommend_tracks`` (T4.3) consumes it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

# Local OSS embedding model (D8 amendment). 384-dim, English, strong for its
# size; pulled and run via fastembed's ONNX runtime on first use.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Cached artifact location, resolved relative to the repo root so it works from
# any working directory or git worktree (mirrors db.DEFAULT_DB_PATH).
INDEX_DIR = Path(__file__).resolve().parents[1] / "data" / "catalog_index"

# Where fastembed caches the (~64MB ONNX) model weights. Pinned to a stable,
# gitignored repo-relative dir instead of fastembed's default OS temp dir
# (``$TMPDIR/fastembed_cache``), which macOS evicts — that would force a
# re-download on every cold run (and break a truly offline / CI run). Set once
# here so the build script and runtime share the same cache.
MODEL_CACHE_DIR = Path(__file__).resolve().parents[1] / ".fastembed_cache"


def catalog_text(row: dict[str, Any]) -> str:
    """The text embedded for one catalog row: track name + artist + genre (D8).

    Shared by the build script and any runtime re-embedding so the corpus
    fingerprint stays stable. NULL artist/genre are simply omitted.
    """
    parts = [row["name"]]
    if row.get("artist"):
        parts.append(row["artist"])
    if row.get("genre"):
        parts.append(row["genre"])
    return " — ".join(parts)


@dataclass(frozen=True)
class SearchResult:
    """One scored catalog hit returned by :meth:`CatalogIndex.search`."""

    track_id: int
    name: str
    artist: str | None
    album: str | None
    genre: str | None
    score: float


@dataclass(frozen=True)
class CatalogIndex:
    """In-memory catalog embedding index (D8).

    ``embeddings`` is an ``(n, dim)`` float32 matrix whose rows are
    L2-normalized; ``metadata[i]`` describes ``embeddings[i]``.
    """

    embeddings: np.ndarray
    metadata: list[dict[str, Any]]

    def __post_init__(self) -> None:
        if len(self.metadata) != self.embeddings.shape[0]:
            raise ValueError(
                f"index mismatch: {self.embeddings.shape[0]} vectors vs "
                f"{len(self.metadata)} metadata rows"
            )

    def search(
        self,
        query_vector: np.ndarray,
        *,
        k: int = 5,
        exclude_track_ids: set[int] | None = None,
    ) -> list[SearchResult]:
        """Return the ``k`` nearest catalog tracks to ``query_vector``.

        Cosine similarity, computed as a dot product because both the index
        rows and ``query_vector`` are L2-normalized. ``exclude_track_ids``
        drops tracks the customer already owns (used by ``recommend_tracks``)
        *before* truncating to ``k``, so the caller always gets ``k`` fresh
        recommendations when enough remain.
        """
        query = np.asarray(query_vector, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(query))
        if norm > 0:
            query = query / norm

        scores = self.embeddings @ query
        exclude = exclude_track_ids or set()

        # Rank high→low; skip owned tracks; stop once we have k.
        results: list[SearchResult] = []
        for idx in np.argsort(-scores):
            row = self.metadata[idx]
            if row["track_id"] in exclude:
                continue
            results.append(
                SearchResult(
                    track_id=row["track_id"],
                    name=row["name"],
                    artist=row.get("artist"),
                    album=row.get("album"),
                    genre=row.get("genre"),
                    score=float(scores[idx]),
                )
            )
            if len(results) >= k:
                break
        return results


def load_index(index_dir: Path | None = None) -> CatalogIndex:
    """Load the cached catalog index from disk.

    Raises :class:`FileNotFoundError` with a build hint if the artifact is
    missing — run ``uv run scripts/build_catalog_index.py`` (or ``just
    build-index``) first.
    """
    directory = index_dir or INDEX_DIR
    embeddings_path = directory / "embeddings.npy"
    metadata_path = directory / "metadata.json"
    if not embeddings_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Catalog index not found in {directory}. Build it with: "
            "uv run scripts/build_catalog_index.py"
        )
    embeddings = np.load(embeddings_path)
    metadata = json.loads(metadata_path.read_text())
    # Deliberately *not* validating manifest.json's model against EMBEDDING_MODEL
    # here. A stale-model index only degrades recommendation quality (query and
    # catalog vectors drift apart) — it doesn't break search — so for the demo we
    # prefer to keep serving rather than hard-fail the whole tool on a mismatch.
    # The fix is a one-command rebuild (`just build-index --force`); manifest.json
    # stays the build-time freshness check (see build_catalog_index._is_fresh).
    return CatalogIndex(embeddings=embeddings, metadata=metadata)


@lru_cache(maxsize=1)
def get_index() -> CatalogIndex:
    """Process-wide cached :func:`load_index` — the index is loaded once."""
    return load_index()


def new_embedder() -> Any:
    """Construct a fastembed model with the pinned, stable cache dir (D8).

    Shared by the runtime (:func:`_embedder`) and the offline build script so
    both populate and read the same :data:`MODEL_CACHE_DIR`.
    """
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=EMBEDDING_MODEL, cache_dir=str(MODEL_CACHE_DIR))


@lru_cache(maxsize=1)
def _embedder() -> Any:
    """Lazily construct the fastembed model (heavy ONNX load), cached."""
    return new_embedder()


def embed_query(text: str) -> np.ndarray:
    """Embed a query string with the same model used to build the index.

    Returns an L2-normalized float32 vector, ready for
    :meth:`CatalogIndex.search`.
    """
    vector = np.asarray(next(iter(_embedder().embed([text]))), dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector
