"""Build the catalog embedding index (T3.2, D8 — local OSS backend).

Embeds every track in the Chinook catalog with ``fastembed`` running
``BAAI/bge-small-en-v1.5`` (ONNX runtime — no torch, no API key, fully offline)
and writes a cached artifact under ``data/catalog_index/``:

- ``embeddings.npy``  — float32 matrix, ``(n_tracks, 384)``, L2-normalized.
- ``metadata.json``   — parallel per-row track metadata (id, name, artist, …).
- ``manifest.json``   — model name, dim, row count, and a hash of the embedded
                        texts, so a re-run is idempotent (skips re-embedding
                        when the cache already matches the catalog + model).

``recommend.py`` loads this artifact at runtime and does cosine-similarity
search in plain NumPy (no vector DB) — see D8.

Usage::

    uv run scripts/build_catalog_index.py            # build if stale, else skip
    uv run scripts/build_catalog_index.py --force     # always rebuild
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from chinook_agent import db
from chinook_agent.recommend import (
    EMBEDDING_MODEL,
    INDEX_DIR,
    catalog_text,
    new_embedder,
)

# Each catalog row joins Track → Album → Artist with an optional Genre. Album
# and genre may be NULL for a track; the recommender tolerates either.
_CATALOG_SQL = """
SELECT
    t.TrackId   AS track_id,
    t.Name      AS name,
    ar.Name     AS artist,
    al.Title    AS album,
    g.Name      AS genre
FROM Track t
LEFT JOIN Album al  ON al.AlbumId  = t.AlbumId
LEFT JOIN Artist ar ON ar.ArtistId = al.ArtistId
LEFT JOIN Genre g   ON g.GenreId   = t.GenreId
ORDER BY t.TrackId
"""


def load_catalog() -> list[dict[str, object]]:
    """Read the catalog (one row per track) from the canonical database."""
    rows = db.query(_CATALOG_SQL)
    return [
        {
            "track_id": r["track_id"],
            "name": r["name"],
            "artist": r["artist"],
            "album": r["album"],
            "genre": r["genre"],
        }
        for r in rows
    ]


def _texts_hash(texts: list[str]) -> str:
    """Stable hash of the embedded corpus — the cache-freshness fingerprint."""
    h = hashlib.sha256()
    for text in texts:
        h.update(text.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _is_fresh(manifest_path: Path, model: str, texts_hash: str) -> bool:
    """True if a cached manifest matches the current model + corpus."""
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    return manifest.get("model") == model and manifest.get("texts_hash") == texts_hash


def build(*, force: bool = False) -> Path:
    """Build (or refresh) the catalog index; return the output directory.

    Idempotent: when ``data/catalog_index/`` already holds an index built from
    the same model and the same catalog text, the embedding step is skipped
    unless ``force`` is set.
    """
    catalog = load_catalog()
    texts = [catalog_text(row) for row in catalog]
    texts_hash = _texts_hash(texts)

    manifest_path = INDEX_DIR / "manifest.json"
    if not force and _is_fresh(manifest_path, EMBEDDING_MODEL, texts_hash):
        print(f"Index is fresh ({len(catalog)} tracks) — skipping. Use --force to rebuild.")
        return INDEX_DIR

    # Built via the shared factory so the model loads from (and warms) the same
    # pinned cache dir the runtime uses — and only when we actually embed, so a
    # no-op idempotent re-run stays fast.
    print(f"Embedding {len(texts)} catalog rows with {EMBEDDING_MODEL} …")
    model = new_embedder()
    vectors = np.array(list(model.embed(texts)), dtype=np.float32)

    # L2-normalize so a plain dot product at query time is cosine similarity.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.maximum(norms, 1e-12)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / "embeddings.npy", vectors)
    (INDEX_DIR / "metadata.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2))
    manifest = {
        "model": EMBEDDING_MODEL,
        "dim": int(vectors.shape[1]),
        "count": int(vectors.shape[0]),
        "texts_hash": texts_hash,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"Wrote index: {vectors.shape[0]}×{vectors.shape[1]} → {INDEX_DIR}")
    return INDEX_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild even when the cached index already matches the catalog.",
    )
    args = parser.parse_args()
    build(force=args.force)


if __name__ == "__main__":
    main()
