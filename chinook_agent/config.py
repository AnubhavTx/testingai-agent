"""Environment / configuration bootstrap (D11).

A single place that loads ``.env`` and pins LangSmith to the EU region, so the
agent and the eval runner resolve environment variables identically.

Deliberately *not* run at package import — importing :mod:`chinook_agent` stays
side-effect free (see ``__init__``); entry points call :func:`load_env`
explicitly.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# EU data-residency endpoint for LangSmith (D11) — the documented default,
# applied when the environment does not set ``LANGSMITH_ENDPOINT``.
LANGSMITH_EU_ENDPOINT = "https://eu.api.smith.langchain.com"

# Repo root = the parent of the chinook_agent package directory.
_REPO_ROOT = Path(__file__).resolve().parents[1]


def load_env(
    env_file: str | os.PathLike[str] | None = None,
    *,
    override: bool = False,
) -> None:
    """Load ``.env`` and ensure the EU LangSmith endpoint is the default.

    Idempotent and safe to call from every entry point. With ``override=False``
    (the default) variables already present in the process environment win, so
    explicit shell exports are respected. The EU endpoint is applied via
    ``setdefault``, making it the documented default only when neither the
    environment nor ``.env`` provides ``LANGSMITH_ENDPOINT``.

    Args:
        env_file: Path to the dotenv file. Defaults to ``.env`` at the repo root.
        override: Whether dotenv values override existing environment variables.
    """
    path = Path(env_file) if env_file is not None else _REPO_ROOT / ".env"
    load_dotenv(path, override=override)
    os.environ.setdefault("LANGSMITH_ENDPOINT", LANGSMITH_EU_ENDPOINT)
