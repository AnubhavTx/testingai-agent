"""Regenerate the eval-set JSONL artifact from its typed Python source (D9).

The dataset itself lives in :mod:`chinook_agent.evals` (the editable, type-checked
source of truth). This script is the thin entry point that validates it and
writes the portable ``data/evals/support_evals.jsonl`` that
``scripts/upload_evals.py`` pushes to LangSmith.

    uv run scripts/build_evals.py        # regenerate the JSONL
    just build-evals
"""

from __future__ import annotations

from chinook_agent import evals


def main() -> None:
    count = evals.write_jsonl()
    by_diff, by_cat = evals.summarize(evals.EVALS)
    print(f"wrote {count} eval rows -> {evals.EVALS_JSONL}")
    print("  by difficulty:", dict(sorted(by_diff.items())))
    print("  by category:  ", dict(sorted(by_cat.items())))


if __name__ == "__main__":
    main()
