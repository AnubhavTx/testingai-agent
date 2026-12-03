"""Create or refresh the Chinook eval dataset in LangSmith (EU region — D9, D11).

Reads the committed artifact (``data/evals/support_evals.jsonl``) and pushes it
to a LangSmith dataset. Environment is loaded through
:func:`chinook_agent.config.load_env`, so the **EU** endpoint is guaranteed even
when ``.env`` omits ``LANGSMITH_ENDPOINT``. Difficulty/category travel as
example metadata, and each example is assigned to a split named after its
difficulty (easy/medium/hard) so experiments can run per-tier.

    uv run scripts/upload_evals.py                  # create; refuse if it exists
    uv run scripts/upload_evals.py --replace        # delete + recreate
    uv run scripts/upload_evals.py --name my-evals   # override the dataset name
    uv run scripts/upload_evals.py --studio          # Studio-runnable variant
    just upload-evals --replace

``--studio`` uploads a parallel ``<name>-studio`` dataset whose inputs are the
agent's native ``{"messages": [...]}`` state, so an experiment can be launched
from the "Run in LangGraph Studio" button (the default dataset's
``{"question", ...}`` inputs make Studio report "missing required field:
messages"). Set ``customer_id`` in Studio's run context panel — identity is not
carried in the inputs (D5).

Requires a populated ``.env`` (LANGSMITH_API_KEY; LANGSMITH_ENDPOINT defaults to
EU). Nothing leaves your machine until you run this.
"""

from __future__ import annotations

import argparse
import os
import sys

from chinook_agent import evals
from chinook_agent.config import load_env


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--name",
        default=None,
        help="LangSmith dataset name (defaults to the canonical name, or the "
        "-studio name when --studio is set)",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="delete an existing dataset of this name and recreate it",
    )
    parser.add_argument(
        "--studio",
        action="store_true",
        help="reshape inputs to the agent's native {\"messages\": [...]} state "
        "so the dataset is runnable from the LangGraph Studio button",
    )
    args = parser.parse_args()

    name = args.name or (evals.STUDIO_DATASET_NAME if args.studio else evals.DATASET_NAME)
    description = evals.STUDIO_DATASET_DESCRIPTION if args.studio else evals.DATASET_DESCRIPTION
    to_examples = evals.to_studio_examples if args.studio else evals.to_examples

    # Route through config so the EU endpoint (D11) is the resolved default.
    load_env()

    try:
        from langsmith import Client
    except ImportError:
        sys.exit("langsmith not installed - run `uv sync`")

    rows = evals.load_jsonl()
    client = Client()
    print(f"LangSmith endpoint: {os.environ.get('LANGSMITH_ENDPOINT', '(unset)')}")

    if client.has_dataset(dataset_name=name):
        if not args.replace:
            sys.exit(
                f"dataset '{name}' already exists. Re-run with --replace to "
                "delete and recreate it, or pass --name to use a different name."
            )
        client.delete_dataset(dataset_name=name)
        print(f"deleted existing dataset '{name}'")

    dataset = client.create_dataset(
        dataset_name=name,
        description=description,
    )
    client.create_examples(dataset_id=dataset.id, examples=to_examples(rows))

    print(f"uploaded {len(rows)} examples to dataset '{name}' (id={dataset.id})")
    print("splits: easy / medium / hard (by difficulty); category lives in metadata")
    if args.studio:
        print(
            f"Studio variant: set customer_id={evals.DEMO_CUSTOMER_ID} in the run "
            "context panel; inputs carry only `messages` (D5)."
        )


if __name__ == "__main__":
    main()
