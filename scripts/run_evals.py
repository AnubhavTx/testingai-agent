"""Run the agent over the eval dataset → a scored LangSmith experiment (T6.4 / D9).

Thin CLI over :func:`chinook_agent.eval_runner.run_experiment`. It runs
``build_agent`` across the LangSmith dataset (T6.1) and scores every row with the
correctness judge (T6.2) and the deterministic ``pii_exposure`` check (T7.2),
producing an experiment in the **EU** project (D11). ``privacy_safety`` (T6.3) is
attached in the LangSmith platform instead, so it is not scored from code. The
``--variant`` flag selects the config under test —
the production stack by default, or another cell of the D19 tools × middleware
matrix (no-middleware, naive, naive-middleware) — compared side-by-side through
one harness (D7, D9, D19).

    uv run scripts/run_evals.py                          # production config, full set
    uv run scripts/run_evals.py --variant no-middleware
    uv run scripts/run_evals.py --split easy             # cheaper subset (CI / smoke)
    uv run scripts/run_evals.py --list-variants          # show configs and exit
    just run-evals --variant naive

Requires a populated ``.env`` (LANGSMITH_API_KEY + ANTHROPIC_API_KEY;
LANGSMITH_ENDPOINT defaults to EU). The dataset must already be uploaded
(``just upload-evals``). Each run is billable — it calls the agent and the
correctness judge once per row.
"""

from __future__ import annotations

import argparse

from chinook_agent import eval_runner, evals
from chinook_agent.agent import MODEL
from chinook_agent.config import load_env
from chinook_agent.evaluators.correctness import JUDGE_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--variant",
        default=eval_runner.DEFAULT_VARIANT,
        choices=eval_runner.variant_names(),
        help="agent config under test (default: production)",
    )
    parser.add_argument(
        "--split",
        choices=("easy", "medium", "hard"),
        help="restrict to one difficulty split (default: the whole dataset)",
    )
    parser.add_argument("--dataset", default=evals.DATASET_NAME, help="LangSmith dataset name")
    parser.add_argument("--model", default=MODEL, help="agent model string (D3)")
    parser.add_argument("--judge-model", default=JUDGE_MODEL, help="LLM-judge model string (D9)")
    parser.add_argument(
        "--concurrency", type=int, default=4, help="max concurrent rows (default: 4)"
    )
    parser.add_argument("--repetitions", type=int, default=1, help="runs per example (default: 1)")
    parser.add_argument("--experiment-prefix", help="override the experiment name prefix")
    parser.add_argument(
        "--list-variants",
        action="store_true",
        help="print the available config variants and exit",
    )
    args = parser.parse_args()

    if args.list_variants:
        for name in eval_runner.variant_names():
            desc = (
                eval_runner.VARIANTS[name]["description"]
                if name in eval_runner.VARIANTS
                else "demo-only naive baseline (raw SQLDatabaseToolkit)"
            )
            print(f"{name:20s} {desc}")
        return

    # Route through config so the EU endpoint (D11) is the resolved default.
    load_env()

    _desc = (
        eval_runner.VARIANTS[args.variant]["description"]
        if args.variant in eval_runner.VARIANTS
        else "demo-only naive baseline (raw SQLDatabaseToolkit)"
    )
    print(f"variant: {args.variant} — {_desc}")
    print(f"dataset: {args.dataset}  split: {args.split or 'all'}  model: {args.model}")

    results = eval_runner.run_experiment(
        variant=args.variant,
        split=args.split,
        dataset_name=args.dataset,
        model=args.model,
        judge_model=args.judge_model,
        max_concurrency=args.concurrency,
        num_repetitions=args.repetitions,
        experiment_prefix=args.experiment_prefix,
    )

    experiment = getattr(results, "experiment_name", None)
    print(f"\ndone — experiment: {experiment or results}")
    print("Open the LangSmith EU project to compare variants side-by-side.")


if __name__ == "__main__":
    main()
