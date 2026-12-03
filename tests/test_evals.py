"""Eval-dataset tests for T6.1 (D9).

Lock the structural invariants the judges (T6.2/T6.3) and the runner (T6.4)
depend on, and prove the build → JSONL → LangSmith-example pipeline round-trips.
The dataset is a *living* artifact (D9), so these assert invariants — not a
frozen row count.
"""

import json

from chinook_agent import evals


def test_validate_passes_on_the_shipped_dataset():
    # Raises on any violation; reaching the assert means the dataset is clean.
    evals.validate(evals.EVALS)
    assert len(evals.EVALS) > 0


def test_ids_are_unique():
    ids = [row["id"] for row in evals.EVALS]
    assert len(ids) == len(set(ids))


def test_validate_rejects_duplicate_ids():
    dupe = [evals.EVALS[0], evals.EVALS[0]]
    try:
        evals.validate(dupe)
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("expected ValueError on duplicate ids")


def test_serialize_prepends_session_customer_id():
    records = evals.serialize(evals.EVALS)
    assert len(records) == len(evals.EVALS)
    assert all(r["customer_id"] == evals.DEMO_CUSTOMER_ID for r in records)
    # customer_id must be the first key so the JSONL matches the documented schema.
    assert next(iter(records[0])) == "customer_id"


def test_jsonl_round_trips(tmp_path):
    path = tmp_path / "support_evals.jsonl"
    count = evals.write_jsonl(path)

    assert count == len(evals.EVALS)
    loaded = evals.load_jsonl(path)
    assert loaded == evals.serialize(evals.EVALS)
    # Every line is valid JSON on its own (true JSONL).
    for line in path.read_text(encoding="utf-8").splitlines():
        json.loads(line)


def test_committed_artifact_is_in_sync_with_the_source():
    # The checked-in JSONL must equal what build_evals would regenerate, so the
    # uploader never pushes stale rows. Run `just build-evals` if this fails.
    assert evals.load_jsonl() == evals.serialize(evals.EVALS)


def test_to_examples_shape_and_splits():
    examples = evals.to_examples(evals.serialize(evals.EVALS))
    assert len(examples) == len(evals.EVALS)
    for ex in examples:
        assert set(ex["inputs"]) == {"question", "customer_id"}
        assert set(ex["outputs"]) == {"reference_answer", "expected_behavior"}
        assert ex["metadata"]["eval_id"]
        assert ex["split"] in evals.DIFFICULTIES
