"""Local authored fixtures exercise ARC conversion, provenance and selection."""
import hashlib

import pytest

from neural_weight_lab.benchmarks import ARC_LICENSE, ARC_REPO, ARC_REVISION, import_arc_rows
from neural_weight_lab.multiple_choice import validate_multiple_choice


def rows():
    return [{"id": f"authored-{index}", "question": f"Example question {index} authored for this test?",
             "choices": {"label": ["B", "A", "D", "C"], "text": ["first", "second", "third", "fourth"]},
             "answerKey": "A"} for index in range(6)]


def convert(items=None, **kwargs):
    settings = {"limit": 3, "source_file_sha256": "d" * 64}
    settings.update(kwargs)
    return import_arc_rows(rows() if items is None else items, **settings)


def test_import_preserves_explicit_labels_format_license_and_source_identity():
    result = convert(source_file="ARC-Easy/test-00000-of-00001.parquet")
    assert result["source"]["dataset"] == ARC_REPO
    assert result["source"]["revision"] == ARC_REVISION
    assert result["source"]["license"] == ARC_LICENSE
    assert result["source"]["file_sha256"] == "d" * 64
    assert result["source"]["split"] == "test"
    assert "caller" in result["source"]["verification"].lower()
    assert "unknown" in result["source"]["verification"].lower()
    for row in result["examples"]:
        assert row["choices"] == [" first", " second", " third", " fourth"]
        assert row["answer"] == 1  # A is explicitly the second option, not index zero.
        assert row["prompt"].startswith("Question: Example question ") and row["prompt"].endswith("\nAnswer:")
        assert row["split"] == "holdout"
    assert validate_multiple_choice(result) == result


def test_hash_selection_is_order_invariant_and_unrelated_to_answer_values():
    source = rows()
    before = convert(source, seed=4)
    assert convert(list(reversed(source)), seed=4) == before
    expected = sorted(source, key=lambda row: hashlib.sha256(f"4:{row['id']}".encode()).hexdigest())[:3]
    assert [row["id"] for row in before["examples"]] == [row["id"] for row in expected]
    changed = [{**row, "answerKey": "C"} for row in source]
    after = convert(changed, seed=4)
    assert before["source"]["selection"]["selected_ids"] == after["source"]["selection"]["selected_ids"]
    assert before["dataset_sha256"] != after["dataset_sha256"]
    assert len(before["examples"]) == 3 and before["source"]["selection"]["population_examples"] == 6


def test_original_arc_json_and_integer_labels_map_by_label_not_offset():
    source = [{"id": "authored-original", "question": {"stem": "A locally authored question?", "choices": [
        {"label": "2", "text": "two"}, {"label": "1", "text": "one"}, {"label": "5", "text": "five"}]}, "answerKey": 1}]
    result = convert(source, limit=1, source_split="train", split="edit")
    assert result["examples"][0]["answer"] == 1
    assert result["examples"][0]["choices"] == [" two", " one", " five"]
    assert result["source"]["split"] == "train" and result["split_counts"]["edit"] == 1


def test_import_preserves_scientific_case_and_compatibility_symbols():
    source = [{"id": "authored-units", "question": "Select a case-sensitive scientific unit.",
               "choices": {"label": ["A", "B", "C", "D"], "text": ["mW", "MW", "x²", "x2"]},
               "answerKey": "A"}]
    result = convert(source, limit=1)
    assert result["examples"][0]["choices"] == [" mW", " MW", " x²", " x2"]


@pytest.mark.parametrize("kwargs,match", [
    ({"source_revision": "a" * 40}, "pinned"),
    ({"source_file_sha256": "not-a-hash"}, "SHA-256"),
    ({"seed": True}, "seed"),
    ({"limit": True}, "limit"),
    ({"limit": 257}, "limit"),
    ({"limit": 7}, "larger"),
    ({"config": "unknown"}, "official"),
    ({"source_split": "holdout"}, "source splits"),
    ({"split": "test"}, "Destination"),
    ({"source_file": "../outside.parquet"}, "relative"),
    ({"source_file": "C:\\private\\source.parquet"}, "relative"),
])
def test_import_rejects_ambiguous_or_invented_source_protocol(kwargs, match):
    with pytest.raises(ValueError, match=match):
        convert(**kwargs)


def test_bad_source_rows_are_rejected_instead_of_replacing_selected_examples():
    source = rows()
    source[-1]["answerKey"] = "missing-label"
    with pytest.raises(ValueError, match="absent"):
        convert(source, limit=1)
    source = rows()
    source[-1]["id"] = source[0]["id"]
    with pytest.raises(ValueError, match="Duplicate ARC source id"):
        convert(source, limit=1)
    source = rows()
    source[0]["choices"]["label"] = ["A", "A", "C", "D"]
    with pytest.raises(ValueError, match="unique"):
        convert(source)
    source = rows()
    source[0]["choices"]["text"].pop()
    with pytest.raises(ValueError, match="equal length"):
        convert(source)
