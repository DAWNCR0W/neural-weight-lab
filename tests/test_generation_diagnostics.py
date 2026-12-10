"""Termination observations must not silently redefine returned-answer scores."""
from __future__ import annotations

import copy

import pytest

from neural_weight_lab.evaluation import (
    answer_metrics, compare_evaluation, generation_diagnostics, paired_generation_diagnostics,
)
from neural_weight_lab.evaluation_suites import _suite_generation_diagnostics, compare_suite
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace


def observation(identity, text="yes", reason="eos", *, target="yes", score=-1.0):
    return {"id": identity, "prompt": f"Question {identity}", "target": target, "answers": [target],
            "group": "fixed", "split": "holdout", "completion": text, "generated_tokens": 2,
            "stop_reason": reason, "matched_stop": "\n" if reason == "stop_sequence" else None,
            "metrics": {**answer_metrics(text, [target]), "mean_target_logprob": score}}


def test_matching_capped_string_is_not_an_observed_completed_generation():
    row = observation("capped", reason="length")
    before = copy.deepcopy(row)
    result = generation_diagnostics([row])
    assert result["stop_reasons"] == {"eos": 0, "stop_sequence": 0, "length": 1, "unknown": 0}
    assert result["observed_stop_count"] == 0 and result["length_limit_count"] == 1
    assert result["matching_answers"]["normalized_exact_match"] == {
        "observed_stop": 0, "length_limit": 1, "unknown": 0}
    # The diagnostic leaves the original scoring rule and evidence unchanged.
    assert row == before and row["metrics"]["exact_match"] == 1.0


def test_legacy_unknown_metadata_does_not_become_completed_or_failed():
    rows = [observation("missing"), observation("invalid", reason=["eos"]),
            observation("stop", reason="stop_sequence"), observation("case", text="YES", reason="eos")]
    rows[0].pop("stop_reason")
    result = generation_diagnostics(rows)
    assert result["stop_reasons"] == {"eos": 1, "stop_sequence": 1, "length": 0, "unknown": 2}
    assert result["matching_answers"]["exact_match"] == {"observed_stop": 1, "length_limit": 0, "unknown": 2}
    assert result["matching_answers"]["normalized_exact_match"] == {
        "observed_stop": 2, "length_limit": 0, "unknown": 2}


def test_paired_termination_changes_survive_identical_returned_strings_and_reordering():
    before = [observation("cap", reason="eos"), observation("stop", reason="length"),
              observation("unknown", reason=None), observation("regress", reason="eos", score=-2.0)]
    after = [observation("cap", reason="length"), observation("stop", reason="stop_sequence"),
             observation("unknown", reason="length"), observation("regress", text="yes, because", reason="length", score=-1.0)]
    result = paired_generation_diagnostics(before, list(reversed(after)))
    assert result == paired_generation_diagnostics(list(reversed(before)), after)
    assert result["answer_pairs"] == 4
    assert result["observed_stop_to_length_limit"] == 2
    assert result["length_limit_to_observed_stop"] == 1
    assert result["unknown_stop_pairs"] == 1  # Unknown -> length is not a newly observed regression.
    assert result["changed_returned_strings"] == result["changed_normalized_strings"] == 1
    assert result["target_score_up_match_down"] == 1
    assert result["stop_reason_transitions"]["unknown"]["length"] == 1


def test_exact_whitespace_changes_are_separate_from_normalized_answer_changes():
    before, after = observation("whitespace", text=" yes\n"), observation("whitespace", text="YES")
    result = paired_generation_diagnostics([before], [after])
    assert result["changed_returned_strings"] == 1 and result["changed_normalized_strings"] == 0
    assert result["target_score_up_match_down"] == 0
    after.pop("completion")
    result = paired_generation_diagnostics([before], [after])
    assert result["changed_returned_strings"] == 0 and result["unknown_completion_pairs"] == 1


@pytest.mark.parametrize("mutation,match", [
    (lambda rows: rows.append(copy.deepcopy(rows[0])), "unique"),
    (lambda rows: rows[0].pop("id"), "explicit"),
    (lambda rows: rows[0].update(id="different"), "same paired"),
])
def test_pairing_never_silently_uses_row_positions(mutation, match):
    before = [observation("one")]
    after = copy.deepcopy(before)
    mutation(after)
    with pytest.raises(ValueError, match=match):
        paired_generation_diagnostics(before, after)


def test_suite_observation_counts_do_not_create_independent_cases_or_new_weighting():
    tasks = [{"id": name, "status": "completed", "comparison": {
        "baseline": {"examples": [observation("same-id", reason="eos")]},
        "current": {"examples": [observation("same-id", reason="length")]}}} for name in ("first", "second")]
    sampling = {"unit": "linked_case", "cases": [{"id": "one", "members": {"first": "same-id", "second": "same-id"}}]}
    result = _suite_generation_diagnostics(tasks, sampling=sampling)
    assert result["answer_pairs"] == 2 and result["case_count"] == 1 and result["task_count"] == 2
    assert result["observed_stop_to_length_limit"] == 2
    tasks[1]["status"] = "failed"
    with pytest.raises(ValueError, match="Every task"):
        _suite_generation_diagnostics(tasks, sampling=sampling)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    pytest.importorskip("torch")
    return create_demo(tmp_path_factory.mktemp("generation-diagnostics") / "model")


def test_real_comparison_exposes_length_regression_without_extra_inference_or_state_changes(model_dir, monkeypatch):
    with TensorWorkspace(model_dir) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        index = runtime._config["vocabulary"].index("b")
        workspace.edit("head.bias", [index], float(workspace.read_tensor("head.bias")[index]) + 100,
                       expected_revision=0)
        runtime._ensure_model()
        saved = {key: value.detach().clone() for key, value in runtime.model.state_dict().items()}
        history, patch, forwards = workspace.history(), workspace.patch(), []
        original_logits = runtime._logits
        def counted(ids):
            forwards.append(tuple(ids.shape))
            return original_logits(ids)
        monkeypatch.setattr(runtime, "_logits", counted)
        dataset = [{"id": "greeting", "prompt": "hello", "target": " world", "split": "holdout"}]
        report = compare_evaluation(runtime, dataset, max_new_tokens=12, bootstrap_samples=100)
        diagnostics = report["difference"]["generation_diagnostics"]
        assert report["baseline"]["examples"][0]["completion"] == " world"
        assert diagnostics["observed_stop_to_length_limit"] == 1
        assert diagnostics["current"]["length_limit_count"] == 1
        assert report["current"]["aggregate"]["normalized_exact_match"] == 0
        assert len(forwards) == sum(report[condition]["cost"]["model_forward_calls"] for condition in ("baseline", "current"))
        assert workspace.history() == history and workspace.patch()["edits"] == patch["edits"]
        assert all(value.equal(saved[key]) for key, value in runtime.model.state_dict().items())


def test_real_linked_suite_keeps_diagnostics_outside_unchanged_statistical_summary(model_dir):
    raw = {"schema": "nwl-evaluation-suite-v2", "name": "Terminations", "tasks": [],
           "sampling": {"unit": "linked_case", "cases": [{"id": "one", "members": {"first": "a", "second": "b"}}]}}
    for identity, example_id, prompt, target in (("first", "a", "hello", " world"), ("second", "b", "good", " morning")):
        raw["tasks"].append({"id": identity, "name": identity, "dataset": [
            {"id": example_id, "prompt": prompt, "target": target, "split": "holdout"}],
            "max_new_tokens": 12, "stop": ["\n"]})
    with TensorWorkspace(model_dir) as workspace:
        result = compare_suite(ResearchRuntime(workspace), raw, bootstrap_samples=100)
        assert result["generation_diagnostics"]["answer_pairs"] == 2
        assert result["generation_diagnostics"]["case_count"] == 1
        assert result["aggregate"]["primary_confidence_interval"]["status"] == "insufficient_cases"
        assert "generation_diagnostics" not in result["aggregate"]
        assert result["restoration"]["restored"] is True and not workspace.history()
