"""Linked-case pairing, independent analytical expectations, and real restoration."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pytest

from neural_weight_lab import evaluation_suites as suites
from neural_weight_lab.evaluation import METRICS
from neural_weight_lab.jobs import JobCancelled
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace


def plan():
    return json.loads((Path(__file__).parents[1] / "examples/linked-evaluation-demo.json").read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def measured(identity, before, after):
    def rows(values):
        return [{"id": f"{identity}-{index}", "group": "fixed", "split": "holdout",
                 "completion": "correct" if value else "incorrect",
                 "metrics": {metric: float(value) if metric != "mean_target_logprob" else -1.0 + value
                             for metric in METRICS}} for index, value in enumerate(values)]
    return {"id": identity, "name": identity, "status": "completed",
            "comparison": {"baseline": {"examples": rows(before)}, "current": {"examples": rows(after)}}}


def linkage(identifiers, count):
    return {"unit": "linked_case", "cases": [
        {"id": f"case-{index:03d}", "members": {identity: f"{identity}-{index}" for identity in identifiers}}
        for index in range(count)]}


def test_v1_fingerprints_and_statistical_payload_remain_byte_identical():
    raw = json.loads((Path(__file__).parents[1] / "examples/evaluation-suite-demo.json").read_text())
    parsed = suites.parse_suite(raw)
    # Captured from the unmodified v0.6 engine before the linked-case branch.
    assert parsed["suite_sha256"] == "88f7a4a029d2ede48cb254645f888ab902ec4d84ad6c8350be145831d9e49d3e"
    assert digest(parsed) == "a3dc8936a0192d749f8d37f55b72512ecb48311ba778efd22dd273e5e6461756"
    result = suites.summarize_suite([measured("first", [0., 1., 0.], [1., 0., 1.]),
                                     measured("second", [0., 0.], [0., 1.])], bootstrap_samples=500, seed=23)
    assert digest(result) == "bc9f90023021e41e930f30e85611764c3cbad375dbe47c7488941f1b07035b43"
    assert "case_count" not in result and "sampling_sha256" not in parsed


def test_linked_plan_is_canonical_idempotent_and_binds_case_assignments():
    raw = plan()
    frozen = suites.parse_suite(raw)
    assert suites.parse_suite(frozen) == suites.parse_suite(json.dumps(raw)) == frozen
    assert frozen["counts"] == {"tasks": 2, "selected_examples": 4, "declared_examples": 4, "linked_cases": 2}
    assert frozen["sampling_sha256"] == digest(frozen["sampling"])
    forged = copy.deepcopy(frozen)
    forged.update(sampling_sha256="forged", suite_sha256="forged", counts={}, leakage_checks={})
    assert suites.parse_suite(forged) == frozen
    raw["sampling"]["cases"][0]["members"]["wording"] = "wording-two"
    raw["sampling"]["cases"][1]["members"]["wording"] = "wording-one"
    changed = suites.parse_suite(raw)
    assert changed["sampling_sha256"] != frozen["sampling_sha256"]
    assert changed["suite_sha256"] != frozen["suite_sha256"]
    assert frozen["sampling"]["cases"][0]["members"]["wording"] == "wording-one"


def test_task_row_and_case_order_do_not_change_linked_plan_identity():
    raw = plan()
    expected = suites.parse_suite(raw)
    raw["tasks"].reverse()
    for task in raw["tasks"]:
        task["dataset"]["examples"].reverse()
    raw["sampling"]["cases"].reverse()
    for case in raw["sampling"]["cases"]:
        case["members"] = dict(reversed(list(case["members"].items())))
    assert suites.parse_suite(raw) == expected


@pytest.mark.parametrize("representation", ["object", "array", "json-object", "json-array", "jsonl", "single", "json-single"])
@pytest.mark.parametrize("authored", [False, True])
def test_linked_selected_ids_must_be_authored_in_every_dataset_representation(representation, authored):
    raw = plan()
    if representation in ("single", "json-single"):
        raw["sampling"]["cases"].pop()
        for task in raw["tasks"]:
            task["dataset"]["examples"].pop()
    dataset = raw["tasks"][0]["dataset"]
    if not authored:
        dataset["examples"][0].pop("id")
        # Without the new guard this explicit-looking reference would bind to
        # a default ID assigned from the original row position.
        raw["sampling"]["cases"][0]["members"]["equation"] = "example-0001"
    if representation in ("array", "json-array"):
        dataset = dataset["examples"]
    elif representation in ("single", "json-single"):
        dataset = dataset["examples"][0]
    if representation.startswith("json-"):
        dataset = json.dumps(dataset)
    elif representation == "jsonl":
        dataset = "\n\n".join(json.dumps(row) for row in dataset["examples"])
    raw["tasks"][0]["dataset"] = dataset
    if authored:
        frozen = suites.parse_suite(raw)
        assert suites.parse_suite(frozen) == frozen
        assert frozen["sampling"]["cases"][0]["members"]["equation"] == "equation-one"
    else:
        class UntouchedRuntime:
            def __getattr__(self, name):
                raise AssertionError(f"Implicit selected-row ID reached runtime: {name}")

        with pytest.raises(ValueError, match="explicit example IDs"):
            suites.compare_suite(UntouchedRuntime(), raw, bootstrap_samples=100)


def test_unselected_row_defaults_do_not_become_linked_members():
    raw = plan()
    raw["tasks"][0]["dataset"]["examples"].append(
        {"prompt": "unselected demonstration", "target": "answer", "split": "edit"})
    frozen = suites.parse_suite(raw)
    assert frozen["counts"]["linked_cases"] == 2 and frozen["counts"]["declared_examples"] == 5
    raw["sampling"]["cases"][0]["members"]["equation"] = "example-0003"
    with pytest.raises(ValueError, match="unselected or missing"):
        suites.parse_suite(raw)


@pytest.mark.parametrize("mutation,match", [
    (lambda p: p.update(schema=suites.SUITE_SCHEMA), "fields"),
    (lambda p: p.pop("sampling"), "sampling"),
    (lambda p: p["sampling"].update(unit="example"), "linked_case"),
    (lambda p: p["sampling"].update(cases=[]), "1 to 256"),
    (lambda p: p["sampling"].update(cases={}), "1 to 256"),
    (lambda p: p["sampling"].update(unknown=True), "fields"),
    (lambda p: p["sampling"]["cases"][0].update(group="inferred"), "fields"),
    (lambda p: p["sampling"]["cases"][0].update(id="bad/case"), "Case IDs"),
    (lambda p: p["sampling"]["cases"][0].update(id="x" * 65), "Case IDs"),
    (lambda p: p["sampling"]["cases"][1].update(id="case-one"), "Case IDs"),
    (lambda p: p["sampling"]["cases"][0]["members"].pop("wording"), "every suite task"),
    (lambda p: p["sampling"]["cases"][0]["members"].update(extra="unknown"), "every suite task"),
    (lambda p: p["sampling"]["cases"][0]["members"].update(wording="missing"), "unselected or missing"),
    (lambda p: p["sampling"]["cases"][0]["members"].update(wording="equation-one"), "unselected or missing"),
    (lambda p: p["sampling"]["cases"][0]["members"].update(wording=[]), "unselected or missing"),
    (lambda p: p["sampling"]["cases"][1]["members"].update(wording="wording-one"), "more than one"),
    (lambda p: p["sampling"]["cases"].pop(), "every selected example"),
    (lambda p: p["tasks"][1]["dataset"]["examples"][0].update(split="validation"), "unselected or missing"),
])
def test_invalid_linkage_fails_before_any_runtime_access(mutation, match):
    raw = plan()
    mutation(raw)

    class UntouchedRuntime:
        def __getattr__(self, name):
            raise AssertionError(f"Invalid case design reached runtime: {name}")

    with pytest.raises(ValueError, match=match):
        suites.compare_suite(UntouchedRuntime(), raw, bootstrap_samples=100)


def test_linked_case_labels_do_not_disable_existing_overlap_or_resource_checks(monkeypatch):
    raw = plan()
    raw["tasks"][1]["dataset"]["examples"][0]["prompt"] = raw["tasks"][0]["dataset"]["examples"][0]["prompt"]
    with pytest.raises(ValueError, match="Cross-task normalized prompt overlap"):
        suites.parse_suite(raw)
    raw = plan()
    monkeypatch.setattr(suites, "MAX_SUITE_EXAMPLES", 3)
    with pytest.raises(ValueError, match="selected-example"):
        suites.parse_suite(raw)
    monkeypatch.setattr(suites, "MAX_SUITE_EXAMPLES", 256)
    monkeypatch.setattr(suites, "MAX_SUITE_DECLARED_EXAMPLES", 3)
    with pytest.raises(ValueError, match="declared-example"):
        suites.parse_suite(raw)


def test_correlated_additional_task_does_not_narrow_the_case_interval():
    before, after = [1., 0., 1., 0., 0., 1., 0., 1.], [0., 1., 0., 1., 0., 1., 0., 1.]
    single = suites.summarize_suite([measured("first", before, after)], sampling=linkage(["first"], 8),
                                    bootstrap_samples=1000, seed=11)
    doubled = suites.summarize_suite([measured("first", before, after), measured("second", before, after)],
                                     sampling=linkage(["first", "second"], 8), bootstrap_samples=1000, seed=11)
    assert single["case_count"] == doubled["case_count"] == 8
    assert (single["answer_observations"], doubled["answer_observations"]) == (8, 16)
    assert single["mean_delta"] == doubled["mean_delta"]
    assert single["primary_confidence_interval"]["interval"] == doubled["primary_confidence_interval"]["interval"]
    assert single["primary_confidence_interval"]["interval"][0] < single["primary_confidence_interval"]["interval"][1]


def test_opposite_changes_cancel_within_each_case_for_every_resample():
    before, after = [1., 0., 1., 0.], [0., 1., 0., 1.]
    result = suites.summarize_suite([measured("a", before, after), measured("b", after, before)],
                                    sampling=linkage(["a", "b"], 4), bootstrap_samples=500, seed=31)
    assert result["mean_delta"] == 0
    assert result["primary_confidence_interval"]["interval"] == [0, 0]
    assert [case["mean_delta"] for case in result["case_results"]] == [0, 0, 0, 0]
    assert result["case_outcomes"]["cases_with_any_regression"] == 4
    assert result["case_outcomes"]["cases_with_any_improvement"] == 4
    assert any("degenerate" in warning for warning in result["primary_confidence_interval"]["warnings"])


def test_linked_summary_pairs_by_ids_and_is_order_invariant():
    tasks = [measured("a", [1., 0., 1.], [0., 1., 1.]), measured("b", [1., 1., 0.], [1., 0., 1.])]
    sampling = linkage(["a", "b"], 3)
    expected = suites.summarize_suite(tasks, sampling=sampling, bootstrap_samples=500, seed=19)
    tasks.reverse()
    for task in tasks:
        task["comparison"]["baseline"]["examples"].reverse()
        rows = task["comparison"]["current"]["examples"]
        rows[:] = rows[1:] + rows[:1]
    sampling["cases"].reverse()
    assert suites.summarize_suite(tasks, sampling=sampling, bootstrap_samples=500, seed=19) == expected


def test_balanced_point_estimate_and_worst_case_have_independent_expectations():
    result = suites.summarize_suite([measured("a", [1., 1., 0.], [0., 1., 1.]),
                                     measured("b", [1., 0., 0.], [1., 1., 0.])],
                                    sampling=linkage(["a", "b"], 3), bootstrap_samples=100)
    assert result["baseline"] == 0.5 and result["current"] == pytest.approx(2 / 3)
    assert result["mean_delta"] == pytest.approx(1 / 6)
    assert [case["mean_delta"] for case in result["case_results"]] == [-0.5, 0.5, 0.5]
    assert result["worst_case_delta"] == -0.5
    assert result["regressed_examples"] == 1 and result["improved_examples"] == 2
    assert result["primary_confidence_interval"]["joint_case_resampling"] is True
    assert result["primary_confidence_interval"]["task_resampling"] is False
    assert not result["applied"] and not result["winner_selected"]


def test_one_case_has_no_interval_even_when_it_contains_several_answers():
    result = suites.summarize_suite([measured("a", [1.], [0.]), measured("b", [0.], [1.])],
                                    sampling=linkage(["a", "b"], 1), bootstrap_samples=100)
    interval = result["primary_confidence_interval"]
    assert result["case_count"] == 1 and result["answer_observations"] == 2
    assert interval["status"] == "insufficient_cases" and interval["interval"] is None
    assert any("one linked case" in warning for warning in interval["warnings"])


def test_correctness_consistency_includes_wrong_answers_and_is_not_semantic_scoring():
    tasks = [measured("a", [0., 1., 1.], [0., 1., 0.]), measured("b", [0., 1., 0.], [0., 1., 1.])]
    tasks[0]["comparison"]["baseline"]["examples"][0]["completion"] = "\uff2e\uff2f"
    tasks[0]["comparison"]["current"]["examples"][0]["completion"] = " no  "
    tasks[1]["comparison"]["baseline"]["examples"][0]["completion"] = "no"
    tasks[1]["comparison"]["current"]["examples"][0]["completion"] = "no,"
    result = suites.summarize_suite(tasks, sampling=linkage(["a", "b"], 3), bootstrap_samples=100)
    wrong, correct, mixed = result["case_results"]
    assert wrong["baseline_correctness_consistent"] and wrong["current_correctness_consistent"]
    assert not wrong["baseline_all_correct"] and not wrong["current_all_correct"]
    assert correct["baseline_all_correct"] and correct["current_all_correct"]
    assert not mixed["baseline_correctness_consistent"] and not mixed["current_correctness_consistent"]
    assert wrong["normalized_completion_changes"] == 1
    assert result["case_outcomes"] == {
        "baseline_all_correct_cases": 1, "current_all_correct_cases": 1,
        "baseline_any_incorrect_cases": 2, "current_any_incorrect_cases": 2,
        "baseline_correctness_consistent_cases": 2, "current_correctness_consistent_cases": 2,
        "cases_with_any_regression": 1, "cases_with_any_improvement": 1,
        "cases_with_normalized_completion_changes": 2, "normalized_completion_changes": 3,
    }


@pytest.mark.parametrize("mutation,match", [
    (lambda tasks: tasks.pop(), "every suite task"),
    (lambda tasks: tasks[0].update(status="failed"), "Every planned task"),
    (lambda tasks: tasks[0]["comparison"]["current"]["examples"].pop(), "paired example"),
    (lambda tasks: tasks[0]["comparison"]["current"]["examples"][0].update(group="changed"), "paired example"),
    (lambda tasks: tasks[0]["comparison"]["current"]["examples"][0].pop("completion"), "complete answer"),
    (lambda tasks: tasks[0]["comparison"]["current"]["examples"][0]["metrics"].update(normalized_exact_match=0.5), "binary"),
])
def test_linked_summary_rejects_incomplete_or_misbound_observations(mutation, match):
    tasks = [measured("a", [0., 1.], [1., 1.]), measured("b", [1., 1.], [0., 1.])]
    mutation(tasks)
    with pytest.raises(ValueError, match=match):
        suites.summarize_suite(tasks, sampling=linkage(["a", "b"], 2), bootstrap_samples=100)


@pytest.mark.parametrize("value", [True, False, -1, 2, 0.5, float("nan"), float("inf")])
def test_linked_correctness_outcomes_require_finite_binary_numeric_measurements(value):
    task = measured("a", [0., 1.], [1., 1.])
    task["comparison"]["current"]["examples"][0]["metrics"][suites.PRIMARY_METRIC] = value
    with pytest.raises(ValueError, match="finite|binary"):
        suites.summarize_suite([task], sampling=linkage(["a"], 2), bootstrap_samples=100)


@pytest.fixture(scope="module")
def linked_model(tmp_path_factory):
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield create_demo(tmp_path_factory.mktemp("linked-suite") / "model")
    torch.set_num_threads(previous)


@pytest.fixture
def edited_runtime(linked_model, monkeypatch):
    import torch
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.delenv("NWL_MEMORY_BUDGET_MB", raising=False)
    with TensorWorkspace(linked_model) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        index = runtime._config["vocabulary"].index("b")
        workspace.edit("head.bias", [index], float(workspace.read_tensor("head.bias")[index]) + 100)
        runtime._ensure_model()
        parameter = next(runtime.model.parameters())
        parameter.requires_grad_(True)
        parameter.grad = torch.ones_like(parameter)
        yield runtime


def snapshot(runtime):
    patch = runtime.workspace.patch()
    patch.pop("created_at", None)
    return {"weights": {name: value.clone() for name, value in runtime._checkpoint_state().items()},
            "gradients": [(parameter.grad, parameter.grad.clone() if parameter.grad is not None else None)
                          for parameter in runtime.model.parameters()],
            "flags": [parameter.requires_grad for parameter in runtime.model.parameters()],
            "patch": patch, "history": runtime.workspace.history(), "revision": runtime.revision,
            "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in runtime.directory.iterdir() if path.is_file()}}


def assert_restored(runtime, before):
    import torch
    after = snapshot(runtime)
    for name in ("patch", "history", "revision", "flags", "files"):
        assert after[name] == before[name]
    for name, tensor in after["weights"].items():
        assert torch.equal(tensor, before["weights"][name])
    for (identity, value), (old_identity, old_value) in zip(after["gradients"], before["gradients"]):
        assert identity is old_identity
        if value is not None:
            assert torch.equal(value, old_value)


def test_actual_linked_comparison_retains_binding_and_restores_weights_gradients_and_rng(edited_runtime):
    import torch
    runtime = edited_runtime
    before = snapshot(runtime)
    python_before, numpy_before, torch_before = random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone()

    def progress(_event):
        random.random()
        np.random.rand()
        torch.rand(1)

    result = suites.compare_suite(runtime, plan(), bootstrap_samples=100, progress=progress)
    frozen = suites.parse_suite(plan())
    assert result["schema"] == suites.LINKED_SUITE_REPORT_SCHEMA and result["status"] == "completed"
    assert result["sampling"] == frozen["sampling"] and result["sampling_sha256"] == frozen["sampling_sha256"]
    assert result["aggregate"]["sampling_sha256"] == result["sampling_sha256"]
    assert result["protocol"]["case_count"] == 2 and result["protocol"]["answer_observations"] == 4
    assert result["aggregate"]["case_count"] == 2 and len(result["aggregate"]["case_results"]) == 2
    assert result["aggregate"]["regressed_examples"] > 0
    assert result["restoration"]["restored"] and result["restoration"]["gradient_buffer_snapshots"] == 1
    assert_restored(runtime, before)
    assert random.getstate() == python_before
    assert all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), numpy_before))
    assert torch.equal(torch.random.get_rng_state(), torch_before)
    assert all(result["restoration"]["rng"][name] for name in ("python", "numpy", "torch_cpu"))


@pytest.mark.parametrize("cancelled", [False, True])
def test_late_failure_keeps_linkage_completed_evidence_and_restoration(edited_runtime, monkeypatch, cancelled):
    runtime, calls = edited_runtime, 0
    before, actual = snapshot(runtime), suites._run

    def fail_later(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            error = JobCancelled if cancelled else RuntimeError
            raise error("linked comparison interrupted after a completed task")
        return actual(*args, **kwargs)

    monkeypatch.setattr(suites, "_run", fail_later)
    with pytest.raises(suites.SuiteCancelled if cancelled else suites.SuiteError) as caught:
        suites.compare_suite(runtime, plan(), bootstrap_samples=100)
    result = caught.value.partial_result
    assert result["status"] == ("cancelled" if cancelled else "failed")
    assert result["aggregate"] is None
    assert result["schema"] == suites.LINKED_SUITE_REPORT_SCHEMA
    assert result["sampling"] == suites.parse_suite(plan())["sampling"]
    assert result["sampling_sha256"] == digest(result["sampling"])
    assert result["tasks"][0]["status"] == "completed"
    assert result["tasks"][0]["comparison"]["difference"]["examples"]
    assert result["tasks"][1]["comparison"]["baseline"]["examples"]
    assert "current" not in result["tasks"][1]["comparison"]
    assert result["restoration"]["restored"]
    assert_restored(runtime, before)
    result["oversized"] = "x" * suites.MAX_SUITE_REPORT_BYTES
    truncated = suites._partial(result, result["status"], result["phase"], RuntimeError("oversized retained evidence"))
    assert truncated["partial_report_truncated"] and suites._report_fits(truncated)
    assert truncated["sampling"] == result["sampling"]
    assert truncated["sampling_sha256"] == result["sampling_sha256"]
    assert truncated["protocol"]["case_count"] == 2 and truncated["aggregate"] is None
