"""Frozen task protocols, actual outputs, paired uncertainty, and restoration."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random
import shutil

import numpy as np
import pytest

from neural_weight_lab import evaluation_suites as suites
from neural_weight_lab.evaluation import METRICS
from neural_weight_lab.jobs import JobCancelled
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace


def suite():
    return json.loads((Path(__file__).parents[1] / "examples/evaluation-suite-demo.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def research_backend():
    torch = pytest.importorskip("torch")
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    yield torch
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory, research_backend):
    return create_demo(tmp_path_factory.mktemp("evaluation-suite") / "model")


@pytest.fixture
def runtime(model_dir, monkeypatch):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.delenv("NWL_MEMORY_BUDGET_MB", raising=False)
    with TensorWorkspace(model_dir) as workspace:
        yield ResearchRuntime(workspace)


def _patch(runtime):
    patch = runtime.workspace.patch()
    patch.pop("created_at", None)
    return patch


def _snapshot(runtime):
    runtime._ensure_model()
    # Full clones are appropriate only for this tiny test checkpoint. The
    # production suite instead snapshots edited coordinates and existing grads.
    return {
        "weights": {name: value.detach().clone() for name, value in runtime._checkpoint_state().items()},
        "flags": [parameter.requires_grad for parameter in runtime.model.parameters()],
        "gradients": [(parameter.grad, parameter.grad.clone() if parameter.grad is not None else None)
                      for parameter in runtime.model.parameters()],
        "training": [module.training for module in runtime.model.modules()],
        "patch": _patch(runtime), "revision": runtime.revision, "history": runtime.workspace.history(),
        "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in runtime.directory.iterdir() if path.is_file()},
    }


def _assert_restored(runtime, before):
    import torch
    assert runtime.revision == before["revision"]
    assert _patch(runtime) == before["patch"]
    assert runtime.workspace.history() == before["history"]
    assert [parameter.requires_grad for parameter in runtime.model.parameters()] == before["flags"]
    assert [module.training for module in runtime.model.modules()] == before["training"]
    for name, value in runtime._checkpoint_state().items():
        assert torch.equal(value, before["weights"][name]), name
    for parameter, (identity, saved) in zip(runtime.model.parameters(), before["gradients"]):
        assert parameter.grad is identity
        if saved is not None:
            assert torch.equal(parameter.grad, saved)
    assert {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in runtime.directory.iterdir() if path.is_file()} == before["files"]


def _bias_edit(runtime):
    runtime._ensure_model()
    index = runtime._config["vocabulary"].index("b")
    old = float(runtime.workspace.read_tensor("head.bias")[index])
    runtime.workspace.edit("head.bias", [index], old + 100, expected_revision=runtime.revision)
    runtime._ensure_model()


def _forbid_scoring(runtime, monkeypatch):
    calls = []

    def unexpected(*_args, **_kwargs):
        calls.append(True)
        raise AssertionError("Preflight reached a scientific model score")

    monkeypatch.setattr(runtime, "_score", unexpected)
    return calls


def test_suite_is_canonical_idempotent_and_independent_of_caller_mutation():
    raw = suite()
    first = suites.parse_suite(raw)
    assert suites.parse_suite(first) == first
    assert suites.parse_suite(json.dumps(raw)) == first
    assert first["counts"] == {"tasks": 2, "selected_examples": 4, "declared_examples": 4}
    forged = copy.deepcopy(first)
    forged.update(suite_sha256="forged", counts={}, leakage_checks={})
    assert suites.parse_suite(forged) == first
    raw["tasks"][0]["dataset"]["examples"][0]["target"] = " different"
    raw["tasks"][0]["stop"].append("!")
    assert first["tasks"][0]["dataset"]["examples"][0]["target"] == " world"
    assert first["tasks"][0]["stop"] == ["\n"]
    assert suites.parse_suite(raw)["suite_sha256"] != first["suite_sha256"]


@pytest.mark.parametrize("change,match", [
    (lambda value: value.update(schema="future"), "schema"),
    (lambda value: value.update(ignored=True), "fields"),
    (lambda value: value.update(tasks=[]), "tasks"),
    (lambda value: value["tasks"][1].update(id="greetings"), "IDs"),
    (lambda value: value["tasks"][1].update(id="task/ambiguous"), "IDs"),
    (lambda value: value["tasks"][1].update(max_new_tokens=True), "max_new_tokens"),
    (lambda value: value["tasks"][1].update(stop=None), "not null"),
    (lambda value: value["tasks"][1].update(stop=["!", "!"]), "unique"),
    (lambda value: value["tasks"][1].update(split="test"), "split"),
    (lambda value: value["tasks"][1].update(split="validation"), "selected split"),
    (lambda value: value["tasks"][1].update(prompt_format={"mode": "automatic"}), "mode"),
    (lambda value: value["tasks"][1].update(prompt_format={"mode": "raw", "system": "ignored"}), "Raw"),
])
def test_suite_rejects_ambiguous_protocol_before_execution(change, match):
    value = suite()
    change(value)
    with pytest.raises(ValueError, match=match):
        suites.parse_suite(value)


def test_suite_strict_json_and_total_resource_bounds(monkeypatch):
    with pytest.raises(ValueError, match="Duplicate JSON"):
        suites.parse_suite('{"tasks": [], "tasks": []}')
    with pytest.raises(ValueError, match="Non-finite"):
        suites.parse_suite('{"tasks": NaN}')
    with pytest.raises(ValueError, match="finite JSON"):
        suites.parse_suite({"tasks": [], "counts": float("inf")})
    with pytest.raises(ValueError, match="2 MiB"):
        suites.parse_suite(" " * (suites.MAX_SUITE_BYTES + 1))
    monkeypatch.setattr(suites, "MAX_SUITE_EXAMPLES", 3)
    with pytest.raises(ValueError, match="selected-example"):
        suites.parse_suite(suite())
    monkeypatch.setattr(suites, "MAX_SUITE_EXAMPLES", 256)
    monkeypatch.setattr(suites, "MAX_SUITE_DECLARED_EXAMPLES", 3)
    with pytest.raises(ValueError, match="declared-example"):
        suites.parse_suite(suite())
    monkeypatch.setattr(suites, "MAX_SUITE_DECLARED_EXAMPLES", 1024)
    monkeypatch.setattr(suites, "MAX_SUITE_BYTES", 100)
    with pytest.raises(ValueError, match="Canonical"):
        suites.parse_suite(suite())


def test_cross_task_overlap_checks_unselected_rows_without_loading(runtime, monkeypatch):
    value = suite()
    value["tasks"][1]["dataset"]["examples"].append(
        {"id": "reused", "prompt": "  HELLO ", "target": " another", "split": "edit"})

    def no_load(*_args, **_kwargs):
        raise AssertionError("Schema validation loaded a model")

    monkeypatch.setattr(runtime, "_ensure_model", no_load)
    with pytest.raises(ValueError, match="Cross-task normalized prompt overlap.*greetings/hello.*arithmetic/reused"):
        suites.compare_suite(runtime, value)
    assert runtime.model is None


@pytest.mark.parametrize("case", ["original_token_alias", "late_task_context_budget", "unselected_target_budget"])
def test_all_task_preflight_finishes_before_first_score(runtime, monkeypatch, case):
    value = suite()
    if case == "original_token_alias":
        value["tasks"][0]["dataset"]["examples"][0]["prompt"] = "@"
        value["tasks"][1]["dataset"]["examples"][0]["prompt"] = "$"
        runtime._ensure_model()
        assert runtime._encode("@") == runtime._encode("$")
        match = "original token.*overlap"
    elif case == "late_task_context_budget":
        value["tasks"][1]["dataset"]["examples"][0]["prompt"] = "z" * 510
        match = "token budget"
    else:
        value["tasks"][1]["dataset"]["examples"].append(
            {"id": "too-long", "prompt": "the sky is", "target": "z" * 600, "split": "edit"})
        match = "token budget"
    calls = _forbid_scoring(runtime, monkeypatch)
    with pytest.raises(suites.SuiteError, match=match) as failure:
        suites.compare_suite(runtime, value, bootstrap_samples=100)
    report = failure.value.partial_result
    assert calls == []
    assert report["phase"] == "preflight" and report["aggregate"] is None
    assert not report["protocol"]["all_tasks_prepared_before_scores"]
    assert report["restoration"]["restored"]
    assert runtime.revision == 0 and runtime.workspace.history() == []


def test_actual_unedited_suite_records_outputs_and_discloses_training_overlap(runtime):
    progress = []
    before = _snapshot(runtime)
    report = suites.compare_suite(runtime, suite(), bootstrap_samples=100, progress=progress.append)
    assert report["schema"] == suites.SUITE_REPORT_SCHEMA and report["status"] == "completed"
    assert report["protocol"]["all_tasks_prepared_before_scores"]
    assert report["aggregate"]["mean_delta"] == 0
    assert report["aggregate"]["primary_confidence_interval"]["interval"] == [0, 0]
    assert any("degenerate" in text for text in report["aggregate"]["primary_confidence_interval"]["warnings"])
    for task in report["tasks"]:
        comparison = task["comparison"]
        assert comparison["baseline"]["examples"] == comparison["current"]["examples"]
        assert comparison["known_demo_training_overlap"]
        assert task["prompt_manifest"]["rendered_prompts_frozen"]
        assert task["prompt_manifest"]["prompt_format"]["mode"] == "raw"
        assert comparison["protocol"]["stop"] == ["\n"]
    assert report["aggregate"]["baseline"] > 0
    assert report["restoration"]["restored"] and report["restoration"]["workspace_unchanged"]
    assert progress[-1] == {"phase": "completed", "task_id": None, "completed_tasks": 2, "total_tasks": 2}
    assert [event["phase"] for event in progress[:2]] == ["preflight", "preflight"]
    assert not report["applied"] and not report["winner_selected"]
    _assert_restored(runtime, before)
    json.dumps(report, allow_nan=False)


def test_actual_overlay_changes_answers_and_restores_source_bound_state(runtime, research_backend):
    torch = research_backend
    _bias_edit(runtime)
    parameters = list(runtime.model.parameters())
    parameters[0].requires_grad_(True)
    parameters[0].grad = torch.full_like(parameters[0], 0.125)
    parameters[-1].requires_grad_(False)
    before = _snapshot(runtime)
    report = suites.compare_suite(runtime, suite(), bootstrap_samples=100)
    aggregate = report["aggregate"]
    assert aggregate["baseline"] > 0 and aggregate["current"] == 0
    assert aggregate["mean_delta"] == -aggregate["baseline"]
    assert aggregate["worst_task_delta"] < 0 and aggregate["regressed_examples"] > 0
    assert aggregate["baseline"] == pytest.approx(sum(
        task["comparison"]["baseline"]["aggregate"]["normalized_exact_match"] for task in report["tasks"]) / 2)
    assert report["revision"] == 1 and report["initial_active_edit_count"] == 1
    for task in report["tasks"]:
        comparison = task["comparison"]
        assert comparison["active_patch_sha256"] == report["initial_patch_sha256"]
        assert comparison["base_fingerprint"] == report["base_fingerprint"]
        assert comparison["revision"] == report["revision"]
        assert comparison["difference"]["aggregate"]["mean_target_logprob"] < 0
    assert report["restoration"]["gradient_buffer_snapshots"] == 1
    assert report["restoration"]["edited_tensor_snapshots"] == 1
    _assert_restored(runtime, before)


def _measured_task(identity, baseline, current):
    def rows(values):
        return [{"id": f"row-{index}", "group": "fixed", "split": "holdout",
                 "metrics": {metric: value if metric != "mean_target_logprob" else -1.0 + value
                             for metric in METRICS}}
                for index, value in enumerate(values)]
    return {"id": identity, "name": identity, "status": "completed",
            "comparison": {"baseline": {"examples": rows(baseline)}, "current": {"examples": rows(current)}}}


def test_macro_task_weight_is_independent_of_example_count():
    tasks = [_measured_task("small", [0.0], [1.0]),
             _measured_task("large", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])]
    summary = suites.summarize_suite(tasks, bootstrap_samples=100)
    assert summary["mean_delta"] == 0.5
    assert [task["weight"] for task in summary["task_results"]] == [0.5, 0.5]
    assert summary["primary_confidence_interval"]["interval"] is None
    assert summary["primary_confidence_interval"]["status"] == "insufficient_examples"
    assert summary["primary_confidence_interval"]["task_resampling"] is False


def test_bootstrap_resamples_questions_within_each_fixed_task():
    tasks = [_measured_task("gain", [0.0, 0.0], [1.0, 1.0]),
             _measured_task("loss", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])]
    summary = suites.summarize_suite(tasks, bootstrap_samples=300, seed=7)
    assert summary["mean_delta"] == 0
    # Pooling examples or resampling task membership would produce a different
    # point estimate or a nondegenerate distribution for these observations.
    assert summary["primary_confidence_interval"]["interval"] == [0, 0]
    assert any("degenerate" in text for text in summary["primary_confidence_interval"]["warnings"])
    assert summary["worst_task_delta"] == -1 and summary["regressed_examples"] == 3
    assert summary == suites.summarize_suite(tasks, bootstrap_samples=300, seed=7)


def test_suite_bootstrap_nonconstant_changes_are_reproducible():
    tasks = [_measured_task("first", [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]),
             _measured_task("second", [0.0, 0.0], [0.0, 1.0])]
    summary = suites.summarize_suite(tasks, bootstrap_samples=500, seed=23)
    assert summary == suites.summarize_suite(tasks, bootstrap_samples=500, seed=23)
    low, high = summary["primary_confidence_interval"]["interval"]
    assert low < summary["mean_delta"] < high
    assert summary["mean_delta"] == pytest.approx((1 / 3 + 1 / 2) / 2)


@pytest.mark.parametrize("change,match", [
    (lambda task: task.update(status="failed"), "Every planned task"),
    (lambda task: task["comparison"]["current"]["examples"].pop(), "paired example"),
    (lambda task: task["comparison"]["current"]["examples"][0].update(id="changed"), "paired example"),
    (lambda task: task["comparison"]["current"]["examples"][0]["metrics"].update(mean_target_logprob=float("nan")), "finite"),
    (lambda task: task["comparison"]["current"]["examples"][0]["metrics"].update(normalized_exact_match=0.5), "binary"),
])
def test_aggregate_requires_complete_finite_paired_measurements(change, match):
    task = _measured_task("fixed", [0.0, 1.0], [1.0, 1.0])
    change(task)
    with pytest.raises(ValueError, match=match):
        suites.summarize_suite([task], bootstrap_samples=100)


@pytest.mark.parametrize("failed_run,second_baseline_retained", [(3, False), (4, True)])
def test_later_task_failure_keeps_completed_evidence_and_restores(runtime, monkeypatch, failed_run,
                                                               second_baseline_retained):
    _bias_edit(runtime)
    before = _snapshot(runtime)
    actual, calls = suites._run, 0

    def fail_later(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == failed_run:
            raise RuntimeError("injected later task failure")
        return actual(*args, **kwargs)

    monkeypatch.setattr(suites, "_run", fail_later)
    with pytest.raises(suites.SuiteError, match="later task failure") as failure:
        suites.compare_suite(runtime, suite(), bootstrap_samples=100)
    report = failure.value.partial_result
    assert report["status"] == "failed" and report["aggregate"] is None
    first, second = report["tasks"]
    assert first["status"] == "completed" and first["comparison"]["difference"]["examples"]
    assert second["status"] == "failed"
    assert ("baseline" in second["comparison"]) is second_baseline_retained
    assert "current" not in second["comparison"]
    assert report["restoration"]["restored"]
    _assert_restored(runtime, before)
    json.dumps(report, allow_nan=False)


def test_cancellation_keeps_previous_task_and_exact_state(runtime):
    _bias_edit(runtime)
    before, requested = _snapshot(runtime), False

    def progress(event):
        nonlocal requested
        if event["task_id"] == "arithmetic" and event["phase"] == "baseline":
            requested = True

    def cancel():
        if requested:
            raise JobCancelled("cancelled by test after one completed task")

    with pytest.raises(suites.SuiteCancelled, match="cancelled by test") as failure:
        suites.compare_suite(runtime, suite(), bootstrap_samples=100, check_cancel=cancel, progress=progress)
    report = failure.value.partial_result
    assert report["status"] == "cancelled" and report["aggregate"] is None
    assert [task["status"] for task in report["tasks"]] == ["completed", "cancelled"]
    assert report["tasks"][0]["comparison"]["current"]["examples"]
    assert report["restoration"]["restored"]
    _assert_restored(runtime, before)


@pytest.mark.parametrize("error_type,status", [(RuntimeError, "failed"), (KeyboardInterrupt, "cancelled")])
def test_suite_retains_completed_rows_inside_the_interrupted_condition(runtime, monkeypatch, error_type, status):
    _bias_edit(runtime)
    before = _snapshot(runtime)
    original, calls = runtime._score, 0
    error = error_type("interrupted current pass after one answer")
    definition = suite()
    first_count = sum(row["split"] == "holdout" for row in definition["tasks"][0]["dataset"]["examples"])
    assert first_count >= 2

    def fail_later(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == first_count + 2:
            raise error
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "_score", fail_later)
    expected_error = suites.SuiteCancelled if status == "cancelled" else suites.SuiteError
    with pytest.raises(expected_error) as caught:
        suites.compare_suite(runtime, definition, bootstrap_samples=100)
    partial = caught.value.partial_result
    assert partial["status"] == status and partial["aggregate"] is None
    task = partial["tasks"][0]
    assert task["status"] == status and task["phase"] == "current"
    assert len(task["comparison"]["baseline"]["examples"]) == first_count
    observed = task["comparison"]["current"]
    assert observed["completed_examples"] == len(observed["examples"]) == 1
    assert observed["aggregate"] is None and observed["incomplete_example"] is not None
    assert "difference" not in task["comparison"]
    assert partial["tasks"][1]["status"] == "pending"
    assert partial["restoration"]["restored"] is True
    _assert_restored(runtime, before)
    json.dumps(partial, allow_nan=False)


def test_late_cancellation_preserves_all_completed_observations(runtime, monkeypatch):
    actual, calls, requested = suites._run, 0, False

    def finish_then_cancel(*args, **kwargs):
        nonlocal calls, requested
        result = actual(*args, **kwargs)
        calls += 1
        if calls == 4:
            requested = True
        return result

    def cancel():
        if requested:
            raise JobCancelled("arrived after the last completed model run")

    monkeypatch.setattr(suites, "_run", finish_then_cancel)
    report = suites.compare_suite(runtime, suite(), bootstrap_samples=100, check_cancel=cancel)
    assert requested and report["status"] == "completed"
    assert report["aggregate"]["tasks"] == 2


@pytest.mark.parametrize("cancel_later", [False, True])
def test_rng_scopes_are_restored_on_success_and_cancellation(runtime, research_backend, cancel_later):
    torch = research_backend
    random.seed(203)
    np.random.seed(204)
    torch.manual_seed(205)
    python, numpy, cpu = random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone()
    requested = False

    def progress(event):
        nonlocal requested
        random.random()
        np.random.random()
        torch.rand(1)
        if event["phase"] == "current" and event["task_id"] == "arithmetic":
            requested = cancel_later

    def cancel():
        if requested:
            raise JobCancelled("test RNG restoration")

    if cancel_later:
        with pytest.raises(suites.SuiteCancelled) as failure:
            suites.compare_suite(runtime, suite(), bootstrap_samples=100, check_cancel=cancel, progress=progress)
        report = failure.value.partial_result
    else:
        report = suites.compare_suite(runtime, suite(), bootstrap_samples=100, check_cancel=cancel, progress=progress)
    assert random.getstate() == python
    assert all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), numpy))
    assert torch.equal(torch.random.get_rng_state(), cpu)
    assert all(report["restoration"]["rng"][key] for key in ("python", "numpy", "torch_cpu"))


@pytest.mark.parametrize("ineligible", ["hook", "training", "snapshot_budget"])
def test_ineligible_execution_state_rejected_without_changing_caller_state(runtime, monkeypatch,
                                                                         research_backend, ineligible):
    torch = research_backend
    runtime._ensure_model()
    handle = None
    if ineligible == "hook":
        handle = runtime.model.head.register_forward_hook(lambda _module, _args, output: output)
        match = "hook"
    elif ineligible == "training":
        runtime.model.head.train()
        match = "evaluation mode"
    else:
        first = next(runtime.model.parameters())
        first.grad = torch.ones_like(first)
        monkeypatch.setattr(suites, "MAX_SUITE_SNAPSHOT_BYTES", 1)
        match = "snapshot"
    before = _snapshot(runtime)
    calls = _forbid_scoring(runtime, monkeypatch)
    try:
        with pytest.raises(suites.SuiteError, match=match) as failure:
            suites.compare_suite(runtime, suite(), bootstrap_samples=100)
        assert calls == []
        assert failure.value.partial_result["restoration"]["restored"]
        assert runtime._loaded_revision == 0
        if handle is not None:
            assert handle.id in runtime.model.head._forward_hooks
        _assert_restored(runtime, before)
    finally:
        if handle is not None:
            handle.remove()


def test_changed_workspace_is_reported_without_undoing_external_edit(runtime):
    changed = False

    def progress(event):
        nonlocal changed
        if event["phase"] == "baseline" and event["task_id"] == "arithmetic":
            old = float(runtime.workspace.read_tensor("head.bias")[4])
            runtime.workspace.edit("head.bias", [4], old + 0.1, expected_revision=runtime.revision)
            changed = True

    with pytest.raises(suites.SuiteError, match="changed") as failure:
        suites.compare_suite(runtime, suite(), bootstrap_samples=100, progress=progress)
    report = failure.value.partial_result
    assert changed and runtime.revision == 1 and len(runtime.workspace.history()) == 1
    assert report["tasks"][0]["status"] == "completed" and report["aggregate"] is None
    assert not report["restoration"]["restored"] and not report["restoration"]["workspace_unchanged"]
    assert runtime._loaded_revision is None


def test_source_tamper_retains_partial_evidence_without_masking_failure(model_dir, tmp_path):
    copied = tmp_path / "isolated-source"
    shutil.copytree(model_dir, copied)
    config = copied / "nwl_model.json"
    with TensorWorkspace(copied) as workspace:
        runtime = ResearchRuntime(workspace)

        def progress(event):
            if event["phase"] == "baseline" and event["task_id"] == "arithmetic":
                config.write_text(config.read_text(encoding="utf-8") + "\n", encoding="utf-8")

        with pytest.raises(suites.SuiteError) as failure:
            suites.compare_suite(runtime, suite(), bootstrap_samples=100, progress=progress)
        report = failure.value.partial_result
        assert report["tasks"][0]["status"] == "completed" and report["aggregate"] is None
        assert not report["restoration"]["restored"]
        assert report["restoration"]["verification_error"]
        assert runtime._loaded_revision is None
        json.dumps(report, allow_nan=False)


def test_caller_protocol_changes_after_preflight_do_not_change_frozen_run(runtime):
    raw = suite()
    expected = suites.parse_suite(raw)["suite_sha256"]

    def progress(event):
        if event["phase"] == "baseline":
            raw["tasks"][1]["dataset"]["examples"][0]["target"] = " changed"
            raw["tasks"][1]["max_new_tokens"] = 1
            raw["tasks"][1]["stop"].clear()

    report = suites.compare_suite(runtime, raw, bootstrap_samples=100, progress=progress)
    assert report["suite_sha256"] == expected
    task = report["tasks"][1]
    assert task["comparison"]["protocol"]["max_new_tokens"] == 12
    assert task["comparison"]["protocol"]["stop"] == ["\n"]
    assert task["comparison"]["current"]["examples"][0]["target"] == " 2"


def test_oversized_partial_report_retains_completed_statistics(runtime, monkeypatch):
    actual, calls = suites._run, 0

    def trigger_limit_after_observations(*args, **kwargs):
        nonlocal calls
        result = actual(*args, **kwargs)
        calls += 1
        if calls == 2:
            monkeypatch.setattr(suites, "MAX_SUITE_REPORT_BYTES", 1)
        return result

    monkeypatch.setattr(suites, "_run", trigger_limit_after_observations)
    with pytest.raises(suites.SuiteError, match="evidence budget") as failure:
        suites.compare_suite(runtime, suite(), bootstrap_samples=100)
    report = failure.value.partial_result
    assert report["partial_report_truncated"] and report["aggregate"] is None
    assert report["tasks"][0]["status"] == "completed"
    assert report["tasks"][0]["comparison"]["difference"]["aggregate"]
    assert report["restoration"]["restored"]
    assert len(json.dumps(report, allow_nan=False).encode("utf-8")) < 64 * 1024


def test_known_report_overflow_rejected_before_any_score(runtime, monkeypatch):
    monkeypatch.setattr(suites, "MAX_SUITE_REPORT_BYTES", 1)
    calls = _forbid_scoring(runtime, monkeypatch)
    with pytest.raises(suites.SuiteError, match="evidence budget before scoring") as failure:
        suites.compare_suite(runtime, suite(), bootstrap_samples=100)
    report = failure.value.partial_result
    assert calls == [] and report["aggregate"] is None
    assert report["phase"] == "preflight" and report["partial_report_truncated"]
    assert all("baseline" not in task["comparison"] for task in report["tasks"])
    assert report["restoration"]["restored"]


def test_near_limit_partial_survives_job_serialization_and_persistence_annotations():
    from neural_weight_lab.jobs import partial_evidence

    # This is a serialization fixture, not manufactured scientific evidence.
    # Many scalar entries make default-separator whitespace exceed the remaining
    # envelope even while the compact, documented payload is within its limit.
    record = {"schema": suites.SUITE_REPORT_SCHEMA, "name": "Serialization fixture",
              "suite_sha256": "f" * 64, "aggregate": None, "tasks": [],
              "diagnostic": [0] * 100_000, "padding": ""}
    budget = suites.MAX_SUITE_REPORT_BYTES - suites.SUITE_REPORT_ANNOTATION_HEADROOM_BYTES
    record["padding"] = "x" * (budget - len(suites._canonical(record)) - 512)
    report = suites._partial(record, "failed", "preflight", ValueError("serialization fixture"))
    assert not report.get("partial_report_truncated", False)
    report.update(experiment_id="e" * 32, journal_status="unconfirmed", journal_error="j" * 32768)
    assert len(json.dumps(report, ensure_ascii=False).encode("utf-8")) > suites.MAX_SUITE_REPORT_BYTES
    retained = partial_evidence(suites.SuiteError("serialization fixture", report))
    assert retained is not None and retained["padding"] == report["padding"]
    assert retained["aggregate"] is None and retained["journal_status"] == "unconfirmed"


def _make_chat_model(path, template):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "hello": 3, "world": 4, "good": 5,
             "morning": 6, "A": 7, "B": 8, "|": 9, "user": 10, "assistant": 11, ":": 12}
    config = transformers.GPT2Config(vocab_size=len(vocab), n_embd=8, n_layer=1, n_head=2,
                                     n_positions=64, n_ctx=64, bos_token_id=1, eos_token_id=2,
                                     pad_token_id=0, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(701)
        transformers.GPT2LMHeadModel(config).eval().save_pretrained(path, safe_serialization=True)
    tokenizer = tokenizers.Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    native = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                                                  bos_token="[BOS]", eos_token="[EOS]", pad_token="[UNK]")
    native.chat_template = template
    native.save_pretrained(path)


def test_actual_native_chat_template_is_frozen_before_both_conditions(tmp_path, research_backend):
    path = tmp_path / "native-chat"
    _make_chat_model(path, "{{ 'user : ' + messages[-1]['content'] + ' assistant :' }}")
    value = {"tasks": [{"id": "chat", "prompt_format": {"mode": "chat"}, "max_new_tokens": 2,
                         "dataset": [{"prompt": "hello", "target": " world", "split": "holdout"},
                                     {"prompt": "good", "target": " morning", "split": "holdout"}]}]}
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        before = _snapshot(runtime)
        report = suites.compare_suite(runtime, value, bootstrap_samples=100)
        record = report["tasks"][0]
        manifest = record["prompt_manifest"]
        assert manifest["template_sha256"] and manifest["tokenization"]["native_tokenization_parity"]
        assert [row["rendered_prompt"] for row in manifest["examples"]] == [
            "user : hello assistant :", "user : good assistant :"]
        assert record["comparison"]["baseline"]["examples"] == record["comparison"]["current"]["examples"]
        assert record["comparison"]["current"]["examples"][0]["prompt"] == "user : hello assistant :"
        assert report["aggregate"]["mean_delta"] == 0
        _assert_restored(runtime, before)


def test_actual_chat_aliases_across_tasks_rejected_before_scoring(tmp_path, research_backend, monkeypatch):
    path = tmp_path / "aliasing-chat"
    _make_chat_model(path, "{{ messages[-1]['content'].split('|')[-1] }}")
    value = {"tasks": [{"id": label, "prompt_format": {"mode": "chat"}, "max_new_tokens": 2,
                         "dataset": [{"prompt": f"{label}|hello", "target": " world", "split": "holdout"}]}
                        for label in ("A", "B")]}
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        assert runtime._encode("A|hello") != runtime._encode("B|hello")
        calls = _forbid_scoring(runtime, monkeypatch)
        with pytest.raises(suites.SuiteError, match="rendered token.*overlap") as failure:
            suites.compare_suite(runtime, value, bootstrap_samples=100)
        report = failure.value.partial_result
        assert calls == [] and report["aggregate"] is None
        assert report["tasks"][0]["prompt_manifest"]["examples"][0]["rendered_prompt"] == "hello"
        assert report["restoration"]["restored"]


@pytest.mark.parametrize("change", ["eos", "tokenizer"])
def test_decoding_protocol_drift_fails_before_scoring(tmp_path, research_backend, monkeypatch, change):
    path = tmp_path / "protocol-drift"
    _make_chat_model(path, "{{ messages[-1]['content'] }}")
    value = {"tasks": [{"id": "fixed", "prompt_format": {"mode": "chat"}, "max_new_tokens": 2,
                         "dataset": [{"prompt": "hello", "target": " world", "split": "holdout"}]}]}
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        calls = _forbid_scoring(runtime, monkeypatch)

        def progress(event):
            if event["phase"] == "baseline":
                if change == "eos":
                    runtime.model.generation_config.eos_token_id = 4
                else:
                    runtime.tokenizer = copy.deepcopy(runtime.tokenizer)

        with pytest.raises(suites.SuiteError, match="changed during") as failure:
            suites.compare_suite(runtime, value, bootstrap_samples=100, progress=progress)
        report = failure.value.partial_result
        assert calls == [] and report["aggregate"] is None
        assert not report["restoration"]["restored"] and report["restoration"]["verification_error"]
        assert report["tasks"][0]["comparison"]["protocol"]["eos_token_ids"] == [2]
