"""Frozen conditions, independent restoration and honest shared-question units."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from neural_weight_lab import replication
from neural_weight_lab.campaigns import _token_checks
from neural_weight_lab.jobs import JobCancelled
from neural_weight_lab.multiple_choice import METRICS
from neural_weight_lab.replication import (
    ReplicationCancelled, ReplicationError, run_replication, summarize_replications, validate_replication,
)
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    directory = create_demo(tmp_path_factory.mktemp("replication-demo") / "model")
    yield directory
    torch.set_num_threads(previous)


@pytest.fixture
def runtime(demo):
    with TensorWorkspace(demo) as workspace:
        yield ResearchRuntime(workspace)


def plan():
    return json.loads((Path(__file__).parents[1] / "examples/replication-demo.json").read_text())


def snapshot(runtime):
    runtime._ensure_model()
    patch = runtime.workspace.patch()
    patch.pop("created_at")
    return {"weights": {name: value.detach().clone() for name, value in runtime.model.state_dict().items()},
            "flags": [parameter.requires_grad for parameter in runtime.model.parameters()],
            "gradients": [None if parameter.grad is None else parameter.grad.detach().clone()
                          for parameter in runtime.model.parameters()],
            "gradient_ids": [id(parameter.grad) for parameter in runtime.model.parameters()],
            "patch": patch, "history": runtime.workspace.history(), "revision": runtime.revision,
            "source": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in runtime.directory.glob("*.safetensors")}}


def assert_restored(runtime, before):
    after = snapshot(runtime)
    assert all(torch.equal(value, after["weights"][name]) for name, value in before["weights"].items())
    for old, new in zip(before["gradients"], after["gradients"]):
        assert new is None if old is None else torch.equal(old, new)
    for key in ("flags", "gradient_ids", "patch", "history", "revision", "source"):
        assert after[key] == before[key], key


def stub_campaign(runtime, value, *, accepted=True):
    """One finite sparse proposal, for execution-order/fault-injection tests."""
    name = value["steps"][0]["tensor"]
    parameter = runtime._executable_parameter(name)
    index = [0] * parameter.ndim
    old = float(parameter[tuple(index)].detach())
    fingerprints = _token_checks(runtime, value)
    return {"schema": "nwl-edit-campaign-report-v1", "plan": value, "plan_sha256": value["plan_sha256"],
            "accepted": accepted, "changes": [{"tensor": name, "indices": index,
                                                "old_value": old, "new_value": old + 0.25}] if accepted else [],
            "steps": [], "audit_evaluated": accepted,
            "audit_prompt_token_sha256": fingerprints["audit"],
            "leakage_checks": {"token_prompt_disjoint": True}, "runtime": runtime.provenance(),
            "accepted_steps": int(accepted), "rejected_steps": int(not accepted),
            "proposed_parameters": int(accepted)}


def test_plan_is_deeply_frozen_and_derived_metadata_is_rebuilt():
    original = plan()
    frozen = validate_replication(original)
    assert validate_replication(frozen) == frozen
    original["cells"][0]["campaign"]["steps"][0]["tensor"] = "changed"
    assert frozen["cells"][0]["campaign"]["steps"][0]["tensor"] == "head.weight"
    poisoned = {**frozen, "plan_sha256": "forged", "counts": {"cells": 1000}, "data_reuse": {"safe": True}}
    assert validate_replication(poisoned) == frozen
    assert frozen["data_reuse"]["normalized_text"]["pairs"][0]["shared_audit_prompts"] == 2


@pytest.mark.parametrize("change,match", [
    (lambda value: value.update(unknown=True), "unknown replication"),
    (lambda value: value.update(cells=[]), "1 to 12 cells"),
    (lambda value: value.update(cells=value["cells"] * 7), "1 to 12 cells"),
    (lambda value: value.update(normalization="best"), "sum, char or token"),
    (lambda value: value.update(bootstrap_samples=True), "integer"),
    (lambda value: value["cells"][0].update(selection_seed=-1), "integer"),
    (lambda value: value["cells"][0].update(selection_seed=True), "integer"),
    (lambda value: value["cells"][1].update(id="weight"), "unique"),
    (lambda value: value["evaluation_dataset"]["examples"][0].update(split="edit"), "holdout-only"),
    (lambda value: value["evaluation_dataset"]["examples"][0].update(prompt="  HELLO  "), "overlaps"),
    (lambda value: value["evaluation_dataset"]["examples"][0].update(prompt="welcome"), "overlaps"),
])
def test_invalid_or_leaking_plan_rejected(change, match):
    value = plan()
    change(value)
    with pytest.raises(ValueError, match=match):
        validate_replication(value)


def test_seed_labels_and_names_do_not_make_duplicate_campaigns_distinct():
    value = plan()
    value["cells"][1]["campaign"] = copy.deepcopy(value["cells"][0]["campaign"])
    value["cells"][1]["campaign"]["name"] = "A different label"
    value["cells"][1]["campaign"]["steps"][0]["id"] = "another-step-id"
    with pytest.raises(ValueError, match="Duplicate effective campaigns"):
        validate_replication(value)


def test_global_coordinate_byte_and_json_key_budgets(monkeypatch):
    with pytest.raises(ValueError, match="Duplicate"):
        validate_replication('{"name":"first","name":"second"}')
    value = plan()
    monkeypatch.setattr(replication, "MAX_REPLICATION_COORDINATES", 255)
    with pytest.raises(ValueError, match="coordinate budget"):
        validate_replication(value)
    monkeypatch.setattr(replication, "MAX_REPLICATION_COORDINATES", 32_768)
    monkeypatch.setattr(replication, "MAX_REPLICATION_PLAN_BYTES", 100)
    with pytest.raises(ValueError, match="budget"):
        validate_replication(value)
    with pytest.raises(ValueError, match="input budget"):
        validate_replication(json.dumps(value))


def test_real_campaigns_complete_before_test_scores_and_restore_existing_overlay(runtime, monkeypatch):
    original = float(runtime.workspace.read_tensor("head.bias")[0])
    runtime.workspace.edit("head.bias", [0], original + 0.01, expected_revision=0)
    runtime._ensure_model()
    runtime.model.head.bias.grad = torch.ones_like(runtime.model.head.bias)
    runtime.model.head.bias.requires_grad_(False)
    before = snapshot(runtime)
    events = []
    real_campaign, real_measure = replication.run_campaign, replication._measure

    def campaign(*args, **kwargs):
        assert_restored(runtime, before)
        result = real_campaign(*args, **kwargs)
        events.append("campaign")
        return result

    def measure(*args, **kwargs):
        events.append("test")
        return real_measure(*args, **kwargs)

    monkeypatch.setattr(replication, "run_campaign", campaign)
    monkeypatch.setattr(replication, "_measure", measure)
    result = run_replication(runtime, plan())
    assert result["status"] == "completed" and not result["applied"] and not result["winner_selected"]
    assert events == ["campaign", "campaign", "test", "test", "test"]
    assert result["initial_active_edit_count"] == 1 and result["revision"] == before["revision"]
    assert all(cell["campaign_result"]["accepted"] for cell in result["cells"])
    assert result["cells"][1]["audit_reuse_within_study"]["matches"][0]["cell_id"] == "weight"
    assert result["cells"][0]["audit_reuse_within_study"]["matches"] == []
    assert result["aggregate"]["unique_evaluation_examples"] == 2
    assert result["aggregate"]["cell_example_pairs"] == 4
    assert result["aggregate"]["primary_confidence_interval"]["example_count"] == 2
    assert result["restoration"]["gradient_buffers_restored"]
    assert_restored(runtime, before)
    json.dumps(result, allow_nan=False)


def test_every_cell_and_evaluation_starts_from_the_same_current_model(runtime, monkeypatch):
    before = snapshot(runtime)
    base_weight = runtime.model.head.weight.detach().clone()
    base_bias = runtime.model.head.bias.detach().clone()
    calls = []
    real_measure = replication._measure

    def campaign(runtime, value, cancel_check=None):
        assert torch.equal(runtime.model.head.weight, base_weight)
        assert torch.equal(runtime.model.head.bias, base_bias)
        calls.append("campaign")
        return stub_campaign(runtime, value)

    def measure(*args, **kwargs):
        index = sum(item.startswith("test") for item in calls)
        weight_changed = not torch.equal(runtime.model.head.weight, base_weight)
        bias_changed = not torch.equal(runtime.model.head.bias, base_bias)
        assert (weight_changed, bias_changed) == [(False, False), (True, False), (False, True)][index]
        calls.append(f"test-{index}")
        return real_measure(*args, **kwargs)

    monkeypatch.setattr(replication, "run_campaign", campaign)
    monkeypatch.setattr(replication, "_measure", measure)
    result = run_replication(runtime, plan())
    assert calls == ["campaign", "campaign", "test-0", "test-1", "test-2"]
    assert result["status"] == "completed"
    assert_restored(runtime, before)


def test_rejected_cell_keeps_baseline_and_is_not_dropped_from_aggregate(runtime, monkeypatch):
    before = snapshot(runtime)
    measure_calls = []
    real_measure = replication._measure

    def campaign(runtime, value, cancel_check=None):
        return stub_campaign(runtime, value, accepted=value["steps"][0]["tensor"] == "head.bias")

    def measure(*args, **kwargs):
        measure_calls.append(True)
        return real_measure(*args, **kwargs)

    monkeypatch.setattr(replication, "run_campaign", campaign)
    monkeypatch.setattr(replication, "_measure", measure)
    result = run_replication(runtime, plan())
    rejected, accepted = result["cells"]
    assert rejected["reused_baseline_measurement"] and rejected["additional_evaluation_forward_calls"] == 0
    assert rejected["evaluation"] == result["baseline"]
    assert all(value == 0 for value in rejected["difference"]["aggregate"]["metrics"].values())
    assert len(measure_calls) == 2
    assert accepted["audit_reuse_within_study"]["previous_evaluated_audit_cells"] == 0
    for metric in METRICS:
        assert result["aggregate"]["mean_deltas"][metric] == pytest.approx(accepted["difference"]["aggregate"]["metrics"][metric] / 2)
    assert_restored(runtime, before)


def test_token_alias_preflight_fails_before_campaign_or_evaluation(runtime, monkeypatch):
    value = plan()
    value["cells"][0]["campaign"]["steps"][0]["target_examples"][0]["prompt"] = "☃"
    value["evaluation_dataset"]["examples"][0]["prompt"] = "☄"
    before = snapshot(runtime)

    def forbidden(*args, **kwargs):
        raise AssertionError("A model score was requested before leakage preflight completed")

    monkeypatch.setattr(replication, "run_campaign", forbidden)
    monkeypatch.setattr(replication, "_measure", forbidden)
    with pytest.raises(ReplicationError, match="Token-identical evaluation") as caught:
        run_replication(runtime, value)
    assert caught.value.partial_result["phase"] == "preflight"
    assert caught.value.partial_result["aggregate"] is None
    assert_restored(runtime, before)


@pytest.mark.parametrize("error,expected,status", [
    (RuntimeError("Injected campaign failure"), ReplicationError, "failed"),
    (JobCancelled("Injected campaign cancellation"), ReplicationCancelled, "cancelled"),
])
def test_incomplete_campaign_has_no_test_scores_or_survivor_aggregate(runtime, monkeypatch, error, expected, status):
    before = snapshot(runtime)
    calls = []

    def campaign(runtime, value, cancel_check=None):
        calls.append(value["name"])
        if len(calls) == 2:
            raise error
        return stub_campaign(runtime, value)

    def forbidden(*args, **kwargs):
        raise AssertionError("Incomplete candidate generation must not read test outcomes")

    monkeypatch.setattr(replication, "run_campaign", campaign)
    monkeypatch.setattr(replication, "_measure", forbidden)
    with pytest.raises(expected) as caught:
        run_replication(runtime, plan())
    partial = caught.value.partial_result
    assert partial["status"] == status and partial["aggregate"] is None and partial["baseline"] is None
    assert [cell["status"] for cell in partial["cells"]] == ["candidate_ready", status]
    assert partial["cells"][0]["campaign_result"]["audit_evaluated"]
    assert "Unknown" in partial["cells"][1]["audit_observation_status"]
    assert_restored(runtime, before)


def test_cancellation_during_temporary_candidate_restores_values_and_gradients(runtime, monkeypatch):
    runtime._ensure_model()
    runtime.model.head.bias.grad = torch.arange(runtime.model.head.bias.numel(), dtype=runtime.model.head.bias.dtype)
    before = snapshot(runtime)
    calls = []
    real_measure = replication._measure

    def campaign(runtime, value, cancel_check=None):
        return stub_campaign(runtime, value)

    def measure(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3:
            assert not torch.equal(runtime.model.head.bias, before["weights"]["head.bias"])
            runtime.model.head.bias.grad.add_(1)
            runtime.model.head.weight.requires_grad_(False)
            raise JobCancelled("Cancelled inside the second temporary intervention")
        return real_measure(*args, **kwargs)

    monkeypatch.setattr(replication, "run_campaign", campaign)
    monkeypatch.setattr(replication, "_measure", measure)
    with pytest.raises(ReplicationCancelled) as caught:
        run_replication(runtime, plan())
    partial = caught.value.partial_result
    assert partial["phase"] == "candidate_evaluation" and partial["aggregate"] is None
    assert [cell["status"] for cell in partial["cells"]] == ["completed", "cancelled"]
    assert partial["restoration"]["gradient_buffers_restored"]
    assert_restored(runtime, before)


def test_unexpected_campaign_tensor_mutation_is_restored_and_not_silently_accepted(runtime, monkeypatch):
    before = snapshot(runtime)

    def campaign(runtime, value, cancel_check=None):
        result = stub_campaign(runtime, value)
        with torch.no_grad():
            runtime.model.head.weight[0, 0].add_(1)
        return result

    monkeypatch.setattr(replication, "run_campaign", campaign)
    with pytest.raises(ReplicationError, match="did not restore") as caught:
        run_replication(runtime, plan())
    assert caught.value.partial_result["aggregate"] is None
    assert caught.value.partial_result["cells"][0]["campaign_result"] is not None
    assert_restored(runtime, before)


def test_snapshot_budget_failure_is_preflight_and_preserves_state(runtime, monkeypatch):
    before = snapshot(runtime)
    monkeypatch.setattr(replication, "MAX_REPLICATION_SNAPSHOT_BYTES", 1)
    with pytest.raises(ReplicationError, match="snapshot") as caught:
        run_replication(runtime, plan())
    partial = caught.value.partial_result
    assert partial["phase"] == "preflight" and partial["aggregate"] is None
    assert partial["restoration"]["workspace_unchanged"]
    assert_restored(runtime, before)


def test_nonfinite_or_oversized_partial_evidence_is_never_published_as_complete(runtime, monkeypatch):
    before = snapshot(runtime)

    def campaign(runtime, value, cancel_check=None):
        result = stub_campaign(runtime, value)
        result["target_report"] = {"change": float("nan")}
        return result

    monkeypatch.setattr(replication, "run_campaign", campaign)
    with pytest.raises(ReplicationError) as caught:
        run_replication(runtime, plan())
    partial = caught.value.partial_result
    assert partial["partial_report_truncated"] and partial["aggregate"] is None
    json.dumps(partial, allow_nan=False)
    assert_restored(runtime, before)


def aggregate_cell(identity, values):
    return {"id": identity, "status": "completed", "difference": {"examples": [
        {"id": f"q-{index}", "group": "first" if index < 2 else "second",
         "metrics": {metric: float(value) for metric in METRICS}}
        for index, value in enumerate(values)]}}


def test_bootstrap_resamples_unique_questions_and_matches_independent_reference_calculation():
    cells = [aggregate_cell("a", [1, 0, -1, 0]), aggregate_cell("b", [0, 1, 0, 0])]
    result = summarize_replications(cells, bootstrap_samples=1000, bootstrap_seed=71)
    expected_deltas = np.array([0.5, 0.5, -0.5, 0.0])
    rng = np.random.Generator(np.random.PCG64(71))
    means = expected_deltas[rng.integers(0, 4, size=(1000, 4))].mean(axis=1)
    expected_interval = np.quantile(means, [0.025, 0.975])
    interval = result["primary_confidence_interval"]
    assert interval["example_count"] == 4 and result["cell_example_pairs"] == 8
    assert interval["interval"] == pytest.approx(expected_interval)
    assert interval["mean_delta"] == pytest.approx(0.125)
    assert not interval["cell_resampling"] and not result["winner_selected"]
    assert result["groups"]["first"]["mean_deltas"]["accuracy"] == 0.5


def test_repeating_identical_cell_does_not_artificially_narrow_question_interval():
    one = aggregate_cell("one", [1, -1, 0, 1, 0, -1, 1])
    single = summarize_replications([one])
    repeated = summarize_replications([one, copy.deepcopy(one), copy.deepcopy(one)])
    assert single["primary_confidence_interval"]["interval"] == repeated["primary_confidence_interval"]["interval"]
    assert single["primary_confidence_interval"]["example_count"] == repeated["primary_confidence_interval"]["example_count"] == 7
    assert repeated["cell_accuracy_delta_distribution"]["sample_standard_deviation"] == 0


def test_opposite_conditions_show_descriptive_variation_and_degenerate_mean_warning():
    result = summarize_replications([aggregate_cell("gain", [1, 1, 1]), aggregate_cell("loss", [-1, -1, -1])])
    assert result["mean_deltas"]["accuracy"] == 0
    assert result["cell_accuracy_delta_distribution"]["minimum"] == -1
    assert result["cell_accuracy_delta_distribution"]["maximum"] == 1
    assert result["cell_accuracy_delta_distribution"]["sample_standard_deviation"] > 0
    assert result["primary_confidence_interval"]["interval"] == [0, 0]
    assert any("degenerate" in warning for warning in result["primary_confidence_interval"]["warnings"])


def test_incomplete_mismatched_duplicate_nonfinite_or_empty_questions_cannot_be_aggregated():
    first, second = aggregate_cell("a", [1, 0]), aggregate_cell("b", [1, -1])
    second["status"] = "failed"
    with pytest.raises(ValueError, match="Every planned"):
        summarize_replications([first, second])
    second["status"] = "completed"
    second["difference"]["examples"].reverse()
    with pytest.raises(ValueError, match="same evaluation"):
        summarize_replications([first, second])
    first["difference"]["examples"][1]["id"] = "q-0"
    with pytest.raises(ValueError, match="unique evaluation"):
        summarize_replications([first])
    with pytest.raises(ValueError, match="unique evaluation"):
        summarize_replications([aggregate_cell("empty", [])])
    with pytest.raises(ValueError, match="finite"):
        summarize_replications([aggregate_cell("bad", [float("inf")])])
    assert summarize_replications([aggregate_cell("one", [1])])["primary_confidence_interval"]["interval"] is None


def reference_script(monkeypatch):
    directory = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("nwl_replication_reference_test", directory / "validate_replication_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reference_freeze_binds_code_inputs_and_dependencies_but_not_cache_origin(tmp_path, monkeypatch):
    script = reference_script(monkeypatch)
    value = validate_replication(plan())
    monkeypatch.setattr(script, "prepare_plan", lambda cache: (value, {"test": "fixed"}, {}))
    monkeypatch.setattr(script, "code_identity", lambda: {"replication.py": "a" * 64})
    monkeypatch.setattr(script, "package_versions", lambda: {"torch": "fixed"})
    args = SimpleNamespace(cache=tmp_path / "cache", output=tmp_path, execute_frozen=False)
    frozen, _ = script.freeze(args, [{"name": "asset", "sha256": "b" * 64, "origin": "downloaded_and_verified"}])
    args.execute_frozen = True
    same, _ = script.freeze(args, [{"name": "asset", "sha256": "b" * 64, "origin": "verified_cache"}])
    assert same == frozen
    monkeypatch.setattr(script, "code_identity", lambda: {"replication.py": "c" * 64})
    with pytest.raises(ValueError, match="Frozen inputs"):
        script.freeze(args, [{"name": "asset", "sha256": "b" * 64, "origin": "verified_cache"}])


def test_reference_refuses_reexecution_before_source_reads(tmp_path, monkeypatch, capsys):
    script = reference_script(monkeypatch)
    output = tmp_path / "attempted"
    output.mkdir()
    (output / "frozen-plan.json").write_text("{}")
    (output / "execution-started.json").write_text("{}")

    def forbidden(*args, **kwargs):
        raise AssertionError("A prior execution must be rejected before source reads or inference")

    monkeypatch.setattr(script, "run", forbidden)
    monkeypatch.setattr(sys, "argv", ["reference", "--cache", str(tmp_path / "cache"),
                                      "--output", str(output), "--execute-frozen"])
    with pytest.raises(SystemExit) as caught:
        script.main()
    assert caught.value.code == 2
    assert "prior attempts are never overwritten" in capsys.readouterr().err


def test_reference_selects_six_conditions_and_excludes_known_test_ids_before_ranking(tmp_path, monkeypatch):
    parquet = pytest.importorskip("pyarrow.parquet")
    script = reference_script(monkeypatch)
    old_ids = [f"old-{index}" for index in range(64)]
    prior = {"status": "completed", "model": {"revision": script.reference.MODEL_REVISION},
             "dataset": {"revision": script.reference.DATA_REVISION,
                         "selected_ids": {"test": old_ids, "final-audit": ["validation-0"]}},
             "experiment_sha256": "a" * 64}
    monkeypatch.setattr(script, "ROOT", tmp_path)
    prior_path = tmp_path / script.PRIOR_RECORD
    prior_path.parent.mkdir(parents=True)
    prior_path.write_text(json.dumps(prior))

    def raw(identity):
        return {"id": identity, "question": f"Question for {identity}",
                "choices": {"label": ["A", "B"], "text": ["first", "second"]}, "answerKey": "A"}

    populations = {"train": [raw(f"train-{i}") for i in range(80)],
                   "validation": [raw(f"validation-{i}") for i in range(40)],
                   "test": [raw(identity) for identity in old_ids] + [raw(f"fresh-{i}") for i in range(80)]}

    def read_table(path):
        split = path.name.split("-", 1)[0]
        return SimpleNamespace(to_pylist=lambda: populations[split])

    monkeypatch.setattr(parquet, "read_table", read_table)
    frozen, selection, _ = script.prepare_plan(tmp_path / "cache")
    assert len(frozen["cells"]) == 6
    assert {cell["selection_seed"] for cell in frozen["cells"]} == {1729, 2718, 3141}
    assert {step["tensor"] for cell in frozen["cells"] for step in cell["campaign"]["steps"]} == set(script.TENSORS)
    assert selection["test"]["eligible_examples"] == 80
    actual = selection["test"]["selected_ids"]
    expected = sorted([f"fresh-{i}" for i in range(80)],
                      key=lambda identity: (hashlib.sha256(f"8675309:{identity}".encode()).hexdigest(), identity))[:64]
    assert actual == expected and not set(actual).intersection(old_ids)
    assert selection["excluded_prior_test_ids_sha256"] == script.reference.json_digest(old_ids)
