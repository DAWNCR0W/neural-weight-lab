"""Real sequential edits, one final audit, retention and exact restoration."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from neural_weight_lab.campaigns import run_campaign, validate_campaign
from neural_weight_lab.runtime import ResearchRuntime, _NonFiniteScoreError, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return create_demo(tmp_path_factory.mktemp("campaign-demo") / "model")


@pytest.fixture
def runtime(demo):
    with TensorWorkspace(demo) as workspace:
        yield ResearchRuntime(workspace)


def row(prompt, group="default"):
    return {"prompt": prompt, "target": " x", "group": group}


def plan():
    return {
        "name": "Known sequential score surface",
        "preserve_examples": [row("preserve")],
        "audit_examples": [row("audit one"), row("audit two")],
        "protect_previous_targets": False,
        "max_cumulative_preserve_drop": 1,
        "max_previous_target_drop": 1,
        "max_audit_drop": 1,
        "steps": [
            {"id": "first", "tensor": "head.bias", "target_examples": [row("target one")],
             "holdout_examples": [row("gate one")], "step_size": 0.1, "max_parameters": 2,
             "max_preserve_drop": 1, "max_holdout_drop": 1, "max_backtracks": 0},
            {"id": "second", "tensor": "head.bias", "target_examples": [row("target two")],
             "holdout_examples": [row("gate two")], "step_size": 0.1, "max_parameters": 2,
             "max_preserve_drop": 1, "max_holdout_drop": 1, "max_backtracks": 0},
        ],
    }


def controlled(runtime, monkeypatch, *, curvature=0, oppose_second=False, audit_slope=0):
    runtime._ensure_model()
    parameter = runtime.model.head.bias
    before = parameter.detach().clone()
    events = []
    optimize = runtime.optimize_guarded

    def score(prompt, _target):
        events.append(("score", prompt))
        x, y = parameter[0] - before[0], parameter[1] - before[1]
        if prompt == "target one":
            return -2 + x, 1
        if prompt == "target two":
            return -2 + (-x if oppose_second else x), 1
        if prompt == "preserve":
            return -2 + y - curvature * x.square(), 1
        if prompt.startswith("gate"):
            return -2 + y, 1
        if prompt.startswith("audit"):
            return -2 + audit_slope * x, 1
        raise AssertionError(prompt)

    def optimize_logged(*args, **kwargs):
        prompt = args[0][0]["prompt"]
        events.append(("optimize_start", prompt))
        result = optimize(*args, **kwargs)
        events.append(("optimize_end", prompt))
        return result

    monkeypatch.setattr(runtime, "_score", score)
    monkeypatch.setattr(runtime, "optimize_guarded", optimize_logged)
    return parameter, before, events


def snapshot(runtime):
    runtime._ensure_model()
    patch = runtime.workspace.patch()
    patch.pop("created_at")
    return {
        "parameters": {key: value.detach().clone() for key, value in runtime.model.state_dict().items()},
        "flags": [p.requires_grad for p in runtime.model.parameters()],
        "revision": runtime.revision,
        "patch": patch,
        "history": runtime.workspace.history(),
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in runtime.directory.glob("*.safetensors")},
    }


def assert_restored(runtime, before):
    after = snapshot(runtime)
    assert all(torch.equal(after["parameters"][key], value) for key, value in before["parameters"].items())
    for key in ("flags", "revision", "patch", "history", "files"):
        assert after[key] == before[key], key


def test_campaign_plan_is_canonical_and_derived_metadata_is_not_trusted():
    original = plan()
    checked = validate_campaign(original)
    assert validate_campaign(checked) == checked
    checked["plan_sha256"] = "forged"
    checked["counts"] = {"steps": -100}
    checked["leakage_checks"] = {"token_prompt_disjoint": True}
    rebuilt = validate_campaign(checked)
    assert rebuilt["plan_sha256"] != "forged"
    assert rebuilt["counts"]["steps"] == 2
    assert rebuilt["leakage_checks"]["token_prompt_disjoint"] is False
    original["steps"][0]["target_examples"][0]["prompt"] = "changed externally"
    assert rebuilt["steps"][0]["target_examples"][0]["prompt"] == "target one"


@pytest.mark.parametrize("change,match", [
    (lambda p: p.update(unknown=True), "Unknown campaign"),
    (lambda p: p.update(protect_previous_targets=1), "boolean"),
    (lambda p: p.update(max_audit_drop=float("nan")), "finite"),
    (lambda p: p.update(max_audit_drop=10**1000), "finite"),
    (lambda p: p["steps"][0].update(max_parameters=True), "integer"),
    (lambda p: p["steps"][1].update(id="first"), "unique"),
    (lambda p: p["audit_examples"][0].update(prompt="  TARGET   ONE "), "overlapping"),
    (lambda p: p.update(steps=p["steps"] * 5), "ordered steps"),
])
def test_invalid_or_leaking_campaigns_are_rejected(change, match):
    value = plan()
    change(value)
    with pytest.raises(ValueError, match=match):
        validate_campaign(value)


def test_duplicate_json_keys_and_total_coordinate_budget_are_rejected():
    with pytest.raises(ValueError, match="Duplicate campaign JSON key"):
        validate_campaign('{"name":"a","name":"b"}')
    value = plan()
    value["steps"] = []
    for index in range(5):
        step = copy.deepcopy(plan()["steps"][0])
        step.update(id=f"step-{index}", max_parameters=4096,
                    target_examples=[row(f"target {index}")], holdout_examples=[row(f"gate {index}")])
        value["steps"].append(step)
    with pytest.raises(ValueError, match="total coordinate budget"):
        validate_campaign(value)


def test_real_demo_campaign_applies_as_one_transaction_after_exact_restoration(runtime):
    value = json.loads((Path(__file__).parents[1] / "examples/edit-campaign-demo.json").read_text(encoding="utf-8"))
    # Proposals must refer to the initial current overlay, not the source-only model.
    current = float(runtime.workspace.read_tensor("head.weight")[0, 0])
    runtime.workspace.edit("head.weight", [0, 0], current + 0.01, expected_revision=0)
    before = snapshot(runtime)
    result = run_campaign(runtime, value)
    assert result["accepted"] and result["applied"] is False
    assert result["accepted_steps"] == 2
    assert result["audit_evaluated"] and result["audit_report"] is not None
    assert len(result["target_score_matrix"]["rows"]) == 3
    assert result["initial_active_edit_count"] == 1
    assert result["leakage_checks"]["token_prompt_disjoint"] is True
    assert result["leakage_checks"]["cross_run_audit_reuse_checked"] is False
    assert len(result["audit_prompt_token_sha256"]) == 2
    json.dumps(result, allow_nan=False)
    assert_restored(runtime, before)
    applied = runtime.workspace.apply_changes(result["changes"], result["revision"], label="Campaign proposal")
    assert applied["revision"] == before["revision"] + 1
    targets = [example for step in value["steps"] for example in step["target_examples"]]
    assert runtime.evaluate(targets)["mean_score"] == pytest.approx(result["target_report"]["after"], abs=1e-6)
    runtime.workspace.undo()
    assert runtime.workspace.patch()["edits"] == before["patch"]["edits"]


def test_token_identical_aliases_are_rejected_before_any_scoring(runtime, monkeypatch):
    value = plan()
    value["steps"][0]["target_examples"][0]["prompt"] = "☃"
    value["audit_examples"][0]["prompt"] = "☄"
    runtime._ensure_model()
    before = snapshot(runtime)

    def forbidden(*args, **kwargs):
        raise AssertionError("Scored an invalid split")

    monkeypatch.setattr(runtime, "evaluate", forbidden)
    with pytest.raises(ValueError, match="Token-identical campaign prompts"):
        run_campaign(runtime, value)
    assert_restored(runtime, before)


def test_final_audit_is_only_read_after_every_step_and_rejects_without_retry(runtime, monkeypatch):
    parameter, original, events = controlled(runtime, monkeypatch, audit_slope=-1)
    value = plan()
    value["max_audit_drop"] = 0.001
    before = snapshot(runtime)
    result = run_campaign(runtime, value)
    assert result["accepted_steps"] == 2
    assert result["accepted"] is False and result["changes"] == []
    assert "final untouched audit" in result["rejection_reason"]
    assert result["audit_report"]["worst_example_change"] == pytest.approx(-0.2, abs=2e-6)
    last_optimizer = max(index for index, event in enumerate(events) if event[0] == "optimize_end")
    audit_calls = [index for index, event in enumerate(events) if event[0] == "score" and event[1].startswith("audit")]
    assert len(audit_calls) == 4  # Two examples, final candidate and initial-current baseline.
    assert min(audit_calls) > last_optimizer
    assert sum(event[0] == "optimize_start" for event in events) == 2
    assert torch.equal(parameter, original)
    assert_restored(runtime, before)


def test_cumulative_gate_rejects_small_local_losses_that_add_up(runtime, monkeypatch):
    controlled(runtime, monkeypatch, curvature=1)
    value = plan()
    value["max_cumulative_preserve_drop"] = 0.003
    for step in value["steps"]:
        step.update(step_size=0.05, max_preserve_drop=0.01)
    before = snapshot(runtime)
    result = run_campaign(runtime, value)
    assert result["accepted_steps"] == 1
    second = result["steps"][1]
    assert second["local_proposal"]["accepted"] is True
    assert second["accepted"] is False and "Cumulative preservation" in second["reason"]
    assert second["cumulative_preserve_report"]["worst_example_change"] < -0.003
    assert result["cumulative_preserve_report"]["worst_example_change"] > -0.003
    assert result["target_report"]["change"] == pytest.approx(0.05, abs=2e-6)
    assert_restored(runtime, before)


def test_previous_target_gate_uses_acquisition_score_not_initial_score(runtime, monkeypatch):
    controlled(runtime, monkeypatch, oppose_second=True)
    value = plan()
    value["max_previous_target_drop"] = 0.01
    before = snapshot(runtime)
    result = run_campaign(runtime, value)
    second = result["steps"][1]
    assert second["local_proposal"]["accepted"] is True
    assert second["accepted"] is False and "acquisition-score" in second["reason"]
    retained = second["previous_target_retention"]["examples"][0]
    assert retained["score"] == pytest.approx(result["initial_targets"]["examples"][0]["score"], abs=2e-6)
    assert retained["change_since_acceptance"] == pytest.approx(-0.1, abs=2e-6)
    assert second["previous_target_retention"]["backward_transfer_mean"] == pytest.approx(-0.1, abs=2e-6)
    assert second["previous_target_retention"]["backward_transfer_step_count"] == 1
    assert result["accepted_steps"] == 1 and result["accepted"] is True
    assert_restored(runtime, before)


def test_repeated_coordinates_produce_net_old_values_from_initial_current_model(runtime, monkeypatch):
    parameter, original, _ = controlled(runtime, monkeypatch)
    before = snapshot(runtime)
    result = run_campaign(runtime, plan())
    assert result["accepted_steps"] == 2 and result["accepted"]
    assert len(result["changes"]) == 1
    change = result["changes"][0]
    assert change["old_value"] == float(original[0])
    assert change["new_value"] - change["old_value"] == pytest.approx(0.2, abs=2e-6)
    assert result["target_score_matrix"]["rows"][1]["scores"][0] < result["target_score_matrix"]["rows"][2]["scores"][0]
    assert result["retention_summary"]["backward_transfer_mean"] == pytest.approx(0.1, abs=2e-6)
    assert torch.equal(parameter, original)
    assert_restored(runtime, before)


def test_cancellation_during_later_step_unwinds_all_retained_edits(runtime, monkeypatch):
    parameter, original, events = controlled(runtime, monkeypatch)
    before = snapshot(runtime)

    def cancel():
        if sum(event[0] == "optimize_start" for event in events) == 2:
            assert float(parameter[0].detach()) > float(original[0])
            raise RuntimeError("Cancelled after the first accepted edit")

    with pytest.raises(RuntimeError, match="Cancelled after"):
        run_campaign(runtime, plan(), cancel_check=cancel)
    assert not any(event[1].startswith("audit") for event in events)
    assert_restored(runtime, before)


def test_nonfinite_final_audit_rejects_and_restores_without_nan_report(runtime, monkeypatch):
    parameter, original, events = controlled(runtime, monkeypatch)
    score = runtime._score

    def broken_audit(prompt, target):
        if prompt.startswith("audit") and float(parameter[0].detach()) > float(original[0]):
            raise _NonFiniteScoreError("Controlled invalid candidate audit")
        return score(prompt, target)

    monkeypatch.setattr(runtime, "_score", broken_audit)
    before = snapshot(runtime)
    result = run_campaign(runtime, plan())
    assert result["accepted"] is False and result["changes"] == []
    assert result["audit_error"] and result["audit_report"] is None
    assert sum(event[0] == "optimize_start" for event in events) == 2
    json.dumps(result, allow_nan=False)
    assert_restored(runtime, before)


def test_audit_is_not_spent_when_no_candidate_survives(runtime, monkeypatch):
    _, _, events = controlled(runtime, monkeypatch)
    value = plan()
    for step in value["steps"]:
        step["min_target_gain"] = 50
    result = run_campaign(runtime, value)
    assert result["accepted_steps"] == 0 and result["audit_evaluated"] is False
    assert result["audit_report"] is None and result["changes"] == []
    assert not any(event[1].startswith("audit") for event in events)


def test_plan_copy_is_frozen_before_callbacks_can_change_original(runtime, monkeypatch):
    controlled(runtime, monkeypatch)
    value = plan()
    expected = validate_campaign(value)

    def mutate_original():
        value["steps"][0]["target_examples"][0]["prompt"] = "audit one"

    result = run_campaign(runtime, value, cancel_check=mutate_original)
    assert result["plan_sha256"] == expected["plan_sha256"]
    assert result["plan"]["steps"][0]["target_examples"][0]["prompt"] == "target one"


def test_distinct_parameters_sharing_storage_are_rejected_before_intervention(runtime):
    runtime._ensure_model()
    parameter = runtime.model.head.bias
    runtime._params["ambiguous_alias"] = torch.nn.Parameter(parameter[:])
    before = snapshot(runtime)
    with pytest.raises(ValueError, match="shared storage between distinct"):
        run_campaign(runtime, plan())
    assert_restored(runtime, before)


def test_report_only_audit_is_explicit_and_still_records_real_regression(runtime, monkeypatch):
    controlled(runtime, monkeypatch, audit_slope=-1)
    value = plan()
    value["max_audit_drop"] = None
    result = run_campaign(runtime, value)
    assert result["audit_gate_enforced"] is False and result["audit_evaluated"] is True
    assert result["accepted"] is True
    assert result["audit_report"]["worst_example_change"] < -0.19


def test_multiple_tensor_campaign_restores_every_tensor_and_gradient_flag(runtime, monkeypatch):
    runtime._ensure_model()
    weight, bias = runtime.model.head.weight, runtime.model.head.bias
    initial_weight, initial_bias = weight.detach().clone(), bias.detach().clone()
    runtime.model.embed.weight.requires_grad_(False)

    def score(prompt, _target):
        if prompt == "target one":
            return -2 + weight[0, 0] - initial_weight[0, 0], 1
        if prompt == "target two":
            return -2 + bias[0] - initial_bias[0], 1
        return -2 + (bias[1] - initial_bias[1]), 1

    monkeypatch.setattr(runtime, "_score", score)
    value = plan()
    value["steps"][0]["tensor"] = "head.weight"
    value["protect_previous_targets"] = True
    before = snapshot(runtime)
    result = run_campaign(runtime, value)
    assert result["accepted_steps"] == 2
    assert {change["tensor"] for change in result["changes"]} == {"head.weight", "head.bias"}
    assert_restored(runtime, before)


def test_failure_in_later_optimizer_restores_accepted_changes_and_invalidates_cache(runtime, monkeypatch):
    controlled(runtime, monkeypatch)
    optimize = runtime.optimize_guarded

    def fail_second(*args, **kwargs):
        if args[0][0]["prompt"] == "target two":
            raise ValueError("Injected second optimizer failure")
        return optimize(*args, **kwargs)

    monkeypatch.setattr(runtime, "optimize_guarded", fail_second)
    before = snapshot(runtime)
    with pytest.raises(ValueError, match="second optimizer failure"):
        run_campaign(runtime, plan())
    assert runtime._loaded_revision is None
    assert_restored(runtime, before)
