"""Measured directional edits, explicit empirical gates, and resource preflight."""
import json
import shutil

import numpy as np
import pytest

import neural_weight_lab.runtime as runtime_module
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return create_demo(tmp_path_factory.mktemp("guarded-demo") / "model")


@pytest.fixture
def runtime(demo):
    workspace = TensorWorkspace(demo)
    try:
        yield ResearchRuntime(workspace)
    finally:
        workspace.close()


def row(prompt, group="default"):
    return {"prompt": prompt, "target": " x", "group": group}


def controlled_scores(runtime, monkeypatch, *, preserve_curvature=0.0, holdout_slope=0.0):
    """Known nonlinear score surface: an average can hide a large regression."""
    runtime._ensure_model()
    parameter = runtime.model.head.bias
    original = parameter.detach().clone()
    calls = []

    def score(prompt, target):
        calls.append(prompt)
        x, y = parameter[0] - original[0], parameter[1] - original[1]
        if prompt == "target":
            return -2 + x, 1
        if prompt == "preserve bad":
            return -2 + y - preserve_curvature * x.square(), 1
        if prompt == "preserve good":
            return -2 + y + preserve_curvature * x.square(), 1
        if prompt == "holdout":
            return -2 + holdout_slope * x, 1
        raise AssertionError(prompt)

    monkeypatch.setattr(runtime, "_score", score)
    return parameter, original, calls


def test_forward_only_direction_matches_autograd_and_restores(runtime, monkeypatch):
    examples = [{"prompt": "hello", "target": " blue"}]
    index = runtime.rank(examples, "head.weight", 1)["candidates"][0]["indices"]
    gradient = runtime.sensitivity("hello", " blue", "head.weight", index, 0.01)["gradient"]
    before = runtime.model.head.weight.detach().clone()
    flags = [parameter.requires_grad for parameter in runtime.model.parameters()]

    def forbidden(*args, **kwargs):
        raise AssertionError("Forward-only path allocated a full gradient or intervention clone")

    monkeypatch.setattr(runtime, "_gradient", forbidden)
    monkeypatch.setattr(runtime, "_temporary", forbidden)
    # Forward-only sparse analysis remains usable above the gradient tensor cap.
    monkeypatch.setattr(runtime_module, "MAX_ANALYSIS_PARAMETERS", 1)
    result = runtime.directional_sensitivity(examples, "head.weight", [{"indices": index, "direction": 10.0}],
                                             probe_size=0.01, step_size=0.02)
    assert result["prediction_available"] is True
    assert result["directional_derivative"] == pytest.approx(gradient, rel=0.01, abs=0.002)
    assert result["absolute_error"] < 0.001
    assert result["uses_backpropagation"] is False
    assert result["coordinates"][0]["unit_direction"] == 1
    assert torch.equal(runtime.model.head.weight, before)
    assert flags == [parameter.requires_grad for parameter in runtime.model.parameters()]
    assert runtime.workspace.summary()["edits"] == 0
    json.dumps(result, allow_nan=False)


def test_directional_curvature_recovers_quadratic_with_asymmetric_steps(runtime, monkeypatch):
    runtime._ensure_model()
    parameter = runtime.model.head.bias
    original = float(parameter[0].detach())

    def score(*_):
        x = parameter[0] - original
        return -3 + 2 * x + 4 * x.square(), 1

    monkeypatch.setattr(runtime, "_score", score)
    result = runtime.directional_sensitivity([row("target")], "head.bias", [{"indices": [0], "direction": -1}],
                                             probe_size=0.05, step_size=0.1)
    assert result["directional_derivative"] == pytest.approx(-2, abs=1e-4)
    assert result["directional_curvature"] == pytest.approx(8, abs=0.001)
    assert result["second_order_prediction"] == pytest.approx(result["actual_change"], abs=1e-6)
    assert result["absolute_error"] < abs(result["first_order_prediction"] - result["actual_change"])


def test_directional_cancellation_inside_intervention_restores(runtime):
    runtime._ensure_model()
    before = runtime.model.head.weight.detach().clone()
    ticks = 0

    def cancel():
        nonlocal ticks
        ticks += 1
        if ticks == 4:
            raise RuntimeError("cancelled inside intervention")

    with pytest.raises(RuntimeError, match="cancelled"):
        runtime.directional_sensitivity([row("hello")], "head.weight", [{"indices": [4, 0], "direction": 1}], cancel_check=cancel)
    assert torch.equal(runtime.model.head.weight, before)
    assert runtime.workspace.summary()["revision"] == 0


def test_sparse_restoration_on_failure_and_noncontiguous_parameter(runtime):
    parameter = torch.nn.Parameter(torch.arange(12.0).reshape(3, 4).T)
    before = parameter.detach().clone()
    assert not parameter.is_contiguous()
    with pytest.raises(RuntimeError, match="forced"):
        with runtime._temporary_sparse(parameter, [(2, 1), (3, 2)], [100, 200]):
            assert parameter[2, 1] == 100
            assert parameter[3, 2] == 200
            raise RuntimeError("forced")
    assert torch.equal(parameter, before)
    scalar = torch.nn.Parameter(torch.tensor(7.0))
    with runtime._temporary_sparse(scalar, [()], [8.0]):
        assert float(scalar.detach()) == 8.0
    assert float(scalar.detach()) == 7.0


def test_bf16_zero_and_off_direction_rounding_withhold_prediction(demo, tmp_path):
    from safetensors.torch import load_file, save_file
    path = tmp_path / "bf16"
    path.mkdir()
    shutil.copyfile(demo / "nwl_model.json", path / "nwl_model.json")
    tensors = {name: value.to(torch.bfloat16) for name, value in load_file(str(demo / "model.safetensors")).items()}
    tensors["head.weight"][4, 0] = 1
    tensors["head.weight"][4, 1] = 0.25
    save_file(tensors, str(path / "model.safetensors"))
    workspace = TensorWorkspace(path)
    try:
        runtime = ResearchRuntime(workspace)
        result = runtime.directional_sensitivity([row("hello")], "head.weight", [{"indices": [4, 0], "direction": 1}],
                                                step_size=1e-8, probe_size=1e-8)
        assert result["prediction_available"] is False
        assert result["actual_change"] == 0
        assert result["predicted_change"] is None
        assert "rounded to zero" in result["prediction_unavailable_reason"]
        multi = runtime.directional_sensitivity([row("hello")], "head.weight",
                                               [{"indices": [4, 0], "direction": 1}, {"indices": [4, 1], "direction": 1}],
                                               step_size=0.02, probe_size=0.01)
        assert multi["prediction_available"] is False
        assert "off the requested line" in multi["prediction_unavailable_reason"]
        assert multi["positive_probe"]["off_direction_l2"] > 0
        assert workspace.summary()["edits"] == 0
    finally:
        workspace.close()


def test_directional_rejects_duplicates_invalid_values_and_large_requests(runtime):
    for coordinates, match in (([{"indices": [0], "direction": 1}] * 2, "unique"),
                               ([{"indices": [0], "direction": 0}], "nonzero"),
                               ([{"indices": [0], "direction": float("nan")}], "finite"),
                               ([{"indices": [0], "direction": True}], "finite"),
                               ([{"indices": [99999], "direction": 1}], "range")):
        with pytest.raises(ValueError, match=match):
            runtime.directional_sensitivity([row("hello")], "head.bias", coordinates)
    with pytest.raises(ValueError, match="4096"):
        runtime.directional_sensitivity([row("hello")], "head.bias", [{"indices": [0], "direction": 1}] * 4097)


def test_guarded_real_proposal_matches_applied_checkpoint(runtime):
    target = [{"prompt": "hello", "target": " blue"}]
    preserve = [{"prompt": "1 + 1 =", "target": " 2"}]
    holdout = [{"prompt": "the sky is", "target": " blue"}]
    original = runtime.workspace.read_tensor("head.weight").copy()
    result = runtime.optimize_guarded(target, preserve, holdout, "head.weight", max_parameters=128)
    assert result["accepted"] is True
    assert result["applied"] is False
    assert result["target_change"] > 0
    assert result["holdout_evaluated"] is True
    assert result["preserve_report"]["worst_example_change"] >= -0.001
    assert result["holdout_report"]["worst_example_change"] >= -0.001
    assert 0 < result["step_l2"] <= result["trust_radius"] * 1.00001 + 1e-12
    np.testing.assert_array_equal(original, runtime.workspace.read_tensor("head.weight"))
    runtime.workspace.apply_changes(result["changes"], expected_revision=result["revision"])
    assert runtime.evaluate(target)["mean_score"] == result["target_after"]
    assert runtime.evaluate(holdout)["mean_score"] == result["holdout_report"]["after"]
    json.dumps(result, allow_nan=False)


def test_per_example_guard_rejects_hidden_average_regression(runtime, monkeypatch):
    parameter, original, calls = controlled_scores(runtime, monkeypatch, preserve_curvature=50)
    result = runtime.optimize_guarded([row("target")], [row("preserve bad", "same"), row("preserve good", "same")],
                                     [row("holdout")], "head.bias", step_size=0.1, max_parameters=2,
                                     max_preserve_drop=0.002, max_backtracks=0)
    assert result["accepted"] is False
    assert result["changes"] == []
    assert result["holdout_evaluated"] is False
    assert "holdout" not in calls
    trial = result["line_search"][0]
    assert trial["worst_preserve_example_change"] < -0.4
    assert trial["worst_preserve_group_change"] == pytest.approx(0, abs=1e-6)
    assert torch.equal(parameter, original)


def test_backtracking_finds_smaller_measured_safe_step(runtime, monkeypatch):
    parameter, original, calls = controlled_scores(runtime, monkeypatch, preserve_curvature=50)
    flags = [candidate.requires_grad for candidate in runtime.model.parameters()]
    result = runtime.optimize_guarded([row("target")], [row("preserve bad"), row("preserve good")], [row("holdout")],
                                     "head.bias", step_size=0.1, max_parameters=2, max_preserve_drop=0.002)
    assert result["accepted"] is True
    assert len(result["line_search"]) == 5
    assert result["step_l2"] == pytest.approx(0.00625, abs=1e-7)
    assert result["preserve_report"]["worst_example_change"] >= -0.002
    assert calls[-2:] == ["holdout", "holdout"]
    assert torch.equal(parameter, original)
    assert flags == [candidate.requires_grad for candidate in runtime.model.parameters()]


def test_holdout_rejection_does_not_tune_on_holdout(runtime, monkeypatch):
    parameter, original, calls = controlled_scores(runtime, monkeypatch, holdout_slope=-1)
    result = runtime.optimize_guarded([row("target")], [row("preserve bad")], [row("holdout")], "head.bias",
                                     step_size=0.1, max_parameters=2, max_holdout_drop=1e-4, max_backtracks=12)
    assert result["accepted"] is False
    assert result["changes"] == []
    assert result["proposed_parameters"] == 0
    assert result["holdout_evaluated"] is True
    assert len(result["line_search"]) == 1
    assert calls.count("holdout") == 2  # One before/after pair only.
    assert "independent holdout gate rejected" in result["rejection_reason"]
    assert torch.equal(parameter, original)


def test_guarded_rejects_overlapping_inputs_before_loading(runtime):
    for target, preserve, holdout in (([row("HELLO")], [row(" hello  ")], [row("unique")]),
                                      ([row("hello")], [row("other")], [row("ｈｅｌｌｏ")]),
                                      ([row("hello"), row("hello")], [row("other")], [row("unique")])):
        with pytest.raises(ValueError, match="overlapping"):
            runtime.optimize_guarded(target, preserve, holdout, "head.weight")
    assert runtime.model is None


def test_guarded_restores_requires_grad_and_values_after_failure(runtime, monkeypatch):
    parameter, original, _calls = controlled_scores(runtime, monkeypatch)
    original_score = runtime._score
    flags = [candidate.requires_grad for candidate in runtime.model.parameters()]

    def score(prompt, target):
        if prompt == "holdout" and not torch.equal(parameter, original):
            raise RuntimeError("failed heldout inference")
        return original_score(prompt, target)

    monkeypatch.setattr(runtime, "_score", score)
    with pytest.raises(RuntimeError, match="failed heldout"):
        runtime.optimize_guarded([row("target")], [row("preserve bad")], [row("holdout")], "head.bias", max_parameters=2)
    assert torch.equal(parameter, original)
    assert flags == [candidate.requires_grad for candidate in runtime.model.parameters()]
    assert runtime.workspace.summary()["revision"] == 0


def test_resources_are_available_without_model_loading_and_enforce_budget(runtime, monkeypatch):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    info = runtime.resource_estimate("head.weight", "directional", 16)
    assert info["model_loaded"] is False
    assert runtime.model is None
    assert info["estimated_parameter_bytes"] == runtime.workspace.summary()["parameters"] * 4
    assert info["estimated_analysis_buffer_bytes"] < runtime.resource_estimate("head.weight", "gradient")["estimated_analysis_buffer_bytes"]
    assert info["cuda"] is None
    monkeypatch.setenv("NWL_MEMORY_BUDGET_MB", "0.001")
    with pytest.raises(ValueError, match="NWL_MEMORY_BUDGET_MB"):
        runtime.predict("hello", 1)
    assert runtime.model is None
    monkeypatch.setenv("NWL_MEMORY_BUDGET_MB", "64")
    assert runtime.predict("hello", 1)["generated_tokens"] == 1
    json.dumps(info, allow_nan=False)


def test_failed_load_discards_partial_runtime_then_can_retry(runtime, monkeypatch):
    original_factory = runtime_module._tiny_model

    def fail(_config):
        runtime.model = torch.nn.Linear(2, 2)
        raise MemoryError("simulated allocation failure")

    monkeypatch.setattr(runtime_module, "_tiny_model", fail)
    with pytest.raises(ValueError, match="runtime was discarded"):
        runtime.predict("hello", 1)
    assert runtime.model is None
    assert runtime._params == {}
    assert runtime._loaded_revision is None
    monkeypatch.setattr(runtime_module, "_tiny_model", original_factory)
    assert runtime.predict("hello", 1)["completion"] == " "


def test_cuda_budget_gate_uses_reported_free_plus_reusable_cache(runtime, monkeypatch):
    # API semantics test only; this does not claim a real CUDA device was used.
    monkeypatch.setenv("NWL_DEVICE", "cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (10, 1000))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 0)
    report = runtime.resource_estimate()
    assert report["cuda"]["free_bytes"] == 10
    with pytest.raises(ValueError, match="available CUDA memory"):
        runtime._preflight_resources()
    assert runtime.model is None


@pytest.mark.parametrize("method", ["optimize", "optimize_guarded"])
def test_projection_moves_only_selected_gradients_to_cpu_before_float64(runtime, monkeypatch, method):
    # Simulate the MPS float64 restriction without claiming an MPS hardware run.
    parameter, original, _calls = controlled_scores(runtime, monkeypatch)
    original_gradient = runtime._gradient
    transfers = []
    devices = [candidate.device for candidate in runtime.model.parameters()]

    class DeviceWithoutFloat64(torch.Tensor):
        def double(self, *args, **kwargs):
            raise AssertionError("float64 conversion attempted before leaving the device")

        def cpu(self, *args, **kwargs):
            transfers.append(self.numel())
            return self.as_subclass(torch.Tensor).cpu(*args, **kwargs)

    def gradient(*args, **kwargs):
        return original_gradient(*args, **kwargs).as_subclass(DeviceWithoutFloat64)

    monkeypatch.setattr(runtime, "_gradient", gradient)
    arguments = ([row("target")], [row("preserve bad")])
    if method == "optimize_guarded":
        arguments += ([row("holdout")],)
    result = getattr(runtime, method)(*arguments, "head.bias", max_parameters=2)
    assert result["changes"]
    assert len(transfers) >= 2
    assert max(transfers) <= 2
    assert [candidate.device for candidate in runtime.model.parameters()] == devices
    assert torch.equal(parameter, original)
    json.dumps(result, allow_nan=False)


def test_evaluation_mean_of_finite_extreme_scores_does_not_overflow(runtime, monkeypatch):
    # np.mean would sum these first and return -inf, including for the group.
    def score(_prompt, _target):
        return torch.tensor(-1.6e308, dtype=torch.float64), 1

    monkeypatch.setattr(runtime, "_score", score)
    result = runtime.evaluate([row("extreme one"), row("extreme two")])
    assert result["mean_score"] == -1.6e308
    assert result["groups"]["default"]["mean_score"] == -1.6e308
    json.dumps(result, allow_nan=False)


def test_comparison_rejects_overflowing_difference_of_finite_scores():
    def report(score):
        return {"mean_score": score,
                "examples": [{**row("extreme"), "score": score}],
                "groups": {"default": {"mean_score": score, "examples": 1}}}

    with pytest.raises(ValueError, match="non-finite"):
        ResearchRuntime._comparison(report(-1.6e308), report(1.6e308))


@pytest.mark.parametrize(("prompt", "field", "invalid"), [
    ("target", "mean", float("nan")),
    ("target", "mean", float("inf")),
    ("preserve bad", "group", float("nan")),
    ("preserve bad", "example", float("nan")),
    ("holdout", "group", float("nan")),
    ("holdout", "example", -float("inf")),
])
def test_guarded_rejects_nonfinite_evidence_without_invalid_json(runtime, monkeypatch, prompt, field, invalid):
    parameter, original, calls = controlled_scores(runtime, monkeypatch)
    original_evaluate = runtime.evaluate
    flags = [candidate.requires_grad for candidate in runtime.model.parameters()]

    def evaluate(examples, cancel_check=None):
        report = original_evaluate(examples, cancel_check=cancel_check)
        if examples[0]["prompt"] == prompt and not torch.equal(parameter, original):
            if field == "mean":
                report["mean_score"] = invalid
            elif field == "group":
                report["groups"]["default"]["mean_score"] = invalid
            else:
                # A NaN after a finite example can be hidden by Python's min().
                report["examples"][-1]["score"] = invalid
        return report

    monkeypatch.setattr(runtime, "evaluate", evaluate)
    result = runtime.optimize_guarded(
        [row("target")], [row("preserve bad"), row("preserve good")], [row("holdout")],
        "head.bias", max_parameters=2, max_backtracks=0,
    )
    assert result["accepted"] is False
    assert result["changes"] == []
    assert result["proposed_parameters"] == 0
    assert len(result["line_search"]) == 1
    assert result["holdout_evaluated"] is (prompt == "holdout")
    if prompt == "holdout":
        assert calls.count("holdout") == 2
        assert result["holdout_report"] is None
        assert "non-finite" in result["rejection_reason"]
    else:
        assert "holdout" not in calls
        assert "Non-finite" in result["line_search"][0]["reason"]
    assert torch.equal(parameter, original)
    assert flags == [candidate.requires_grad for candidate in runtime.model.parameters()]
    assert runtime.workspace.summary()["revision"] == 0
    json.dumps(result, allow_nan=False)


def test_guarded_nonfinite_holdout_forward_restores_parameters(runtime, monkeypatch):
    parameter, original, _calls = controlled_scores(runtime, monkeypatch)
    original_score = runtime._score
    flags = [candidate.requires_grad for candidate in runtime.model.parameters()]

    def score(prompt, target):
        if prompt == "holdout" and not torch.equal(parameter, original):
            return torch.tensor(float("nan")), 1
        return original_score(prompt, target)

    monkeypatch.setattr(runtime, "_score", score)
    result = runtime.optimize_guarded([row("target")], [row("preserve bad")], [row("holdout")],
                                     "head.bias", max_parameters=2)
    assert result["accepted"] is False
    assert result["changes"] == []
    assert result["holdout_evaluated"] is True
    assert result["holdout_report"] is None
    assert len(result["line_search"]) == 1
    assert torch.equal(parameter, original)
    assert flags == [candidate.requires_grad for candidate in runtime.model.parameters()]
    assert runtime.workspace.summary()["revision"] == 0
    json.dumps(result, allow_nan=False)
