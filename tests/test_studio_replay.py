import json
from types import SimpleNamespace

import numpy as np
import pytest

from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.studio_replay import inspect_coordinate, verify
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return create_demo(tmp_path_factory.mktemp("studio-replay") / "demo")


@pytest.fixture
def runtime(demo):
    with TensorWorkspace(demo) as workspace:
        lab = ResearchRuntime(workspace)
        lab._ensure_model()
        yield lab


def _trace(runtime, prompts, tensor=None, tied=False, activations=None):
    revision, model = runtime.revision, runtime.model

    def check():
        if runtime.revision != revision or runtime.model is not model:
            raise ValueError("Stale experiment")

    ids = tuple(tuple(runtime._encode(prompt) or [runtime._bos()]) for prompt in prompts)
    return SimpleNamespace(runtime=runtime, revision=revision, model=model, check=check, prompts=prompts,
                           token_ids=ids, logits=tuple(_logits(runtime, prompt) for prompt in ids),
                           tensor=tensor, tied=tied, activations=activations or (None,) * len(prompts))


def _logits(runtime, ids):
    with torch.no_grad():
        return runtime._logits(torch.tensor([ids], device=runtime._device))[0, -1].cpu().double().numpy()


def _normalize(logits):
    p = np.exp(logits - logits.max())
    return p / p.sum()


def test_replay_matches_persistent_single_coordinate_edit(runtime, monkeypatch):
    prompts = ("the sky is ", "the sun is ", "hello ")
    target = runtime._encode("b")[0]
    tensor, index = "head.weight", [target, 3]
    runtime.workspace.edit(tensor, index, 1.125, expected_revision=0)
    runtime._ensure_model()
    trace = _trace(runtime, prompts, tensor)
    baseline = [_normalize(row) for row in trace.logits]
    continuation_before = runtime.predict(prompts[0], 4)["completion"]
    model = runtime.model
    state = {name: p.detach().clone() for name, p in model.named_parameters()}
    history = runtime.workspace.history()

    def fail_full_clone(*_args):
        pytest.fail("Replay uses a sparse intervention, never a full tensor clone.")

    monkeypatch.setattr(runtime, "_temporary", fail_full_clone)
    result = verify(runtime, trace, tensor, index, -10.0, target, tokens=4)
    json.dumps(result, allow_nan=False)
    assert result["method"] == "full_model_replay"
    assert result["current"] == 1.125 and result["value"] == -10.0
    assert result["generation"]["before"] == continuation_before
    assert result["changed_answers"] == sum(row["top_changed"] for row in result["contexts"])
    assert runtime.revision == 1 and runtime.workspace.history() == history
    assert all(torch.equal(p, state[name]) for name, p in model.named_parameters())
    assert all(p.grad is None for p in model.parameters())
    assert all(not module._forward_pre_hooks for module in model.modules())

    runtime.workspace.edit(tensor, index, -10.0, expected_revision=1)
    runtime._ensure_model()
    assert result["generation"]["after"] == runtime.predict(prompts[0], 4)["completion"]
    for before, ids, row in zip(baseline, trace.token_ids, result["contexts"]):
        after = _normalize(_logits(runtime, ids))
        change = after - before
        biggest = int(np.argmax(np.abs(change)))
        assert row["before"]["target"]["probability"] == pytest.approx(before[target])
        assert row["after"]["target"]["probability"] == pytest.approx(after[target])
        assert row["before"]["target"]["log_probability"] == pytest.approx(np.log(before[target]))
        assert row["target_change"] == pytest.approx(change[target])
        assert row["after"]["top"]["token_id"] == int(np.argmax(after))
        assert row["most_affected"]["token_id"] == biggest
        assert row["most_affected"]["change"] == pytest.approx(change[biggest])
        assert row["tv_distance"] == pytest.approx(np.abs(change).sum() / 2.0)
        assert row["after"]["contribution"] == pytest.approx(-10.0 * row["after"]["activation"])
    with pytest.raises(ValueError, match="Stale"):
        verify(runtime, trace, tensor, index, -5.0, target)


def test_inspection_identifies_a_token_and_an_internal_connection(runtime):
    token = runtime._encode("b")[0]
    hidden = np.full(runtime.model.head.in_features, 0.25)
    trace = _trace(runtime, ("the sky is ",), "head.weight", activations=(hidden,))
    head = inspect_coordinate(runtime, trace, "head.weight", [token, 2])
    assert head["dtype"] == "F32" and head["original"] == head["current"]
    assert head["mechanism"]["token"] == "b"
    assert head["mechanism"]["output_channel"] == token
    assert head["mechanism"]["input_channel"] == 2
    assert head["contexts"] == [{"activation": 0.25, "contribution": head["runtime_current"] * 0.25,
                                 "shared_token_in_prompt": False}]
    internal = inspect_coordinate(runtime, trace, "mlp.weight", [3, 4])
    assert internal["mechanism"]["kind"] == "mlp"
    assert internal["mechanism"]["input_channel"] == 4
    assert internal["mechanism"]["output_channel"] == 3
    assert internal["mechanism"]["token"] is None


def test_replay_restores_parameter_and_hook_on_failure(runtime, monkeypatch):
    trace = _trace(runtime, ("hello",))
    indices = [0, 1]
    value = runtime.model.mlp.weight[0, 1].item()
    original_logits = runtime._logits

    def fail_only_during_change(input_ids):
        if runtime.model.mlp.weight[0, 1].item() != value:
            raise RuntimeError("Injected forward failure")
        return original_logits(input_ids)

    monkeypatch.setattr(runtime, "_logits", fail_only_during_change)
    with pytest.raises(RuntimeError, match="Injected"):
        verify(runtime, trace, "mlp.weight", indices, value + 1, 5)
    assert runtime.model.mlp.weight[0, 1].item() == value
    assert not runtime.model.mlp._forward_pre_hooks
    assert runtime.workspace.history() == []
    with pytest.raises(ValueError, match="finite"):
        verify(runtime, trace, "mlp.weight", indices, float("nan"), 5)
    with pytest.raises(ValueError, match="target token"):
        verify(runtime, trace, "mlp.weight", indices, value, len(trace.logits[0]))


def test_replay_measures_tied_input_row_when_prompt_uses_the_token(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    from test_model_compatibility import make_model

    model = tmp_path / "gpt2"
    make_model(model, "gpt2")
    with TensorWorkspace(model) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        tensor = "transformer.wte.weight"
        target = runtime._encode("blue")[0]
        trace = _trace(runtime, ("blue", "hello world"), tensor, tied=True)
        coordinate = inspect_coordinate(runtime, trace, tensor, [target, 3])
        assert coordinate["mechanism"]["kind"] == "tied"
        assert coordinate["contexts"][0]["shared_token_in_prompt"]
        assert not coordinate["contexts"][1]["shared_token_in_prompt"]
        result = verify(runtime, trace, tensor, [target, 3], 0.1, target)
        for context in result["contexts"]:
            assert context["tv_distance"] > 0.0
        assert workspace.revision == 0


def test_sweep_never_yields_with_an_intervention_and_stops_on_revision_change(runtime):
    from neural_weight_lab.studio_replay import verify_many

    trace = _trace(runtime, ("hello ", "world"))
    original = runtime.model.mlp.weight.clone()
    before = torch.random.get_rng_state()
    steps = verify_many(runtime, trace, "mlp.weight", [0, 0], [-1.0, 0.0, 1.0], 1)
    next(steps)
    assert torch.equal(runtime.model.mlp.weight, original)
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.is_grad_enabled() and not runtime.model.mlp._forward_pre_hooks
    runtime.workspace.edit("mlp.weight", [0, 0], 0.5)
    with pytest.raises(ValueError, match="Stale"):
        next(steps)
    assert torch.equal(runtime.model.mlp.weight, original)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU required")),
])
def test_transfer_before_float64_for_studio_influence_and_exact_replay(demo, monkeypatch, device):
    """Exercise the Metal failure on hardware and guard the transfer order on CPU."""
    from neural_weight_lab.exact_replay import ReplayEvaluator
    from neural_weight_lab.influence_probe import _forward, _observe
    from neural_weight_lab.studio_inner import discover_inner
    from neural_weight_lab.studio_readout import capture
    from neural_weight_lab.studio_replay import verify_many

    monkeypatch.setenv("NWL_DEVICE", device)
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    transfer = torch.Tensor.to

    def guarded(tensor, *args, **kwargs):
        if kwargs.get("device") == "cpu" and kwargs.get("dtype") == torch.float64:
            pytest.fail("A combined transfer and double cast may attempt float64 on Metal")
        return transfer(tensor, *args, **kwargs)

    with TensorWorkspace(demo) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime.verify()
        assert runtime._device.type == device
        monkeypatch.setattr(torch.Tensor, "to", guarded)
        prompts = ["1+1=2, 2 + 2 = ", "3 + 3 = "]
        trace = capture(runtime, prompts)
        options = trace.options(target="6")
        target = options["selected"]["token_id"]
        candidate = options["candidates"][0]
        name, index = candidate["tensor"], candidate["indices"]
        original = runtime._params[name].detach().cpu().clone()
        rows = list(verify_many(runtime, trace, name, index, [0.5, -0.25], target, tokens=2))
        assert len(rows) == 2 and all(len(row["contexts"]) == 2 for row in rows)
        assert torch.equal(original, runtime._params[name].detach().cpu())
        assert discover_inner(runtime, trace, target, layer=0)["tested"] > 0
        prompt = list(trace.token_ids[0])
        with torch.no_grad():
            observed, probabilities = _observe(runtime, _forward(runtime, torch), torch, prompt,
                                               [target], 0, None, precise_score=True)
        assert probabilities.device.type == "cpu"
        assert observed["score"] == pytest.approx(rows[0]["contexts"][0]["before"]["target"]["log_probability"])
        evaluator = ReplayEvaluator(runtime, prompt, [target])
        try:
            scores, method = evaluator.evaluate(name, 0, 3)
            assert method == "full" and np.isfinite(scores).all()
            assert evaluator.baseline_score == pytest.approx(observed["score"])
        finally:
            evaluator.close()
        workspace.edit(name, index, 0.5)
        after = capture(runtime, prompts).options(target_id=target)
        assert after["selected"]["probability"] == pytest.approx(rows[0]["contexts"][0]["after"]["target"]["probability"])
        workspace.undo()
        restored = capture(runtime, prompts)
        assert torch.equal(original, runtime._params[name].detach().cpu())
        assert all(np.array_equal(a, b) for a, b in zip(trace.logits, restored.logits, strict=True))
