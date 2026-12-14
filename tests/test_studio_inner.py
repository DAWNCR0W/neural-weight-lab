"""Check internal candidates against independent forwards."""
from types import SimpleNamespace

import pytest

from neural_weight_lab import studio_inner
from neural_weight_lab.influence_probe import _forward
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


def _trace(runtime, prompt, target):
    ids = tuple(runtime._encode(prompt))
    forward = _forward(runtime, torch)
    with torch.no_grad():
        logits = forward(ids, 1, None)[0].double().cpu().numpy()
    trace = SimpleNamespace(runtime=runtime, model=runtime.model, revision=runtime.revision,
                            logits=(logits,), token_ids=(ids,))
    return trace, runtime._encode(target)[0]


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    with TensorWorkspace(create_demo(tmp_path / "demo")) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        yield runtime


def _assert_measured(runtime, trace, target, result):
    tensor = result["tensor"]
    parameter = runtime._params[tensor]
    before = parameter.detach().clone()
    forward = _forward(runtime, torch)
    candidates = result["candidates"]
    assert candidates and len(candidates) <= 5
    assert len(candidates) <= result["tested"] <= 8
    assert result["method"] == "full_model_replay"
    assert len({candidate["indices"][1] for candidate in candidates}) == len(candidates)
    effects = []
    with torch.no_grad():
        ids = trace.token_ids[0]
        baseline = forward(ids, 1, None)[0].double().log_softmax(0)[target].item()
        for row in candidates:
            index = tuple(row["indices"])
            assert row["suggested_value"] == 0
            assert row["value"] == before[index].item()
            assert row["contribution"] == row["activation"] * row["runtime_value"]
            with runtime._temporary_sparse(parameter, [index], [0]):
                logits = forward(ids, 1, None)[0].double()
                direct = logits.log_softmax(0)[target].item()
            assert row["after_top_id"] == int(logits.argmax())
            assert row["after_log_probability"] == pytest.approx(direct, abs=2e-11)
            assert row["delta_log_probability"] == pytest.approx(direct - baseline, abs=2e-11)
            effects.append(abs(row["delta_log_probability"]))
    assert effects == sorted(effects, reverse=True)
    assert effects[0] > 0
    assert torch.equal(parameter, before)
    assert runtime.revision == trace.revision
    assert not runtime.workspace.history()
    runtime._assert_probe_hooks_absent()


def test_demo_shortlist_is_deterministic_and_measured(demo):
    trace, target = _trace(demo, "the sky is ", "b")
    result = studio_inner.discover_inner(demo, trace, target)
    assert result["tensor"] == "mlp.weight"
    assert result["available_layers"] == studio_inner.available_inner_layers(demo) == [0]
    assert "leading competitor" in result["selection"]
    assert all(row["position"] == len(trace.token_ids[0]) - 1 for row in result["candidates"])
    assert result == studio_inner.discover_inner(demo, trace, target, layer=0)
    _assert_measured(demo, trace, target, result)


def test_native_qwen_retains_checkpoint_without_persisting_edits(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from test_model_compatibility import make_model

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    path = tmp_path / "qwen"
    make_model(path, "qwen2")
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        trace, target = _trace(runtime, "hello world", "blue")
        result = studio_inner.discover_inner(runtime, trace, target)
        assert result["layer"] == result["available_layers"][-1]
        assert result["tensor"] == f'model.layers.{result["layer"]}.mlp.down_proj.weight'
        assert "leading competitor" in result["selection"]
        _assert_measured(runtime, trace, target, result)


def test_invalid_requests_never_run_a_forward(demo, monkeypatch):
    trace, target = _trace(demo, "hello ", "w")

    def unexpected(*_args):
        pytest.fail("Invalid requests must not run a forward")

    monkeypatch.setattr(studio_inner, "_forward", unexpected)
    with pytest.raises(ValueError, match="Choose a valid"):
        studio_inner.discover_inner(demo, trace, -1)
    with pytest.raises(ValueError, match="Choose a supported"):
        studio_inner.discover_inner(demo, trace, target, layer=True)
    with pytest.raises(ValueError, match="Choose a supported"):
        studio_inner.discover_inner(demo, trace, target, layer=123)
    trace.token_ids = ((1,) * 257,)
    with pytest.raises(ValueError, match="256 tokens"):
        studio_inner.discover_inner(demo, trace, target)
    trace.revision += 1
    with pytest.raises(ValueError, match="The model changed"):
        studio_inner.discover_inner(demo, trace, target)


@pytest.mark.parametrize("stopped_at", [1, 2])
def test_forward_error_removes_hook_and_restores_the_weight(demo, monkeypatch, stopped_at):
    trace, target = _trace(demo, "hello ", "w")
    parameter = demo._params["mlp.weight"]
    before = parameter.detach().clone()
    forward = _forward(demo, torch)
    calls = 0

    def stop_on_forward(*args):
        nonlocal calls
        calls += 1
        if calls == stopped_at:
            if calls == 2:
                assert not torch.equal(parameter, before)
            raise RuntimeError("injected forward failure")
        return forward(*args)

    monkeypatch.setattr(studio_inner, "_forward", lambda *_args: stop_on_forward)
    with pytest.raises(RuntimeError, match="injected forward failure"):
        studio_inner.discover_inner(demo, trace, target)
    demo._assert_probe_hooks_absent()
    assert torch.equal(parameter, before)
    assert demo.revision == trace.revision
