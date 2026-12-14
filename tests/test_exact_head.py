"""Check that the finite output formula is independent of gradient scanning."""

import numpy as np
import pytest

from neural_weight_lab import atlas_head, exact_head
from neural_weight_lab.influence_probe import _encode_examples, _forward
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    with TensorWorkspace(create_demo(tmp_path / "demo")) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        yield runtime


def _example(runtime, prompt="hello", target=" world"):
    (encoded,) = _encode_examples(runtime, [{"prompt": prompt, "target": target}], 0)
    return encoded


def _direct(runtime, prompt, target, tensor, start, stop):
    parameter = runtime._params[tensor]
    forward = _forward(runtime, torch)
    positions = torch.arange(len(target))

    def score():
        logits = forward(prompt + target[:-1], len(target), None).double()
        return logits.log_softmax(dim=-1)[positions, target].mean().item()

    with torch.no_grad():
        baseline = score()
        effects = []
        for offset in range(start, stop):
            index = divmod(offset, parameter.shape[1])
            before = parameter[index].item()
            with runtime._temporary_sparse(parameter, [index], [0.0]):
                effects.append(score() - baseline)
            assert parameter[index].item() == before
        assert score() == baseline
        return effects


def test_demo_finite_effects_are_lazy_float64_and_match_direct(demo, monkeypatch):
    monkeypatch.setattr(exact_head, "_CHUNK_COORDINATES", 3)
    prompt, target = _example(demo)
    tensor = "head.weight"
    head = demo._params[tensor]
    evaluator = exact_head.HeadEvaluator(demo, prompt, target)
    assert evaluator.eligible_ranges(tensor) == [(0, head.numel())]
    assert evaluator.eligible_ranges("embed.weight") == []
    assert evaluator.trace is None
    # Cross from a non-target row into the first target's vocabulary row.
    start = target[0] * head.shape[1] - 2
    stop = start + 10
    effects = evaluator.evaluate(tensor, start, stop)
    assert effects.dtype == np.float64
    np.testing.assert_allclose(
        effects, _direct(demo, prompt, target, tensor, start, stop), atol=3e-7, rtol=2e-5
    )
    trace = evaluator.trace
    evaluator.evaluate(tensor, 0, 1)
    assert evaluator.trace is trace
    evaluator.close()
    assert evaluator.trace is None
    assert demo.revision == 0
    demo._assert_probe_hooks_absent()
    assert all(parameter.grad is None for parameter in demo.model.parameters())


def test_tied_projection_restricts_rows_used_in_teacher_forcing(tmp_path, monkeypatch):
    from test_model_compatibility import make_model

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    path = tmp_path / "gpt2"
    make_model(path, "gpt2")
    tensor = "transformer.wte.weight"
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        prompt, target = _example(runtime, "", "hello world")
        evaluator = exact_head.HeadEvaluator(runtime, prompt, target)
        ranges = evaluator.eligible_ranges(tensor)
        head = runtime._params[tensor]
        cols = head.shape[1]
        excluded = set(prompt + target[:-1])
        assert sum(stop - start for start, stop in ranges) == head.numel() - len(excluded) * cols
        for token in excluded:
            with pytest.raises(exact_head.UnsupportedHeadError, match="model replay"):
                evaluator.evaluate(tensor, token * cols, token * cols + 1)
        start = target[-1] * cols
        stop = start + 3
        np.testing.assert_allclose(
            evaluator.evaluate(tensor, start, stop),
            _direct(runtime, prompt, target, tensor, start, stop),
            atol=4e-8,
            rtol=2e-5,
        )
        runtime.model.to(dtype=torch.bfloat16)
        assert exact_head.HeadEvaluator(runtime, prompt, target).eligible_ranges(tensor) == []


def test_cancelled_head_capture_removes_hooks(demo, monkeypatch):
    class Cancelled(Exception):
        pass

    def interrupt(*args):
        raise Cancelled

    monkeypatch.setattr(atlas_head, "_forward", lambda *args: interrupt)
    evaluator = exact_head.HeadEvaluator(demo, *_example(demo))
    with pytest.raises(Cancelled):
        evaluator.evaluate("head.weight", 0, 1)
    demo._assert_probe_hooks_absent()
    assert evaluator.trace is None


def test_projection_capture_failure_switches_ranges_to_replay(demo, monkeypatch):
    monkeypatch.setattr(exact_head, "_capture", lambda *args: None)
    evaluator = exact_head.HeadEvaluator(demo, *_example(demo))
    assert evaluator.eligible_ranges("head.weight")
    with pytest.raises(exact_head.UnsupportedHeadError, match="final logits"):
        evaluator.evaluate("head.weight", 0, 1)
    assert evaluator.eligible_ranges("head.weight") == []
