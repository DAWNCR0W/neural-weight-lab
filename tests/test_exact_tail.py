"""Exercise finite zeroing on every supported projection in a tiny native Qwen."""
import numpy as np
import pytest

from neural_weight_lab.exact_tail import TailEvaluator
from neural_weight_lab.influence_probe import _encode_examples, _forward
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


@pytest.fixture
def qwen(tmp_path, monkeypatch):
    from test_model_compatibility import make_model

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    path = tmp_path / "qwen"
    make_model(path, "qwen2")
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        yield runtime


@pytest.mark.parametrize("vocab_block", [5, 8192])
def test_finite_tail_zeroing_matches_separate_multitoken_forwards(qwen, monkeypatch, vocab_block):
    from neural_weight_lab import exact_tail

    monkeypatch.setattr(exact_tail, "_VOCABULARY_BLOCK", vocab_block)
    example = {"prompt": "hello world", "target": "blue one two"}
    (prompt, target), = _encode_examples(qwen, [example], generation_tokens=0)
    forward = _forward(qwen, torch)
    evaluator = TailEvaluator(qwen, prompt, target)

    def score():
        logits = forward(prompt + target[:-1], len(target), None).double()
        return logits.log_softmax(dim=-1)[torch.arange(len(target)), target].mean().item()

    assert not evaluator.supports("model.layers.0.self_attn.o_proj.weight")
    with torch.no_grad():
        baseline = score()
        for name in ("model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight",
                     "model.layers.0.mlp.down_proj.weight", "model.norm.weight"):
            weight = qwen._params[name]
            width = weight.shape[-1]
            left, stop = width - 3, min(weight.numel(), width + 5)
            assert evaluator.supports(name)
            analytic = evaluator.evaluate(name, left, stop)
            direct = []
            for ordinal in range(left, stop):
                index = tuple(int(value) for value in np.unravel_index(ordinal, weight.shape))
                with qwen._temporary_sparse(weight, [index], [0.0]):
                    direct.append(score() - baseline)
            np.testing.assert_allclose(analytic, direct, atol=4e-8)
        assert score() == baseline
    evaluator.close()
    qwen._assert_probe_hooks_absent()
    assert not qwen.workspace.history()


def test_tail_skips_native_bf16_and_unsupported_modules(qwen):
    name = "model.layers.0.mlp.up_proj.weight"
    qwen.model.to(dtype=torch.bfloat16)
    assert not TailEvaluator(qwen, [3], [4]).supports(name)
    qwen.model.to(dtype=torch.float32)
    qwen.model.model.layers[0].mlp.act_fn = torch.nn.ReLU()
    assert not TailEvaluator(qwen, [3], [4]).supports(name)


def test_tail_hooks_are_removed_when_the_capture_is_cancelled(qwen, monkeypatch):
    from neural_weight_lab import exact_tail

    class Interrupted(Exception):
        pass

    def stop(*_args):
        raise Interrupted

    monkeypatch.setattr(exact_tail, "_forward", lambda *_args: stop)
    evaluator = TailEvaluator(qwen, [3], [4])
    with pytest.raises(Interrupted):
        evaluator.evaluate("model.norm.weight", 0, 1)
    qwen._assert_probe_hooks_absent()


def test_demo_uses_the_general_replay_path(tmp_path, monkeypatch):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    with TensorWorkspace(create_demo(tmp_path / "demo")) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        assert not TailEvaluator(runtime, [3], [4]).supports("model.norm.weight")
