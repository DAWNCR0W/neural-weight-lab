"""Check individualized zeroing with frozen prefixes and independent batch lanes."""
import math

import numpy as np
import pytest

from neural_weight_lab.exact_replay import ReplayEvaluator
from neural_weight_lab.influence_probe import _encode_examples, _forward
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def execution(monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def qwen(tmp_path):
    from test_model_compatibility import make_model
    from transformers import Qwen2ForCausalLM

    path = tmp_path / "qwen2"
    make_model(path, "qwen2")
    config = Qwen2ForCausalLM.config_class.from_pretrained(path, local_files_only=True)
    config.num_hidden_layers = 2
    config.layer_types = ["full_attention", "full_attention"]
    config.tie_word_embeddings = True
    Qwen2ForCausalLM(config).save_pretrained(path)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        yield runtime


@pytest.fixture
def demo(tmp_path):
    with TensorWorkspace(create_demo(tmp_path / "demo")) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        yield runtime


def _tokens(runtime):
    return _encode_examples(runtime, [{"prompt": "hello", "target": " world blue"}], 0)[0]


def _same_as_forward(runtime, name, offsets, tokens):
    parameter = runtime._params[name]
    prompt, target = tokens
    forward = _forward(runtime, torch)
    indices = prompt + target[:-1]

    def score():
        logits = forward(indices, len(target), None)
        # Use the same accurately summed target metric as the independent
        # intervention. Tensor.mean can round differently across CPU builds.
        terms = logits.double().log_softmax(-1)[np.arange(len(target)), target]
        return math.fsum(terms.tolist()) / len(target)

    with torch.no_grad():
        baseline = score()
        for offset in offsets:
            index = tuple(int(x) for x in np.unravel_index(offset, parameter.shape))
            saved = parameter[index].item()
            with runtime._temporary_sparse(parameter, [index], [0.0]):
                yield score() - baseline
            assert parameter[index].item() == saved
        assert score() == baseline


@pytest.mark.parametrize("name,actual", [
    ("model.layers.0.self_attn.v_proj.bias", "replay"),
    ("model.layers.1.self_attn.q_proj.weight", "replay"),
    ("model.layers.1.mlp.down_proj.weight", "replay"),
    ("model.norm.weight", "replay"),
    ("model.embed_tokens.weight", "full"),
])
def test_single_replay_matches_full_forward(qwen, name, actual):
    tokens = _tokens(qwen)
    evaluator = ReplayEvaluator(qwen, *tokens)
    offsets = [3, 0, 1]
    reference = list(_same_as_forward(qwen, name, offsets, tokens))
    result, source = evaluator.evaluate_indices(name, offsets)
    assert source == actual
    np.testing.assert_array_equal(result, reference)
    assert qwen.workspace.history() == []
    qwen._assert_probe_hooks_absent()
    evaluator.close()
    with pytest.raises(ValueError, match="same loaded model"):
        evaluator.evaluate(name, 0, 1)


@pytest.mark.parametrize("name", [
    "model.layers.1.self_attn.q_proj.bias",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.1.mlp.down_proj.weight",
])
def test_batch_has_one_actual_counterfactual_per_lane(qwen, name):
    parameter = qwen._params[name]
    tokens = _tokens(qwen)
    offsets = [parameter.numel() - 1, 0, 1, 3, 4, 7]
    expected = list(_same_as_forward(qwen, name, offsets, tokens))
    evaluator = ReplayEvaluator(qwen, *tokens, batch_size=4)
    values, source = evaluator.evaluate_indices(name, offsets)
    assert source == "batch"
    np.testing.assert_allclose(values, expected, rtol=3e-4, atol=3e-7)
    assert qwen.workspace.history() == []
    qwen._assert_probe_hooks_absent()


def test_full_fallback_for_other_architectures(demo):
    tokens = _tokens(demo)
    evaluator = ReplayEvaluator(demo, *tokens, batch_size=8)
    offsets = [3, 4, 5]
    result, source = evaluator.evaluate("head.weight", 3, 6)
    np.testing.assert_array_equal(result, list(_same_as_forward(demo, "head.weight", offsets, tokens)))
    assert source == "full"
    with pytest.raises(ValueError, match="outside the selected tensor"):
        evaluator.evaluate_indices("head.weight", [-1])
    with pytest.raises(ValueError, match="outside the executable scalar layout"):
        evaluator.evaluate("missing.weight", 3, 6)


def test_full_strategy_disables_prefix_and_batch(qwen):
    tokens = _tokens(qwen)
    evaluator = ReplayEvaluator(qwen, *tokens, batch_size=8, strategy="full")
    _, source = evaluator.evaluate("model.layers.1.mlp.down_proj.weight", 0, 2)
    assert source == "full"
    assert evaluator.prefix is None


@pytest.mark.parametrize("batch_size", [1, 4])
def test_cancel_restores_scalar_and_removes_hooks(qwen, batch_size):
    class Stopped(Exception):
        pass

    tokens = _tokens(qwen)
    linear = qwen.model.model.layers[-1].mlp.up_proj
    name = "model.layers.1.mlp.up_proj.weight"
    parameter = linear.weight
    before = parameter[0, 0].item()

    def stop_during_intervention():
        if parameter[0, 0].item() == 0 or linear._forward_hooks:
            raise Stopped

    assert before != 0
    evaluator = ReplayEvaluator(qwen, *tokens, stop_during_intervention, batch_size=batch_size)
    with pytest.raises(Stopped):
        evaluator.evaluate(name, 0, 2)
    assert parameter[0, 0].item() == before
    qwen._assert_probe_hooks_absent()
    assert qwen.workspace.history() == []


def test_batch_existing_numerical_zero_stays_zero(qwen):
    linear = qwen.model.model.layers[-1].mlp.up_proj
    tokens = _tokens(qwen)
    with torch.no_grad():
        linear.weight[0, 0] = 0
    evaluator = ReplayEvaluator(qwen, *tokens, batch_size=4)
    values, source = evaluator.evaluate("model.layers.1.mlp.up_proj.weight", 0, 3)
    assert source == "batch"
    assert values[0] == 0


def test_batch_shape_and_score_are_stable_across_chunk_sizes(qwen, monkeypatch):
    evaluator = ReplayEvaluator(qwen, *_tokens(qwen), batch_size=4)
    suffix = evaluator._suffix
    batch_widths = []

    def capture(index, lanes=1):
        if lanes > 1:
            batch_widths.append(lanes)
        return suffix(index, lanes)

    monkeypatch.setattr(evaluator, "_suffix", capture)
    name = "model.layers.1.mlp.up_proj.weight"
    single, single_source = evaluator.evaluate_indices(name, [7])
    full, full_source = evaluator.evaluate_indices(name, [5, 6, 7, 8])
    partial, partial_source = evaluator.evaluate_indices(name, [3, 7])
    assert single_source == full_source == partial_source == "batch"
    assert batch_widths == [5, 5, 5]
    assert len(single) == 1 and len(partial) == 2
    assert single[0] == full[2] == partial[1]


def test_batch_oom_keeps_resume_shape_and_removes_hook(qwen, monkeypatch):
    evaluator = ReplayEvaluator(qwen, *_tokens(qwen), batch_size=4)
    suffix = evaluator._suffix
    attempted_widths = []

    def out_of_memory(index, lanes=1):
        if lanes > 1:
            attempted_widths.append(lanes)
            raise torch.OutOfMemoryError
        return suffix(index, lanes)

    monkeypatch.setattr(evaluator, "_suffix", out_of_memory)
    with pytest.raises(ValueError, match="smaller batch size"):
        evaluator.evaluate("model.layers.1.mlp.up_proj.weight", 3, 5)
    assert attempted_widths == [5]
    qwen._assert_probe_hooks_absent()
