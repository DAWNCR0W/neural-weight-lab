"""Validate analytic output rows against independent model forwards."""
import numpy as np
import pytest

from neural_weight_lab import atlas_gradient, atlas_head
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


def _measure(measure, runtime, example):
    chunks = {}

    def collect(name, offset, scores):
        parts = chunks.setdefault(name, [])
        assert sum(map(len, parts)) == offset
        parts.append(scores.copy())

    report = measure(runtime, example, collect)
    return report, {name: np.concatenate(parts) for name, parts in chunks.items()}


def _direct(runtime, tensor, example, coordinates):
    parameter = runtime._params[tensor]
    (prompt, target), = _encode_examples(runtime, [example], generation_tokens=0)
    forward = _forward(runtime, torch)

    def score():
        logits = forward(prompt + target[:-1], len(target), None).double()
        return logits.log_softmax(dim=-1)[np.arange(len(target)), target].mean().item()

    with torch.no_grad():
        baseline = score()
        for index in coordinates:
            before = parameter[index].item()
            with runtime._temporary_sparse(parameter, [index], [0.0]):
                yield score() - baseline
            assert parameter[index].item() == before
        assert score() == baseline


def test_output_only_coordinates_match_direct_ablation(demo, monkeypatch):
    # Force a chunk boundary through vocabulary rows.
    monkeypatch.setattr(atlas_gradient, "CHUNK_ELEMENTS", 113)
    example = {"prompt": "hello", "target": " world"}
    expected, baseline = _measure(atlas_gradient.measure, demo, example)
    report, values = _measure(atlas_head.measure_head, demo, example)
    head = report.pop("head")
    name = "head.weight"
    parameter = demo._params[name]
    assert report == expected
    assert head == {"tensor": name, "excluded_rows": [], "eligible_coordinates": parameter.numel(),
                    "tied": False, "method": "analytic_single_logit", "reason": None}
    coords = [(i, c) for i in (0, demo._encode(" ")[0], demo._encode("w")[0], parameter.shape[0] - 1)
              for c in (0, 1, parameter.shape[1] - 1)]
    result = values[name].reshape(parameter.shape)
    reference = list(_direct(demo, name, example, coords))
    np.testing.assert_allclose([result[x] for x in coords], reference, atol=3e-7, rtol=2e-5)
    assert any(abs(result[x] - baseline[name].reshape(parameter.shape)[x]) > 1e-5 for x in coords)
    for key in values.keys() - {name}:
        np.testing.assert_array_equal(values[key], baseline[key])
    assert demo.revision == 0
    assert demo.workspace.history() == []


@pytest.mark.parametrize("family,name", [("gpt2", "transformer.wte.weight"),
                                         ("qwen2", "model.embed_tokens.weight")])
def test_tied_output_uses_teacher_forced_context_but_not_final_target_token(tmp_path, monkeypatch, family, name):
    from test_model_compatibility import make_model

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    path = tmp_path / family
    make_model(path, family)
    if family == "qwen2":
        from transformers import Qwen2ForCausalLM

        model = Qwen2ForCausalLM.from_pretrained(path, local_files_only=True)
        model.config.tie_word_embeddings = True
        model.tie_weights()
        model.save_pretrained(path)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        example = {"prompt": "", "target": "hello world"}
        _, baseline = _measure(atlas_gradient.measure, runtime, example)
        report, values = _measure(atlas_head.measure_head, runtime, example)
        parameter = runtime._params[name]
        shape = parameter.shape
        hello, world = runtime._encode(example["target"])
        excluded = sorted([runtime._bos(), hello])
        assert report["head"]["tensor"] == name
        assert report["head"]["excluded_rows"] == excluded
        assert report["head"]["eligible_coordinates"] == (shape[0] - 2) * shape[1]
        assert report["head"]["tied"]
        scores = values[name].reshape(shape)
        np.testing.assert_array_equal(scores[excluded], baseline[name].reshape(shape)[excluded])
        coords = [(0, 0), (world, 1), (world, 5)]
        np.testing.assert_allclose([scores[x] for x in coords], list(_direct(runtime, name, example, coords)),
                                   atol=4e-8, rtol=2e-5)
        runtime.model.to(dtype=torch.bfloat16)
        expected, bf16 = _measure(atlas_gradient.measure, runtime, example)
        native, fallback = _measure(atlas_head.measure_head, runtime, example)
        assert native.pop("head")["reason"] == "output_requires_fp32_or_fp64"
        assert native == expected
        for key, value in fallback.items():
            np.testing.assert_array_equal(value, bf16[key])


def test_output_capture_hooks_are_removed_on_cancel(demo, monkeypatch):
    class Stop(Exception):
        pass

    def stop(*_args):
        raise Stop

    monkeypatch.setattr(atlas_head, "_forward", lambda *_args: stop)
    example = {"prompt": "hello", "target": " world"}
    with pytest.raises(Stop):
        _measure(atlas_head.measure_head, demo, example)
    demo._assert_probe_hooks_absent()
    assert not any(parameter.grad is not None for parameter in demo.model.parameters())


def test_log_multiplier_handles_saturated_softmax_and_overflowing_exp():
    # Relative to a dominant logit of 0, the other token starts at -900.
    # Pushing it to 100 changes the log of the normalization by 100.
    effect = atlas_head._log_multiplier(np.array([1000.0, -1000.0]),
                                        np.array([-900.0, -0.0]), np.array([-0.0, -900.0]))
    np.testing.assert_array_equal(effect, [100.0, -900.0])
