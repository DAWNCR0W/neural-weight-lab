"""Check bounded saliency against independently materialized reference gradients."""
import math

import pytest

import neural_weight_lab.influence_discovery as discovery
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    with TensorWorkspace(create_demo(tmp_path / "demo")) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        yield runtime


def _expected(runtime, examples, names, count):
    reference = {}
    parameters = [runtime._params[name] for name in names]
    for example_index, example in enumerate(examples):
        score, _ = runtime._score(example["prompt"], example["target"])
        gradients = torch.autograd.grad(score, parameters)
        for name, parameter, gradient in zip(names, parameters, gradients):
            weight_times_gradient = (parameter.detach() * gradient).abs()
            for row, row_scores in enumerate(weight_times_gradient.tolist()):
                for col, value in enumerate(row_scores):
                    key = name, (row, col)
                    previous = reference.get(key, (0, 0))
                    if value > previous[0]:
                        reference[key] = (value, example_index)
    return sorted(reference.items(), key=lambda item: (-item[1][0], item[0]))[:count]


def _compare(report, reference):
    assert len(report["candidates"]) == len(reference)
    for measured, (key, expected) in zip(report["candidates"], reference):
        assert (measured["tensor"], tuple(measured["indices"])) == key
        assert measured["score"] == pytest.approx(expected[0], rel=5e-3, abs=1e-7)
        assert measured["example_index"] == expected[1]


def test_discovery_matches_full_reference_and_preserves_buffers(demo, monkeypatch):
    examples = [{"prompt": "hello", "target": " blue"}, {"prompt": "the sky is", "target": " green"}]
    reference = _expected(demo, examples, ["mlp.weight", "head.weight"], 10)
    monkeypatch.setattr(discovery, "_CHUNK_ELEMENTS", 143)
    revision = demo.revision
    parameter = demo.model.head.weight
    parameter.grad = torch.ones_like(parameter)
    grad = parameter.grad
    demo.model.mlp.weight.requires_grad_(False)
    snapshots = [(p, p.detach().clone(), p.requires_grad) for p in demo.model.parameters()]
    events = []
    report = discovery.discover(demo, examples, top_k=10, progress=lambda done, total: events.append((done, total)))
    _compare(report, reference)
    coverage = report["coverage"]
    assert coverage["eligible_tensors"] == coverage["observed_tensors"] == 2
    assert coverage["observed_coordinates"] == 10_992
    assert coverage["observed_coordinate_examples"] == 21_984
    assert coverage["skipped_reasons"]["outside_projection_scope"] == 3
    assert events == [(0, 4), (4, 4)]
    assert parameter.grad is grad and torch.count_nonzero(grad) == grad.numel()
    assert demo.revision == revision and demo.workspace.history() == []
    assert all(p.requires_grad == flag and torch.equal(p, value) for p, value, flag in snapshots)
    assert all(not m._forward_hooks for m in demo.model.modules())


def test_discovery_propagates_cancellation_after_restoring_flags(demo):
    class Stop(Exception):
        pass

    flags = [value.requires_grad for value in demo.model.parameters()]
    checks = 0

    def stop():
        nonlocal checks
        checks += 1
        if checks == 3:
            raise Stop

    with pytest.raises(Stop):
        discovery.discover(demo, [{"prompt": "hello", "target": " blue"}], cancel_check=stop)
    assert [value.requires_grad for value in demo.model.parameters()] == flags
    assert all(not module._forward_hooks for module in demo.model.modules())
    assert math.isfinite(demo.evaluate([{"prompt": "hello", "target": " blue"}])["mean_score"])


def test_native_transposed_projection_and_tied_head_are_handled(tmp_path, monkeypatch):
    from test_model_compatibility import make_model

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    path = tmp_path / "gpt2"
    make_model(path, "gpt2")
    examples = [{"prompt": "hello", "target": "blue"}, {"prompt": "green", "target": "red"}]
    tensor = "transformer.h.0.attn.c_attn.weight"
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        reference = _expected(runtime, examples, [tensor], 20)
        report = discovery.discover(runtime, examples, scope=tensor, top_k=20)
        _compare(report, reference)
        assert report["coverage"]["skipped_reasons"]["shared_parameter"] == 1
        assert report["coverage"]["eligible_tensors"] == report["coverage"]["observed_tensors"] == 1
        assert report["modules"][0]["layer"] == 0
        assert report["layers"][0]["score"] == pytest.approx(report["modules"][0]["score"])
        assert report["layers"][0]["strongest_tensor"] == tensor
        assert report["coverage"]["observed_coordinates"] == 16 * 48
        with pytest.raises(ValueError, match="independent native"):
            discovery.discover(runtime, examples, scope="transformer.wte.weight")


def test_bfloat16_native_attention_reports_grouped_head(tmp_path, monkeypatch):
    from test_model_compatibility import make_model

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    path = tmp_path / "qwen2"
    make_model(path, "qwen2")
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        runtime.model.to(dtype=torch.bfloat16)
        report = discovery.discover(runtime, [{"prompt": "hello", "target": "world"}],
                                    scope="model.layers.0.self_attn")
        assert report["coverage"]["eligible_tensors"] == 4
        assert len(report["modules"]) == 4
        assert all(0 <= module["attention_head"]["index"] < 2 for module in report["modules"])
        mlp = discovery.discover(runtime, [{"prompt": "hello", "target": "world"}], scope="model.layers.0.mlp")
        axes = {row["tensor"].split(".")[-2]: row["mlp_neuron"]["axis"] for row in mlp["modules"]}
        assert axes == {"down_proj": "input", "gate_proj": "output", "up_proj": "output"}
        assert len(report["candidates"]) == 6
        assert all(math.isfinite(row["score"]) and row["score"] > 0 for row in report["candidates"])
