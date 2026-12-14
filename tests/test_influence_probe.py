"""Cross-check sparse interventions and their restoration against the runtime."""
import hashlib
import json

import pytest

from neural_weight_lab.influence_probe import probe
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")

EXAMPLES = [
    {"prompt": "hello", "target": " world", "group": "greeting", "split": "discover"},
    {"prompt": "1 + 1 = ", "target": "2", "group": "math", "split": "control"},
]
COORDINATES = [
    {"tensor": "head.weight", "indices": [5, 1]},
    {"tensor": "head.bias", "indices": [5]},
]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return create_demo(tmp_path_factory.mktemp("influence-probe") / "model")


@pytest.fixture
def runtime(demo):
    with TensorWorkspace(demo) as workspace:
        lab = ResearchRuntime(workspace)
        lab._ensure_model()
        yield lab


def test_probe_matches_runtime_and_measures_pair_interaction(runtime, monkeypatch):
    expected = runtime.evaluate(EXAMPLES)
    model = runtime.model
    checkpoint_path = runtime.directory / "model.safetensors"
    source = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    history = runtime.workspace.history()
    progress = []

    def forbid_full_clone(*_args):
        raise AssertionError("Probe must use sparse edits")

    monkeypatch.setattr(runtime, "_temporary", forbid_full_clone)
    monkeypatch.setattr(runtime, "_gradient", forbid_full_clone)
    result = probe(runtime, EXAMPLES, COORDINATES, generation_tokens=3,
                   progress=lambda done, total: progress.append((done, total)))
    json.dumps(result, allow_nan=False)
    assert progress == [(done, 7) for done in range(1, 8)]
    assert result["method"]["forward_pass_upper_bound"] == 48
    for example, original, baseline in zip(EXAMPLES, expected["examples"], result["baseline"]):
        assert baseline["score"] == pytest.approx(original["score"], abs=2e-6)
        assert baseline["completion"] == runtime.predict(example["prompt"], 3)["completion"]
        assert baseline["target_id"] == runtime._encode(example["target"])[0]

    first, second = result["weights"]
    assert first["connection"] == second["connection"] == {"role": "output", "token_id": 5, "token": " "}
    assert first["zero"]["values"] == [0.0]
    assert first["plus"]["values"][0] > first["value"] > first["minus"]["values"][0]
    assert first["plus"]["deltas"][0] == first["plus"]["values"][0] - first["value"]
    joint = result["pairs"][0]
    assert joint["members"] == [0, 1]
    for i, (edit, comparison, observation) in enumerate(zip(first["zero"]["observations"],
                                                              second["zero"]["observations"],
                                                              joint["zero"]["observations"])):
        assert 0 <= edit["tv"] <= 1
        assert edit["delta"] == edit["score"] - result["baseline"][i]["score"]
        assert joint["interaction"][i] == pytest.approx(observation["delta"] - edit["delta"] - comparison["delta"])
        for detail in edit["token_changes"]:
            assert detail["delta"] == pytest.approx(detail["after"] - detail["before"], abs=1e-8)
    assert result["pairs"][0]["interaction"][0] != pytest.approx(0)
    assert all(torch.equal(param, before[name]) for name, param in model.named_parameters())
    assert all(param.grad is None for param in model.parameters())
    assert hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() == source
    assert runtime.workspace.history() == history
    assert runtime.revision == 0


@pytest.mark.parametrize("interrupt", [RuntimeError, InterruptedError])
def test_probe_restores_coordinate_when_forward_is_interrupted(runtime, monkeypatch, interrupt):
    original_forward = runtime._logits
    weight = runtime.model.head.weight
    original = weight.detach().clone()
    assert original[5, 1] != 0
    interrupted_inside_probe = False

    def forward(ids):
        nonlocal interrupted_inside_probe
        if weight[5, 1] == 0:
            interrupted_inside_probe = True
            if interrupt is RuntimeError:
                raise interrupt("forced outage")
        return original_forward(ids)

    def cancel():
        if interrupt is InterruptedError and interrupted_inside_probe:
            raise interrupt("forced outage")

    monkeypatch.setattr(runtime, "_logits", forward)
    with pytest.raises(interrupt, match="forced outage"):
        probe(runtime, EXAMPLES, COORDINATES, cancel_check=cancel)
    assert interrupted_inside_probe
    assert torch.equal(weight, original)
    assert runtime.revision == 0


def test_probe_noop_and_limits(runtime):
    example = {"prompt": "hello", "target": " world"}
    name = "embed.weight"
    coord = {"tensor": name, "indices": [0, 0]}
    runtime.workspace.edit(name, coord["indices"], 0.0, expected_revision=0)
    result = probe(runtime, [example], [coord])
    row = result["weights"][0]
    assert row["connection"] == {"role": "input", "token_id": 0, "token": "<pad>"}
    assert row["zero"]["changed"] is False
    assert row["zero"]["observations"][0]["tv"] == 0.0
    assert row["plus"]["values"][0] > 0.0 > row["minus"]["values"][0]
    assert result["pairs"] == []
    assert runtime.revision == 1
    with pytest.raises(ValueError, match="only once"):
        probe(runtime, [example], [coord, coord])
    with pytest.raises(ValueError, match="at most 1"):
        probe(runtime, [example], [coord], fraction=float("nan"))
    with pytest.raises(ValueError, match="forward-pass budget"):
        probe(runtime, [example] * 64, COORDINATES + [coord], generation_tokens=16)


@pytest.mark.parametrize(("family", "tensor", "role"), [
    ("llama", "lm_head.weight", "output"),
    ("gpt2", "transformer.wte.weight", "tied"),
])
def test_native_suffix_logits_match_full_logits_and_find_embedding_connection(
        tmp_path, monkeypatch, family, tensor, role):
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    from test_model_compatibility import make_model

    path = tmp_path / family
    make_model(path, family)
    example = {"prompt": "hello world three", "target": "blue red"}
    with TensorWorkspace(path) as workspace:
        lab = ResearchRuntime(workspace)
        expected = lab.evaluate([example])["mean_score"]
        greedy = lab.predict(example["prompt"], 2)["completion"]
        parameter = lab._executable_parameter(tensor, gradient_limit=False)
        index = (5, 3)
        original = parameter[index].item()
        with lab._temporary_sparse(parameter, [index], [0.0]):
            expected_zero = lab.evaluate([example])["mean_score"]
        assert original != 0

        def forbidden(_):
            pytest.fail("This native decoder can project only the needed token positions")

        monkeypatch.setattr(lab, "_logits", forbidden)
        result = probe(lab, [example], [{"tensor": tensor, "indices": list(index)}], generation_tokens=2)
        assert result["baseline"][0]["score"] == pytest.approx(expected, abs=2e-6)
        assert result["baseline"][0]["completion"] == greedy
        measured = result["weights"][0]
        assert measured["zero"]["observations"][0]["score"] == pytest.approx(expected_zero, abs=2e-6)
        assert measured["connection"] == {"role": role, "token_id": 5, "token": "blue"}
        assert parameter[index].item() == original
