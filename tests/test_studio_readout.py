"""Check the next-token readout against independently patched forwards."""
import math

import numpy as np
import pytest

from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.studio_readout import capture
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.delenv("NWL_MEMORY_BUDGET_MB", raising=False)
    monkeypatch.delenv("NWL_MAX_RUNTIME_PARAMETERS", raising=False)
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def demo(tmp_path):
    with TensorWorkspace(create_demo(tmp_path / "demo")) as workspace:
        yield ResearchRuntime(workspace, execution_precision="reference")


def _last(runtime, ids):
    with torch.no_grad():
        inputs = torch.tensor([ids], dtype=torch.long, device=runtime._device)
        return runtime._logits(inputs)[0, -1].to(dtype=torch.float64, device="cpu")


def test_demo_output_edit_predicts_independent_forward_and_restores_weights(demo):
    trace = capture(demo, ["the sky is ", "the sun is "])
    data = trace.options()
    candidate = data["candidates"][0]
    token = data["selected"]["token_id"]
    assert data["suggestion_goal"] == "favor_runner_up"
    assert data["choices"][0]["token"] == "b"
    assert candidate["tensor"] == trace.tensor == "head.weight"
    assert candidate["indices"][0] == token
    assert candidate["activation"] * candidate["value"] == candidate["contribution"]
    assert candidate["suggested_change_magnitude"] > 0
    ordinary = [item for item in data["candidates"] if item["priority"] != "low_spillover"]
    assert sorted(ordinary, key=lambda c: (c["side_effects"], c["suggested_change_magnitude"])) == ordinary

    param = demo._params[candidate["tensor"]]
    index = tuple(candidate["indices"])
    requested = candidate["suggested_value"]
    side_effects = 0
    with demo._temporary_sparse(param, [index], [requested]):
        for i, row in enumerate(candidate["contexts"]):
            assert row["eligible"]
            direct = _last(demo, trace.token_ids[i])
            shifted = row["logit"] + row["activation"] * (requested - candidate["value"])
            probability = math.exp(-np.logaddexp(0, row["logsumexp_other"] - shifted))
            # Independent FP32 dot products can accumulate in a different
            # order on ARM and x86. Bound the error by five baseline ULPs.
            ulp = abs(float(np.spacing(np.float32(row["logit"]))))
            assert shifted == pytest.approx(direct[token].item(), abs=max(4e-6, 5 * ulp))
            assert probability == pytest.approx(direct.softmax(-1)[token].item(), abs=1e-6)
            if i > 0:
                side_effects += (direct.argmax().item() == token) != (row["rank"] == 1)
            else:
                assert direct.argmax().item() == row["others"][0]["token_id"]
    assert candidate["side_effects"] == side_effects
    np.testing.assert_array_equal(_last(demo, trace.token_ids[0]).numpy(), trace.logits[0])
    assert demo.workspace.history() == []
    assert all(parameter.grad is None for parameter in demo.model.parameters())
    demo._assert_probe_hooks_absent()


def test_literal_token_remainder_and_stateless_selection(demo):
    trace = capture(demo, ["the sky is"])
    baseline = trace.options()
    data = trace.options(target=" blue")
    assert data["selected"]["token"] == " "
    assert data["remainder"] == "blue"
    assert trace.options(target_id=data["selected"]["token_id"])["candidates"] == data["candidates"]
    assert trace.options() == baseline
    with pytest.raises(ValueError, match="known character"):
        trace.options(target="\ud558\ub298")
    with pytest.raises(ValueError, match="Choose a token ID"):
        trace.options(target_id=0, target="a")
    candidate = data["candidates"][0]
    demo.workspace.edit(candidate["tensor"], candidate["indices"], candidate["value"] + 1, 0)
    with pytest.raises(ValueError, match="model changed"):
        trace.options()


def test_qwen_shared_weight_disables_formula_only_for_inputs_using_row(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")
    from test_model_compatibility import make_model

    path = tmp_path / "qwen2"
    make_model(path, "qwen2")
    config = transformers.Qwen2Config.from_pretrained(path)
    config.tie_word_embeddings = True
    config.save_pretrained(path)
    weights_path = path / "model.safetensors"
    weights = safetensors.load_file(weights_path)
    del weights["lm_head.weight"]
    safetensors.save_file(weights, weights_path, metadata={"format": "pt"})
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace, execution_precision="reference")
        trace = capture(runtime, ["the", "blue world"])
        data = trace.options(target="blue")
        assert data["tied"] and data["tensor"] == "model.embed_tokens.weight"
        assert data["contexts"][0]["eligible"]
        assert not data["contexts"][1]["eligible"]
        assert data["contexts"][1]["reason"] == "shared_weight_used_in_input"
        assert data["selected"]["token"] == "blue"
        candidate = data["candidates"][0]
        assert candidate["controls_requiring_replay"] == 1 and candidate["side_effects"] == 0

        row, col = index = tuple(candidate["indices"])
        param = runtime._params[candidate["tensor"]]
        proposed = candidate["suggested_value"]
        with runtime._temporary_sparse(param, [index], [proposed]):
            first = _last(runtime, trace.token_ids[0])
            second = _last(runtime, trace.token_ids[1])
        other_rows = np.arange(len(first)) != row
        np.testing.assert_array_equal(first.numpy()[other_rows], trace.logits[0][other_rows])
        assert first[row].item() - trace.logits[0][row] == pytest.approx(
            (proposed - candidate["value"]) * trace.activations[0][col], abs=1e-7
        )
        assert np.max(np.abs(second.numpy()[other_rows] - trace.logits[1][other_rows])) > 1e-5

    # Low-precision output is still observable and offers a real coordinate.
    # Its fast mathematical preview must be unavailable.
    weights = {name: tensor.to(dtype=torch.bfloat16) for name, tensor in weights.items()}
    safetensors.save_file(weights, weights_path, metadata={"format": "pt"})
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace, execution_precision="native")
        data = capture(runtime, ["the"]).options(target="blue")
        assert data["reason"] == "execution_precision_requires_replay"
        assert data["candidates"][0]["suggested_value"] is None
        assert np.isfinite(data["candidates"][0]["contribution"])


def test_descopes_output_math_if_model_has_transformed_logits(tmp_path):
    pytest.importorskip("transformers")
    from test_model_compatibility import make_model

    path = tmp_path / "gemma2"
    make_model(path, "gemma2")
    with TensorWorkspace(path) as workspace:
        trace = capture(ResearchRuntime(workspace, execution_precision="reference"), ["hello"])
        data = trace.options()
        assert len(data["choices"]) == 8
        assert data["selected"]["probability"] > 0
        assert data["candidates"] == []
        assert data["reason"] == "unsupported_output_projection"



def test_suggestions_surface_a_bounded_low_spillover_alternative(demo, monkeypatch):
    trace = capture(demo, ["the sky is ", "the sun is "])

    def choice(magnitude, probability_shift, flips=0):
        return {"suggested_value": 1.0, "side_effects": flips, "controls_requiring_replay": 0,
                "max_control_probability_shift": probability_shift, "suggested_change_magnitude": magnitude}

    def choices(*args):
        return {0: choice(1.0, 0.4), 1: choice(2.0, 0.3), 2: choice(3.8, 0.1),
                3: choice(4.1, 0.01), 4: choice(1.2, 0.0, flips=1)}

    monkeypatch.setattr(type(trace), "_suggestions", choices)
    candidates = trace.options()["candidates"]
    assert [candidate["indices"][1] for candidate in candidates] == [0, 2, 1, 3, 4]
    assert [candidate["priority"] for candidate in candidates] == [
        "small_change", "low_spillover", "alternative", "alternative", "alternative",
    ]

    single = capture(demo, ["the sky is "]).options()["candidates"]
    assert [candidate["indices"][1] for candidate in single] == [0, 1, 2, 3, 4]
    assert all(candidate["priority"] != "low_spillover" for candidate in single)

    def already_preferred(*args):
        return {0: choice(1.0, 0.1), 1: choice(2.0, 0.3), 2: choice(4.1, 0.01)}

    monkeypatch.setattr(type(trace), "_suggestions", already_preferred)
    selected = trace.options()["candidates"]
    assert selected[0]["priority"] == "small_change"
    assert all(candidate["priority"] != "low_spillover" for candidate in selected)

    def first_outside_bound(*args):
        return {0: choice(0.5, 0.1, flips=1), 1: choice(0.6, 0.04, flips=1), 2: choice(3.0, 0.3)}

    monkeypatch.setattr(type(trace), "_suggestions", first_outside_bound)
    selected = trace.options()["candidates"]
    assert [candidate["indices"][1] for candidate in selected[:3]] == [2, 0, 1]
    assert selected[0]["priority"] == "small_change"
    assert all(candidate["priority"] != "low_spillover" for candidate in selected)


def test_partial_ranking_matches_stable_sort_on_boundary_ties():
    from neural_weight_lab.studio_readout import _top_indices

    rng = np.random.default_rng(42)
    for n in (2, 8, 13, 151936):
        for values in (np.zeros(n), rng.integers(-3, 4, size=n).astype(float), rng.standard_normal(n)):
            expected = np.argsort(-values, kind="stable")
            for k in (1, 5, 6, 8):
                assert np.array_equal(_top_indices(values, k), expected[:k])
