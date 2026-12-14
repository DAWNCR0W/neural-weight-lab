"""Check direct attenuation against real checkpoint forwards."""
from __future__ import annotations

from contextlib import nullcontext

import pytest

from neural_weight_lab import atlas_dose
from neural_weight_lab.atlas_gradient import layout
from neural_weight_lab.influence_probe import probe
from neural_weight_lab.prompting import _token_hash
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")

EXAMPLES = [
    {"prompt": "3 + 3 = ", "target": "6", "group": "arithmetic"},
    {"prompt": "hello ", "target": "world", "group": "greetings"},
]
COORDINATES = [
    {"tensor": "head.weight", "indices": [16, 1]},
    {"tensor": "head.weight", "indices": [16, 2]},
]


class Scan:
    mode = "hybrid"
    id = "test"
    completed = [0, 1]
    examples = EXAMPLES

    def __init__(self, runtime):
        self.tensors, _ = layout(runtime)
        next(t for t in self.tensors if t["tensor"] == "head.weight")["aliases"] = ["output.weight"]
        self.plan = {"token_manifest": [{"input_ids": runtime._encode(row["prompt"]),
                                         "target_token_sha256": _token_hash(runtime._encode(row["target"]))}
                                        for row in self.examples]}

    def reader(self, _index):
        return nullcontext(self)

    @staticmethod
    def score_source(_index, _tensor, indices):
        return "linear" if indices[-1] == 1 else "analytic"

    @staticmethod
    def value(_tensor, indices):
        return -0.25 if indices[-1] == 1 else 0.5


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    with TensorWorkspace(create_demo(tmp_path / "demo")) as workspace:
        model = ResearchRuntime(workspace)
        model._ensure_model()
        yield model


def test_multi_dose_and_pairs_match_probe_and_restore(runtime):
    # Include one representationally unchanged dose. A linked alias still
    # reports the underlying stored tensor and never edits the checkpoint.
    scan = Scan(runtime)
    chosen = [{**COORDINATES[0], "tensor": "output.weight"}, COORDINATES[1]]
    saved = runtime.model.head.weight.detach().clone()
    answer = atlas_dose.measure_dose(runtime, scan, chosen, [1, 0], [1e-13, 0.5, 1], True)
    reference = probe(runtime, EXAMPLES[::-1], COORDINATES, pairs=1)
    assert [item["example_index"] for item in answer["examples"]] == [1, 0]
    assert answer["examples"][0]["baseline"]["score"] == pytest.approx(reference["baseline"][0]["score"], abs=1e-6)
    assert answer["method"]["forward_pass_upper_bound"] == 16
    assert answer["method"]["actual_forwards"] == 12
    assert answer["pairs"][0]["members"] == [0, 1]
    assert answer["pairs"][0]["observations"][1]["interaction"] == pytest.approx(
        reference["pairs"][0]["interaction"][1], abs=2e-6
    )
    for slot, weight in enumerate(answer["weights"]):
        assert weight["tensor"] == "head.weight"
        for row, curve in enumerate(weight["curves"]):
            small, half, zero = curve["points"]
            assert not small["changed"]
            assert small["delta"] == 0 and small["tested_value"] == weight["value"]
            assert half["tested_value"] == pytest.approx(weight["value"] * 0.5)
            assert zero["tested_value"] == 0 and zero["effective_fraction"] == 1
            observed = reference["weights"][slot]["zero"]["observations"][row]
            assert zero["delta"] == pytest.approx(observed["delta"], abs=1e-6)
            assert zero["tv"] == pytest.approx(observed["tv"], abs=1e-7)
            assert zero["token_changes"] == observed["token_changes"]
            if slot == 0:
                assert half["local_linear_delta"] == pytest.approx(-0.125)
            else:
                assert curve["atlas_method"] == "analytic"
                assert half["local_linear_delta"] is None
        assert len(weight["summary"]["behaviors"]) == 2
    assert torch.equal(runtime.model.head.weight, saved)
    assert runtime.revision == 0 and not runtime.workspace.summary()["edits"]


def test_cancel_inside_sparse_edit_restores_values_and_rng(runtime, monkeypatch):
    scan = Scan(runtime)
    parameter = runtime.model.head.weight
    index = tuple(COORDINATES[0]["indices"])
    value = parameter[index].item()
    state = torch.random.get_rng_state()
    measured = atlas_dose._observe

    class Cancelled(Exception):
        pass

    def cancel(*args, **kwargs):
        if parameter[index].item() != value:
            torch.rand(1)
            raise Cancelled
        return measured(*args, **kwargs)

    monkeypatch.setattr(atlas_dose, "_observe", cancel)
    with pytest.raises(Cancelled):
        atlas_dose.measure_dose(runtime, scan, COORDINATES, [0], [0.5, 1])
    assert parameter[index].item() == value
    assert torch.equal(torch.random.get_rng_state(), state)


def test_direction_change_detection_spans_neutral_samples():
    points = [{"fraction": f, "delta": d} for f, d in
              [(0.1, -.09), (0.5, .009), (0.8, .2), (1, -.4)]]
    row = atlas_dose._summarize_curve(points, .01)
    assert [(span["start_fraction"], span["end_fraction"]) for span in row["reversals"]] == [
        (.1, .8), (.8, 1)
    ]
    assert row["largest_step"]["delta"] == pytest.approx(-.6)
    assert row["peak"] == {"fraction": 1, "delta": -.4}


def test_invalid_selection_never_measures(runtime, monkeypatch):
    scan = Scan(runtime)

    def unexpected(*_args):
        pytest.fail("Validation should fail before forwarding the model")

    monkeypatch.setattr(atlas_dose, "_observe", unexpected)
    for fractions in ([0, 1], [0.5], [1, 0.5], [0.5, 0.5, 1], [True], [float("nan"), 1]):
        with pytest.raises(ValueError, match="fractions"):
            atlas_dose.measure_dose(runtime, scan, COORDINATES, [0], fractions)
    with pytest.raises(ValueError, match="completed"):
        atlas_dose.measure_dose(runtime, scan, COORDINATES, [0, 0], [1])
    duplicate = [COORDINATES[0], {**COORDINATES[0], "tensor": "output.weight"}]
    with pytest.raises(ValueError, match="only once"):
        atlas_dose.measure_dose(runtime, scan, duplicate, [0], [1])
    scan.plan["token_manifest"][0]["target_token_sha256"] = "incorrect"
    with pytest.raises(ValueError, match="tokenizer"):
        atlas_dose.measure_dose(runtime, scan, COORDINATES, [0], [1])



def test_reference_reduction_preserves_tiny_log_probability_changes(runtime):
    def observe(value):
        def forward(*_):
            return torch.tensor([[0., value]], dtype=torch.float32)
        result, _ = atlas_dose._observe(runtime, forward, torch, [1], [0], 0, None, precise_score=True)
        return result["score"]

    assert observe(-19.) - observe(-20.) == pytest.approx(-3.54164274e-9, abs=1e-15)
