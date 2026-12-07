"""Proof boundaries and exact arithmetic, including exhaustive small boxes."""
from fractions import Fraction
from itertools import product
import json

import numpy as np
import pytest

from neural_weight_lab.certificates import certify_affine_box, certify_frozen_head
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace


def test_exact_affine_margin_matches_exhaustive_box_vertices():
    weights = [[2.0, -0.125], [0.0, 0.5], [-1.0, 0.0]]
    bias, hidden = [0.125, 0.0, -0.5], [0.5, -0.25]
    coordinates = [[0, 0], [0, 1], [1, 0], [2, 1]]
    epsilon = 0.125
    result = certify_affine_box(weights, bias, hidden, coordinates, epsilon)
    assert result["certified"] is True
    selected = result["winner"]
    observed_minima = {i: None for i in range(len(weights)) if i != selected}
    for signs in product([-1, 1], repeat=len(coordinates)):
        edited = [[Fraction.from_float(float(value)) for value in row] for row in weights]
        for (row, column), sign in zip(coordinates, signs):
            edited[row][column] += sign * Fraction.from_float(epsilon)
        logits = [Fraction.from_float(float(offset)) + sum(value * Fraction.from_float(h) for value, h in zip(row, hidden))
                  for row, offset in zip(edited, bias)]
        for competitor in observed_minima:
            margin = logits[selected] - logits[competitor]
            previous = observed_minima[competitor]
            observed_minima[competitor] = margin if previous is None else min(previous, margin)
    for bound in result["margin_bounds"]:
        assert Fraction(bound["lower_bound_exact"]) == observed_minima[bound["competitor"]]
    json.dumps(result, allow_nan=False)


def test_exact_zero_margin_is_unknown_and_large_floats_do_not_drive_proof():
    tied = certify_affine_box([[1.0], [0.0]], [0.0, 0.0], [1.0], [[0, 0], [1, 0]], epsilon=0.5)
    assert tied["status"] == "unknown"
    assert Fraction(tied["minimum_margin_exact"]) == 0
    # The product exceeds float64; exact rational arithmetic remains valid.
    huge = certify_affine_box([[1e300], [0.0]], [0.0, 0.0], [1e300], [[1, 0]], epsilon=0)
    assert huge["certified"] is True
    assert huge["minimum_margin_approx"] is None
    assert Fraction(huge["minimum_margin_exact"]) > 0
    json.dumps(huge, allow_nan=False)


def test_proof_uses_exact_binary_float_values_and_requested_winner():
    result = certify_affine_box([[0.1], [0.0]], [0.0, 0.0], [1.0], [[0, 0]], epsilon=0)
    assert Fraction(result["minimum_margin_exact"]) == Fraction.from_float(0.1)
    assert Fraction(result["minimum_margin_exact"]) != Fraction(1, 10)
    wrong_winner = certify_affine_box([[1.0], [0.0]], [0.0, 0.0], [1.0], [[0, 0]], epsilon=0, winner=1)
    assert wrong_winner["status"] == "unknown"
    assert wrong_winner["exact_affine_winner"] == 0


def test_affine_input_validation_and_cancel():
    common = ([[1.0], [0.0]], [0.0, 0.0], [1.0])
    for coordinates, epsilon, match in (([[0, 0], [0, 0]], 0.1, "unique"),
                                        ([[2, 0]], 0.1, "out of range"),
                                        ([[True, 0]], 0.1, "integer"),
                                        ([[0, 0]], float("inf"), "epsilon")):
        with pytest.raises(ValueError, match=match):
            certify_affine_box(*common, coordinates, epsilon)
    with pytest.raises(ValueError, match="finite"):
        certify_affine_box([[float("nan")], [0.0]], [0.0, 0.0], [1.0], [[0, 0]])
    with pytest.raises(ValueError, match="limited"):
        certify_affine_box(np.zeros((1025, 1)), np.zeros(1025), [1.0], [[0, 0]])

    def cancel():
        raise RuntimeError("cancelled certificate")

    with pytest.raises(RuntimeError, match="cancelled"):
        certify_affine_box(*common, [[0, 0]], cancel_check=cancel)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    pytest.importorskip("torch")
    return create_demo(tmp_path_factory.mktemp("certificate-demo") / "model")


@pytest.fixture
def runtime(demo):
    workspace = TensorWorkspace(demo)
    try:
        yield ResearchRuntime(workspace)
    finally:
        workspace.close()


def test_certificate_attaches_only_to_frozen_observed_demo_head(runtime):
    result = certify_frozen_head(runtime, "hello", [[0, 0]], epsilon=1e-6)
    assert result["status"] == "certified"
    assert result["scope"] == "exact_real_affine_top1_with_frozen_activation"
    assert result["baseline_agrees_with_float_execution"] is True
    assert result["token"] == " "
    assert result["revision"] == 0
    assert len(result["affine_circuit_sha256"]) == 64
    assert len(result["frozen_activation_exact"]) == runtime.model.head.in_features
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in runtime.model.modules())
    assert runtime.workspace.summary()["edits"] == 0
    json.dumps(result, allow_nan=False)


def test_certificate_rejects_existing_hooks_tied_storage_or_nonterminal_output(runtime, monkeypatch):
    torch = pytest.importorskip("torch")
    runtime._ensure_model()
    handle = runtime.model.mlp.register_forward_hook(lambda _m, _i, o: o)
    try:
        with pytest.raises(ValueError, match="existing forward hooks"):
            certify_frozen_head(runtime, "hello", [[0, 0]])
    finally:
        handle.remove()
    runtime.model.register_parameter("shared", torch.nn.Parameter(runtime.model.head.weight.data))
    with pytest.raises(ValueError, match="shares storage"):
        certify_frozen_head(runtime, "hello", [[0, 0]])
    del runtime.model.shared
    original_logits = runtime._logits
    monkeypatch.setattr(runtime, "_logits", lambda ids: original_logits(ids) + 1)
    with pytest.raises(ValueError, match="not a single terminal"):
        certify_frozen_head(runtime, "hello", [[0, 0]])
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in runtime.model.modules())


def test_certificate_cleans_hooks_when_forward_fails(runtime, monkeypatch):
    runtime._ensure_model()

    def fail(_ids):
        raise RuntimeError("forward failed")

    monkeypatch.setattr(runtime, "_logits", fail)
    with pytest.raises(RuntimeError, match="forward failed"):
        certify_frozen_head(runtime, "hello", [[0, 0]])
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in runtime.model.modules())
