"""Frozen hypotheses, independent interventions, and finite-sample boundaries."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from safetensors.torch import save_file

from neural_weight_lab import interpretability as ip
from neural_weight_lab import semantic_validation as sv
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.sae_adapters import import_saelens
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    return create_demo(tmp_path_factory.mktemp("semantic-model") / "demo")


@pytest.fixture
def runtime(model_path, request, monkeypatch):
    if hasattr(request, "param"):
        monkeypatch.setenv("NWL_DEVICE", request.param)
    with TensorWorkspace(model_path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        yield runtime


@pytest.fixture
def artifact(runtime, tmp_path):
    source, destination = tmp_path / "source", tmp_path / "dictionary"
    source.mkdir()
    config = {"architecture": "standard", "dtype": "float32", "d_in": 48, "d_sae": 7,
              "normalize_activations": "none", "apply_b_dec_to_input": True,
              "activation_fn_str": "relu", "activation_fn_kwargs": {},
              "model_name": "locally-generated-test-model", "hook_name": "mlp"}
    generator = torch.Generator().manual_seed(90210)
    weights = {"W_enc": torch.randn(48, 7, generator=generator) * 0.02,
               "W_dec": torch.randn(7, 48, generator=generator) * 0.08,
               "b_enc": torch.randn(7, generator=generator) * 0.1,
               "b_dec": torch.randn(48, generator=generator) * 0.3}
    weights["b_enc"][0] = 3
    (source / "cfg.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(weights, str(source / "sae_weights.safetensors"))
    import_saelens(runtime, source, destination, "mlp", "https://example.org/authored-test-sae",
                   "1" * 40, "LicenseRef-TestFixture")
    return destination, weights


def examples():
    prompts = ["welcome", "hi", "3 + 3 =", "4 + 4 =",
               "hello friend", "good day", "5 + 5 =", "6 + 6 ="]
    return [{"id": f"example-{index}", "prompt": prompt, "target": "br", "preserve_target": "rb",
             "label": int(index % 4 < 2), "split": "discovery" if index < 4 else "holdout"}
            for index, prompt in enumerate(prompts)]


def run(runtime, artifact, data=None, **kwargs):
    return sv.validate_semantic_hypothesis(runtime, artifact[0], examples() if data is None else data,
                                           feature_index=0, hypothesis="A declared greeting hypothesis", **kwargs)


def state(runtime):
    patch = runtime.workspace.patch()
    patch.pop("created_at", None)
    return {"patch": patch, "revision": runtime.revision, "history": runtime.workspace.history(),
            "values": {key: value.detach().clone() for key, value in runtime.model.state_dict().items()},
            "flags": [value.requires_grad for value in runtime.model.parameters()],
            "training": [module.training for module in runtime.model.modules()]}


def assert_restored(runtime, original):
    after = state(runtime)
    for key in ("patch", "revision", "history", "flags", "training"):
        assert after[key] == original[key]
    for key, value in original["values"].items():
        torch.testing.assert_close(after["values"][key], value, rtol=0, atol=0)
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in runtime.model.modules())


def file_hashes(directory):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.iterdir()}


def test_detection_includes_every_false_positive_and_false_negative():
    result = sv._classification([0, 2, 1, 3], [1, 1, 0, 0], 1)
    assert [result[key] for key in ("true_positive", "false_positive", "false_negative", "true_negative")] == [1] * 4
    assert result["precision"] == result["recall"] == result["specificity"] == result["balanced_accuracy"] == 0.5
    inactive = sv._classification([0, 0, 0, 0], [1, 1, 0, 0], 0)
    assert inactive["precision"] is None
    assert inactive["false_negative"] == 2
    assert inactive["true_negative"] == 2
    assert sv._calibrate([0, 0, 0, 0], [1, 1, 0, 0], None, None) == (0, 0)
    # The greatest accuracy ties at thresholds 1 and 3. The largest tie wins.
    assert sv._calibrate([1, 2, 3, 4], [0, 1, 0, 1], None, 2)[0] == 3


def test_exact_and_monte_carlo_permutation_have_explicit_valid_counting():
    result = sv._permutation([0, 1, 2, 3], [0, 0, 1, 1], 100, 7)
    # Among the six 2-of-4 labelings, only {2, 3} attains the maximum mean difference.
    assert result["observed"] == 2
    assert result["method"] == "exact"
    assert result["exceedances"] == 1 and result["partitions"] == 6
    assert result["p_value"] == pytest.approx(1 / 6)
    assert sv._permutation([0] * 4, [0, 0, 1, 1], 100, 7)["p_value"] == 1
    values, labels = list(range(20)), [0] * 10 + [1] * 10
    monte_carlo = sv._permutation(values, labels, 100, 7)
    assert monte_carlo == sv._permutation(values, labels, 100, 7)
    assert monte_carlo["method"] == "monte_carlo_plus_one"
    assert monte_carlo["p_value"] == (monte_carlo["exceedances"] + 1) / 101
    assert 0 < monte_carlo["p_value"] <= 1
    assert "exchangeable" in monte_carlo["assumption"]


@pytest.mark.parametrize("runtime", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU required")),
], indirect=True)
def test_actual_components_match_independent_source_formula_and_restore(runtime, artifact):
    before, hashes = state(runtime), file_hashes(artifact[0])
    result = run(runtime, artifact)
    json.dumps(result, allow_nan=False)
    assert result["semantic_status"] == "unverified_hypothesis"
    assert result["is_sae_holdout"] is None and result["training_overlap_ids"] is None
    assert result["training_overlap_status"] == "unknown_external_training_data"
    assert result["frozen_plan"]["artifact_files_sha256"] == hashes
    assert result["plan_sha256"] == ip._digest(result["frozen_plan"])
    assert result["holdout"]["samples"] == 4
    assert len(result["holdout"]["prompt_token_sha256"]) == 4
    assert result["holdout"]["normalized_prompt_fingerprint_scheme"] == sv.NORMALIZED_PROMPT_FINGERPRINT_SCHEME
    assert result["runtime_provenance"]["backend"] == "torch-demo"
    assert result["counterexamples"]["false_positive_ids"] == [
        row["id"] for row in result["examples"] if row["label"] == 0 and row["predicted_label"] == 1]
    assert result["counterexamples"]["false_negative_ids"] == [
        row["id"] for row in result["examples"] if row["label"] == 1 and row["predicted_label"] == 0]
    row, source = result["examples"][0], artifact[1]
    source = {name: tensor.to(runtime._device) for name, tensor in source.items()}
    position = len(runtime._encode(row["prompt"])) - 1
    for mode in ("remove", "inject"):
        def independent_hook(_module, _inputs, output):
            original = output[0, position]
            encoded = torch.relu(torch.nn.functional.linear(
                original - source["b_dec"], source["W_enc"].T, source["b_enc"]))
            coefficient = -encoded[0] if mode == "remove" else result["frozen_plan"]["injection"]
            changed = output.clone()
            changed[0, position] += coefficient * source["W_dec"][0]
            return changed

        handle = runtime.model.mlp.register_forward_hook(independent_hook)
        try:
            with torch.no_grad():
                expected = runtime._score(row["prompt"], row["target"])[0]
        finally:
            handle.remove()
        ulp = float((torch.nextafter(expected, torch.full_like(expected, float("inf"))) - expected).abs())
        assert row["interventions"][mode]["target_score"] == pytest.approx(float(expected), rel=0, abs=2 * ulp)
        assert abs(row["interventions"][mode]["target_score_change"]) > 4 * ulp
    for observed in result["examples"]:
        for channel in ("target", "preserve"):
            assert observed["interventions"]["sham"][f"{channel}_score_change"] == 0
            assert observed["interventions"]["sham"][f"{channel}_intervention"]["actual_delta_l2"] == 0
            for mode in ("remove", "inject"):
                component = observed["interventions"][mode][f"{channel}_intervention"]
                control = observed["interventions"]["random_" + mode][f"{channel}_intervention"]
                assert component["actual_delta_l2"] <= 4
                assert control["actual_delta_l2"] == pytest.approx(component["actual_delta_l2"], abs=1e-5)
    assert all(result["restoration"].values())
    assert file_hashes(artifact[0]) == hashes
    assert_restored(runtime, before)


def test_plan_is_frozen_before_holdout_and_outcomes_never_select_knobs(runtime, artifact, monkeypatch):
    original_capture, original_freeze = ip._capture_prompt, sv._freeze_plan
    frozen = []
    heldout = {row["prompt"] for row in examples() if row["split"] == "holdout"}

    def capture(*args, **kwargs):
        if args[2] in heldout:
            assert frozen, "The fixed plan must precede all holdout activations"
        return original_capture(*args, **kwargs)

    def freeze(value):
        result = original_freeze(value)
        frozen.append(result)
        return result

    monkeypatch.setattr(ip, "_capture_prompt", capture)
    monkeypatch.setattr(sv, "_freeze_plan", freeze)
    first = run(runtime, artifact)
    swapped = [{**row, "label": 1 - row["label"] if row["split"] == "holdout" else row["label"]}
               for row in examples()]
    frozen.clear()
    second = run(runtime, artifact, swapped)
    assert first["discovery"] == second["discovery"]
    for key in ("feature_index", "threshold", "injection", "control_direction_sha256"):
        assert first["frozen_plan"][key] == second["frozen_plan"][key]
    assert first["association_permutation"]["observed"] == -second["association_permutation"]["observed"]


@pytest.mark.parametrize("key,value", [
    ("feature_index", True), ("feature_index", -1), ("hypothesis", " "),
    ("threshold", float("nan")), ("injection", float("inf")), ("injection", -1),
    ("max_delta_l2", 0), ("max_delta_l2", float("inf")),
    ("permutation_samples", 99), ("permutation_samples", True), ("seed", -1),
])
def test_request_knobs_reject_invalid_or_nonfinite_values(key, value):
    kwargs = {"examples": examples(), "feature_index": 0, "hypothesis": "Authored hypothesis", key: value}
    with pytest.raises(ValueError):
        sv.validate_semantic_inputs(**kwargs)


@pytest.mark.parametrize("mutation", [
    lambda rows: rows.pop(),
    lambda rows: rows[0].update(label=True),
    lambda rows: rows[0].update(label=0),
    lambda rows: rows[0].update(split=[]),
    lambda rows: rows[0].update(extra="undeclared"),
    lambda rows: rows[0].update(prompt=" HI  "),
    lambda rows: rows[0].update(id="example-1"),
    lambda rows: rows[0].update(preserve_target=rows[0]["target"]),
])
def test_balanced_frozen_data_contract(mutation):
    data = examples()
    mutation(data)
    with pytest.raises(ValueError):
        sv.validate_semantic_inputs(data, 0, "Authored hypothesis")


def test_actual_token_aliases_and_context_limits_fail_before_measurement(runtime, artifact, monkeypatch):
    def unexpected_capture(*args, **kwargs):
        raise AssertionError("Invalid runtime inputs must fail before any feature observation")

    monkeypatch.setattr(ip, "_capture_prompt", unexpected_capture)
    data = examples()
    data[0]["prompt"], data[1]["prompt"] = "é", "ø"
    with pytest.raises(ValueError, match="tokenized prompts"):
        run(runtime, artifact, data)
    data = examples()
    data[0]["target"], data[0]["preserve_target"] = "é", "ø"
    with pytest.raises(ValueError, match="token aliases"):
        run(runtime, artifact, data)
    data = examples()
    data[0]["target"] = "b" * 513
    with pytest.raises(ValueError, match="context limit"):
        run(runtime, artifact, data)


def test_known_training_overlap_is_rejected_and_unknown_is_not_invented(runtime, tmp_path):
    data = examples()
    directory = tmp_path / "trained"
    train = [{"prompt": row["prompt"], "target": "b"} for row in data[4:6]]
    fitting_holdout = [{"prompt": row["prompt"], "target": "b"} for row in data[:2]]
    ip.train_sae(runtime, "mlp", train, fitting_holdout, directory, n_features=4, steps=2)
    before = state(runtime)
    with pytest.raises(ValueError, match="overlaps known SAE training"):
        run(runtime, (directory, None), data)
    # Reassign complete splits: the new semantic holdout was excluded from SAE fitting.
    swapped = [{**row, "split": "discovery" if row["split"] == "holdout" else "holdout"} for row in data]
    result = run(runtime, (directory, None), swapped, injection=0, max_delta_l2=1000)
    assert result["is_sae_holdout"] is True
    assert result["training_overlap_ids"] == []
    assert "no-ops" in " ".join(result["warnings"])
    assert_restored(runtime, before)


def test_failure_and_cancellation_restore_all_model_values_and_hooks(runtime, artifact, monkeypatch):
    before = state(runtime)
    with pytest.raises(ValueError, match="realized L2 limit"):
        run(runtime, artifact, max_delta_l2=1e-8)
    assert_restored(runtime, before)

    def cancel_inside_hook():
        if runtime.model.mlp._forward_hooks:
            raise RuntimeError("cancelled with active temporary hook")

    with pytest.raises(RuntimeError, match="active temporary hook"):
        run(runtime, artifact, cancel=cancel_inside_hook)
    assert_restored(runtime, before)
    original_permutation = sv._permutation

    def cancel_in_permutation(*args):
        def cancelled():
            raise RuntimeError("cancelled during conditional permutations")
        return original_permutation(*args[:-1], cancel=cancelled)

    monkeypatch.setattr(sv, "_permutation", cancel_in_permutation)
    with pytest.raises(RuntimeError, match="conditional permutations"):
        run(runtime, artifact)
    assert_restored(runtime, before)


def test_existing_hook_and_training_mode_are_not_silently_changed(runtime, artifact):
    handle = runtime.model.mlp.register_forward_hook(lambda *_: None)
    try:
        with pytest.raises(ValueError, match="existing activation hooks"):
            run(runtime, artifact)
        assert handle.id in runtime.model.mlp._forward_hooks
    finally:
        handle.remove()
    runtime.model.mlp.train()
    try:
        with pytest.raises(ValueError, match="evaluation model"):
            run(runtime, artifact)
        assert runtime.model.mlp.training is True
    finally:
        runtime.model.mlp.eval()
    global_handle = torch.nn.modules.module.register_module_forward_hook(lambda *_: None)
    try:
        with pytest.raises(ValueError, match="existing activation hooks"):
            run(runtime, artifact)
        assert global_handle.id in torch.nn.modules.module._global_forward_hooks
    finally:
        global_handle.remove()


def test_known_demo_preservation_training_overlap_is_reported(runtime, artifact):
    data = examples()
    data[4].update(prompt="hello", preserve_target=" world")
    result = run(runtime, artifact, data)
    assert result["known_demo_training_overlap"] == []
    assert result["known_demo_preservation_training_overlap"] == ["example-4"]
    assert "prompt/preservation" in " ".join(result["warnings"])


def test_nonfinite_score_or_changed_artifact_cannot_complete(runtime, artifact, monkeypatch):
    before = state(runtime)
    with monkeypatch.context() as patch:
        patch.setattr(ip, "_score", lambda *_: float("nan"))
        with pytest.raises(ValueError, match="scores must be finite"):
            run(runtime, artifact)
    assert_restored(runtime, before)
    manifest = artifact[0] / "source_cfg.json"
    original = manifest.read_bytes()
    freeze = sv._freeze_plan

    def changed_file(value):
        result = freeze(value)
        manifest.write_bytes(original + b" ")
        return result

    monkeypatch.setattr(sv, "_freeze_plan", changed_file)
    try:
        with pytest.raises(ValueError, match="artifact changed during"):
            run(runtime, artifact)
    finally:
        manifest.write_bytes(original)
    assert_restored(runtime, before)


def test_serialized_plan_owns_its_inputs_and_finite_differences_do_not_overflow():
    original = {"rows": [{"label": 1}]}
    frozen, digest = sv._freeze_plan(original)
    snapshot = copy.deepcopy(frozen)
    original["rows"][0]["label"] = 0
    assert frozen == snapshot and digest == ip._digest(snapshot)
    with pytest.raises(ValueError, match="changes must be finite"):
        sv._difference(1e308, -1e308)
    assert np.isfinite(sv._difference(-1e308, -1e308))


def reference_script(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("semantic_reference_test", directory / "validate_semantic_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_public_study_selection_uses_discovery_accuracy_and_declared_tie_break(monkeypatch):
    module = reference_script(monkeypatch)
    matrix = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 2., 4.], [1., 3., 6.]])
    selection = module.select_discovery_feature(matrix, [0, 0, 1, 1], [0, 1, 2])
    # Both features 1 and 2 classify discovery perfectly; the smaller ID wins.
    assert selection["selected"]["feature_index"] == 1
    assert selection["selected"]["balanced_accuracy"] == 1
    assert selection["selected"]["threshold"] == 0
    assert selection["selected"]["injection"] == 2.75
    assert len(selection["all_candidates"]) == 3
    protocol = module.predeclared_protocol()
    assert len(protocol["examples"]) == 32
    assert protocol["candidate_feature_indices"] == list(range(1024))
    assert protocol["max_delta_l2"] == 4
    sv.validate_semantic_inputs(protocol["examples"], 0, protocol["hypothesis"])


@pytest.mark.parametrize("relative", ["gpt2/summary.json", "external-sae/nested/summary.json"])
def test_public_study_cannot_publish_inside_pinned_sources(tmp_path, monkeypatch, capsys, relative):
    module = reference_script(monkeypatch)
    cache = tmp_path / "cache"
    monkeypatch.setattr(sys, "argv", ["study", "--cache-dir", str(cache), "--output", str(cache / relative)])
    with pytest.raises(SystemExit) as caught:
        module.main()
    assert caught.value.code == 2
    assert "separate" in capsys.readouterr().err
    assert not cache.exists()


def test_public_study_freezes_inputs_before_measurement_and_rejects_changed_code(tmp_path, monkeypatch):
    module = reference_script(monkeypatch)
    checkout, cache, output = tmp_path / "checkout", tmp_path / "cache", tmp_path / "summary.json"
    checkout.mkdir()
    source = checkout / "implementation.py"
    source.write_text("frozen implementation", encoding="utf-8")
    monkeypatch.setattr(module, "ROOT", checkout)
    monkeypatch.setattr(module, "IMPLEMENTATION_FILES", ("implementation.py",))
    monkeypatch.setattr(module.reference, "prepare_inputs", lambda *args: {"fixture": "no model execution"})
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _: "fixture")
    monkeypatch.setattr(module.os, "environ", module.os.environ.copy())
    monkeypatch.setattr(sys, "argv", ["study", "--cache-dir", str(cache), "--output", str(output)])

    def measurement(*_):
        frozen = json.loads((tmp_path / "summary-predeclared.json").read_text(encoding="utf-8"))
        assert frozen["protocol"] == module.predeclared_protocol()
        assert frozen["implementation_files_sha256"]["implementation.py"] == hashlib.sha256(source.read_bytes()).hexdigest()
        source.write_text("changed implementation", encoding="utf-8")
        return {"offline_test_only": True}

    monkeypatch.setattr(module, "run_measurement", measurement)
    assert module.main() == 1
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["status"] == "blocked"
    assert "fixed-code" in result["error"]["message"]
