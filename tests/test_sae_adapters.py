"""Independent SAELens formula checks and imported-artifact boundaries."""
import hashlib
import json

import pytest
from safetensors.torch import load_file, save_file

from neural_weight_lab import interpretability as ip
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.sae_adapters import import_saelens
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    return create_demo(tmp_path_factory.mktemp("external-sae-model") / "demo")


@pytest.fixture
def runtime(model_path):
    with TensorWorkspace(model_path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        yield runtime


def source_fixture(path, *, centered=True, features=7):
    path.mkdir()
    width = 48
    config = {"architecture": "standard", "dtype": "float32", "d_in": width, "d_sae": features,
              "normalize_activations": "none", "apply_b_dec_to_input": centered,
              "activation_fn_str": "relu", "activation_fn_kwargs": {},
              "model_name": "locally-generated-test-model", "hook_name": "mlp"}
    generator = torch.Generator().manual_seed(90210)
    weights = {"W_enc": torch.randn(width, features, generator=generator) * 0.02,
               "W_dec": torch.randn(features, width, generator=generator) * 0.08,
               "b_enc": torch.randn(features, generator=generator) * 0.1,
               "b_dec": torch.randn(width, generator=generator) * 0.3}
    weights["b_enc"][0] = 3
    (path / "cfg.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(weights, str(path / "sae_weights.safetensors"))
    return config, weights


def import_fixture(runtime, source, destination, **kwargs):
    return import_saelens(runtime, source, destination, "mlp", "https://example.org/locally-generated-sae",
                          "1" * 40, "LicenseRef-TestFixture", **kwargs)


def source_hashes(path):
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in path.iterdir()}


def model_state(runtime):
    patch = runtime.workspace.patch()
    patch.pop("created_at", None)
    return {"patch": patch, "revision": runtime.revision, "history": runtime.workspace.history(),
            "values": {key: value.detach().clone() for key, value in runtime.model.state_dict().items()},
            "flags": [value.requires_grad for value in runtime.model.parameters()]}


def assert_restored(runtime, original):
    after = model_state(runtime)
    for key in ("patch", "revision", "history", "flags"):
        assert after[key] == original[key]
    for key in original["values"]:
        torch.testing.assert_close(after["values"][key], original["values"][key], rtol=0, atol=0)
    assert all(not module._forward_hooks for module in runtime.model.modules())


@pytest.mark.parametrize("centered", [True, False])
def test_import_matches_independent_affine_relu_formula_and_real_intervention(runtime, tmp_path, centered):
    source, destination = tmp_path / "source", tmp_path / "imported"
    _, external = source_fixture(source, centered=centered)
    source_before, state_before = source_hashes(source), model_state(runtime)
    result = import_fixture(runtime, source, destination, probe_prompt="hello")
    manifest, converted, _ = ip.load_sae(runtime, destination)
    assert manifest["origin"] == "external"
    assert manifest["source"]["weights_sha256"] == source_before["sae_weights.safetensors"]
    assert manifest["source"]["config_sha256"] == source_before["cfg.json"]
    assert result["is_sae_holdout"] is None
    assert (destination / "source_cfg.json").read_bytes() == (source / "cfg.json").read_bytes()

    # Independent functional.linear reference, including a nonzero decoder bias.
    value = torch.linspace(-2, 3, 6 * 48).reshape(6, 48)
    shifted = value - external["b_dec"] if centered else value
    expected_features = torch.relu(torch.nn.functional.linear(shifted, external["W_enc"].T, external["b_enc"]))
    expected_reconstruction = torch.nn.functional.linear(expected_features, external["W_dec"].T, external["b_dec"])
    features, reconstruction = ip._sae_forward(converted, value)
    torch.testing.assert_close(features, expected_features)
    torch.testing.assert_close(reconstruction, expected_reconstruction)

    # Use nonsaturated target scores; the trained first-token space is often
    # probability one to float32 precision and would conceal a real intervention.
    examples = [{"prompt": "hello", "target": "b"}, {"prompt": "good", "target": "r"}]
    evaluated = ip.evaluate_sae(runtime, destination, examples, feature_index=0, feature_scale=0)
    position = len(runtime._encode("hello")) - 1

    def reference_hook(_layer, _inputs, output):
        changed = output.clone()
        x = output[0, position]
        shifted = x - external["b_dec"] if centered else x
        feature = torch.relu(torch.nn.functional.linear(shifted, external["W_enc"].T, external["b_enc"]))[0]
        assert float(feature) > 0
        changed[0, position] = x - feature * external["W_dec"][0]
        return changed

    handle = runtime.model.mlp.register_forward_hook(reference_hook)
    try:
        with torch.no_grad():
            expected_score = runtime._score("hello", "b")[0]
    finally:
        handle.remove()
    # Independent linear and matmul-plus-bias paths can round differently.
    # Bound score agreement to one representable step in its actual dtype;
    # a fixed 1e-6 is smaller than float32 spacing at this score magnitude.
    score_ulp = max(float((torch.nextafter(expected_score, torch.full_like(expected_score, direction))
                           - expected_score).abs()) for direction in (float("-inf"), float("inf")))
    assert evaluated["behavior"]["examples"][0]["feature_score"] == pytest.approx(
        float(expected_score), rel=0, abs=score_ulp)
    assert abs(evaluated["behavior"]["examples"][0]["feature_score_change"]) > max(1e-7, 16 * score_ulp)
    assert evaluated["is_sae_holdout"] is None and evaluated["training_overlap_indices"] is None
    assert evaluated["training_overlap_status"] == "unknown_external_training_data"
    assert any("unknown" in warning for warning in evaluated["warnings"])
    assert "explained_variance_against_training_center" not in evaluated["reconstruction"]
    no_op = ip.evaluate_sae(runtime, destination, examples, feature_index=0, feature_scale=1)
    assert no_op["behavior"]["mean_feature_score_change"] == 0
    assert source_hashes(source) == source_before
    assert_restored(runtime, state_before)


def test_v6_metadata_and_larger_inference_dictionary_do_not_change_training_limits(runtime, tmp_path):
    source, destination = tmp_path / "source", tmp_path / "imported"
    config, _ = source_fixture(source, features=1024)
    config["metadata"] = {key: config.pop(key) for key in ("model_name", "hook_name")}
    config.pop("activation_fn_str")  # v6 standard architecture fixes ReLU.
    (source / "cfg.json").write_text(json.dumps(config), encoding="utf-8")
    imported = import_fixture(runtime, source, destination)
    assert imported["manifest"]["n_features"] == 1024
    assert ip.load_sae(runtime, destination)[1]["W_enc"].shape == (48, 1024)
    with pytest.raises(ValueError, match="n_features"):
        ip.train_sae(runtime, "mlp", [], [], tmp_path / "train", n_features=1024)


@pytest.mark.parametrize("change", [
    {"architecture": "topk"}, {"architecture": "jumprelu"},
    {"normalize_activations": "expected_average_only_in"}, {"normalize_activations": "layer_norm"},
    {"apply_b_dec_to_input": "true"}, {"dtype": "bfloat16"},
    {"activation_fn_str": "gelu"}, {"activation_fn_kwargs": {"k": 4}},
    {"finetuning_scaling_factor": True}, {"reshape_activations": "hook_z"},
    {"metadata": {"hook_name": "different_hook"}},
])
def test_ambiguous_or_unsupported_source_math_is_rejected(runtime, tmp_path, change):
    source, destination = tmp_path / "source", tmp_path / "imported"
    config, _ = source_fixture(source)
    config.update(change)
    (source / "cfg.json").write_text(json.dumps(config), encoding="utf-8")
    original = model_state(runtime)
    with pytest.raises(ValueError):
        import_fixture(runtime, source, destination)
    assert not destination.exists()
    assert_restored(runtime, original)


def test_legacy_missing_settings_and_duplicate_json_keys_fail_before_import(runtime, tmp_path):
    source, destination = tmp_path / "source", tmp_path / "imported"
    config, _ = source_fixture(source)
    config.pop("normalize_activations")
    (source / "cfg.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="normalize_activations"):
        import_fixture(runtime, source, destination)
    (source / "cfg.json").write_text('{"architecture":"topk","architecture":"standard"}', encoding="utf-8")
    with pytest.raises(ValueError, match="configuration"):
        import_fixture(runtime, source, destination)
    assert not destination.exists()


@pytest.mark.parametrize("problem", ["shape", "dtype", "nonfinite", "extra"])
def test_malformed_source_tensors_do_not_create_artifacts(runtime, tmp_path, problem):
    source, destination = tmp_path / "source", tmp_path / "imported"
    _, weights = source_fixture(source)
    if problem == "shape":
        weights["W_enc"] = weights["W_enc"].T.contiguous()
    elif problem == "dtype":
        weights["W_enc"] = weights["W_enc"].half()
    elif problem == "nonfinite":
        weights["b_enc"][0] = float("nan")
    else:
        weights["scaling_factor"] = torch.ones(7)
    save_file(weights, str(source / "sae_weights.safetensors"))
    original = model_state(runtime)
    with pytest.raises(ValueError):
        import_fixture(runtime, source, destination)
    assert not destination.exists()
    assert_restored(runtime, original)


def test_artifact_hash_contract_and_revision_binding(runtime, tmp_path):
    source, destination = tmp_path / "source", tmp_path / "imported"
    source_fixture(source)
    import_fixture(runtime, source, destination)
    config_path = destination / "source_cfg.json"
    original_config = config_path.read_bytes()
    config_path.write_bytes(original_config + b" ")
    with pytest.raises(ValueError, match="configuration fingerprint"):
        ip.load_sae(runtime, destination)
    config_path.write_bytes(original_config)
    weights_path, manifest_path = destination / "sae.safetensors", destination / "nwl_sae.json"
    original_bytes = weights_path.read_bytes()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    original_manifest = manifest_path.read_bytes()
    weights = load_file(str(weights_path))
    weights["scale"] = torch.tensor([2.0])
    save_file(weights, str(weights_path))
    with pytest.raises(ValueError, match="weight fingerprint"):
        ip.load_sae(runtime, destination)
    manifest["weights_sha256"] = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="centering and unit scale"):
        ip.load_sae(runtime, destination)
    weights_path.write_bytes(original_bytes)
    manifest_path.write_bytes(original_manifest)
    old = float(runtime.workspace.read_tensor("head.weight")[0, 0])
    runtime.workspace.edit("head.weight", [0, 0], old + 0.1, expected_revision=0)
    with pytest.raises(ValueError, match="revision"):
        ip.load_sae(runtime, destination)


def test_cancel_before_publish_cleans_staging_and_restores_model(runtime, tmp_path):
    source, destination = tmp_path / "source", tmp_path / "imported"
    source_fixture(source)
    before, source_before = model_state(runtime), source_hashes(source)

    def cancel():
        if list(tmp_path.glob(".imported.*.tmp")):
            raise RuntimeError("cancelled after writing artifact")

    with pytest.raises(RuntimeError, match="cancelled"):
        import_fixture(runtime, source, destination, cancel=cancel)
    assert not destination.exists()
    assert not list(tmp_path.glob(".imported.*.tmp"))
    assert source_hashes(source) == source_before
    assert_restored(runtime, before)


def test_resource_budget_is_checked_before_tensor_decoding(runtime, tmp_path, monkeypatch):
    source, destination = tmp_path / "source", tmp_path / "imported"
    source_fixture(source)
    estimate = runtime.resource_estimate()
    estimate["budget_bytes"] = estimate["estimated_known_bytes"] + 1
    monkeypatch.setattr(runtime, "resource_estimate", lambda: estimate)
    from neural_weight_lab import sae_adapters

    def unexpected_decode(*_):
        raise AssertionError("weights must not be decoded above the memory budget")

    monkeypatch.setattr(sae_adapters, "_weights", unexpected_decode)
    with pytest.raises(ValueError, match="NWL_MEMORY_BUDGET_MB"):
        import_fixture(runtime, source, destination)
    assert not destination.exists()


def test_import_rejects_overwrite_links_and_mutable_source_revisions(runtime, tmp_path):
    source, destination = tmp_path / "source", tmp_path / "imported"
    source_fixture(source)
    with pytest.raises(ValueError, match="immutable"):
        import_saelens(runtime, source, destination, "mlp", "https://example.org/source", "main", "unknown")
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("preserve", encoding="utf-8")
    with pytest.raises(ValueError, match="destination"):
        import_fixture(runtime, source, destination)
    assert marker.read_text(encoding="utf-8") == "preserve"
    linked = tmp_path / "linked-source"
    try:
        linked.symlink_to(source, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation unavailable")
    with pytest.raises(ValueError, match="directory"):
        import_fixture(runtime, linked, tmp_path / "new")
