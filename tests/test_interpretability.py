"""Actual activation effects, independent selection, and SAE artifact integrity."""
import hashlib
import json

import numpy as np
import pytest

from neural_weight_lab.interpretability import (
    activation_patch,
    contrastive_profile,
    evaluate_sae,
    load_sae,
    train_sae,
)
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return create_demo(tmp_path_factory.mktemp("interpretability") / "model")


@pytest.fixture
def runtime(demo):
    workspace = TensorWorkspace(demo)
    try:
        yield ResearchRuntime(workspace)
    finally:
        workspace.close()


def assert_clean(runtime):
    assert all(not module._forward_hooks for module in runtime.model.modules())
    assert runtime.workspace.summary()["revision"] == 0
    assert runtime.workspace.history() == []


def test_output_patching_recovers_exact_single_token_score(runtime):
    result = activation_patch(runtime, "hello ", "the s ", "w", "head")
    assert result["patched_score"] == pytest.approx(result["clean_score"], abs=1e-6)
    assert result["clean_score"] > result["corrupt_score"]
    assert result["normalized_recovery"] == pytest.approx(1, abs=1e-6)
    assert result["token_mapping"] == [{"clean": 5, "corrupt": 5}]
    before = runtime.evaluate([{"prompt": "the s ", "target": "w"}])["mean_score"]
    assert before == result["corrupt_score"]
    assert_clean(runtime)


def test_partial_feature_patch_matches_direct_logit_calculation(runtime):
    runtime._ensure_model()
    token = runtime._encode("w")[0]
    with torch.no_grad():
        def last_logits(prompt):
            return runtime._logits(torch.tensor([runtime._encode(prompt)]))[0, -1].clone()
        clean, corrupt = last_logits("hello "), last_logits("the s ")
        corrupt[token] = clean[token]
        expected = float(torch.log_softmax(corrupt, -1)[token])
    result = activation_patch(runtime, "hello ", "the s ", "w", "head", features=[token])
    assert result["patched_score"] == pytest.approx(expected, abs=1e-6)
    assert result["features"] == [token]
    assert_clean(runtime)


def test_patch_unequal_prompts_has_explicit_map_and_degenerate_recovery(runtime):
    result = activation_patch(runtime, "hello ", "good", "w", "head")
    assert result["token_mapping"] == [{"clean": 5, "corrupt": 3}]
    assert result["patched_score"] == pytest.approx(result["clean_score"], abs=1e-6)
    identical = activation_patch(runtime, "hello", "hello", " world", "mlp")
    assert identical["normalized_recovery"] is None
    assert identical["effect"] == 0
    assert "undefined" in identical["normalization_reason"]
    assert_clean(runtime)


@pytest.mark.parametrize("kwargs,match", [
    ({"clean_positions": [5]}, "prompt tokens"),
    ({"corrupt_positions": [5]}, "prompt tokens"),
    ({"clean_positions": [0, 1], "corrupt_positions": [0]}, "equal length"),
    ({"clean_positions": [0, 0]}, "duplicates"),
    ({"features": [0, 0]}, "duplicates"),
    ({"features": [9999]}, "feature"),
])
def test_patching_rejects_target_leakage_and_bad_coordinates(runtime, kwargs, match):
    with pytest.raises(ValueError, match=match):
        activation_patch(runtime, "hello", "other", " world", "mlp", **kwargs)
    assert_clean(runtime)


def test_unsupported_activation_shape_and_cancellation_leave_no_hooks(runtime):
    with pytest.raises(ValueError, match="sequence, features"):
        activation_patch(runtime, "hello", "other", " world", "embed")
    calls = 0

    def cancel_in_hook():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("cancelled in hook")

    with pytest.raises(RuntimeError, match="cancelled"):
        activation_patch(runtime, "hello", "other", " world", "mlp", cancel=cancel_in_hook)
    assert_clean(runtime)


def contrastive_data():
    return [
        {"prompt": "hello", "target": " world", "label": 1, "split": "discovery"},
        {"prompt": "good", "target": " morning", "label": 1, "split": "discovery"},
        {"prompt": "1 + 1 =", "target": " 2", "label": 0, "split": "discovery"},
        {"prompt": "2 + 2 =", "target": " 4", "label": 0, "split": "discovery"},
        {"prompt": "welcome", "target": " friend", "label": 1, "split": "holdout"},
        {"prompt": "3 + 3 =", "target": " 6", "label": 0, "split": "holdout"},
    ]


def test_contrastive_selection_ignores_holdout_labels_and_measures_ablation(runtime):
    data = contrastive_data()
    first = contrastive_profile(runtime, "mlp", data, top_k=2)
    swapped = [{**x, "label": 1 - x["label"] if x["split"] == "holdout" else x["label"]} for x in data]
    second = contrastive_profile(runtime, "mlp", swapped, top_k=2)
    assert [x["feature"] for x in first["candidates"]] == [x["feature"] for x in second["candidates"]]
    candidate = first["candidates"][0]
    assert candidate["discovery"] == second["candidates"][0]["discovery"]
    assert candidate["holdout"]["mean_difference"] == -second["candidates"][0]["holdout"]["mean_difference"]
    assert len(candidate["per_example_score_changes"]) == len(data)
    assert candidate["semantic_status"] == "unverified_hypothesis"
    assert max(map(abs, candidate["per_example_score_changes"])) > 1e-5
    assert candidate["zero_ablation"]["holdout"]["examples"] == 2
    json.dumps(first, allow_nan=False)
    assert_clean(runtime)


def test_contrastive_rejects_overlap_and_missing_classes(runtime):
    data = contrastive_data()
    data[-1]["prompt"] = data[0]["prompt"]
    with pytest.raises(ValueError, match="duplicate prompts"):
        contrastive_profile(runtime, "mlp", data)
    data = contrastive_data()
    data[-1]["label"] = 1
    with pytest.raises(ValueError, match="both contrastive labels"):
        contrastive_profile(runtime, "mlp", data)


def sae_data():
    rows = contrastive_data()
    train = [{"prompt": x["prompt"], "target": x["target"]} for x in rows[:4]]
    holdout = [{"prompt": x["prompt"], "target": x["target"]} for x in rows[4:]]
    return train, holdout


@pytest.fixture(scope="module")
def sae_artifact(demo, tmp_path_factory):
    path = tmp_path_factory.mktemp("sae-artifact") / "dictionary"
    workspace = TensorWorkspace(demo)
    try:
        runtime = ResearchRuntime(workspace)
        train, holdout = sae_data()
        result = train_sae(runtime, "mlp", train, holdout, path, n_features=16, steps=30, seed=11)
        assert_clean(runtime)
        return path, result
    finally:
        workspace.close()


def test_sae_training_reports_real_holdout_and_safe_artifact(sae_artifact):
    path, report = sae_artifact
    assert (path / "sae.safetensors").is_file()
    assert (path / "nwl_sae.json").is_file()
    assert report["training_curve"][-1]["objective_before_update"] < report["training_curve"][0]["objective_before_update"]
    assert report["manifest"]["input_width"] == 48
    assert report["train_reconstruction"]["samples"] == 4
    assert report["holdout_reconstruction"]["samples"] == 2
    assert 0 <= report["holdout_reconstruction"]["mean_active_features"] <= 16
    assert report["holdout_behavior"]["max_absolute_reconstruction_score_change"] > 0
    assert report["manifest"]["weights_sha256"] == hashlib.sha256((path / "sae.safetensors").read_bytes()).hexdigest()
    json.dumps(report, allow_nan=False)


def test_sae_feature_scale_one_is_noop_and_zero_is_measured(runtime, sae_artifact):
    path, report = sae_artifact
    _, holdout = sae_data()
    feature = int(np.argmax(report["holdout_reconstruction"]["feature_mean_activation"]))
    original = {name: value.clone() for name, value in runtime._ensure_model().state_dict().items()}
    identity = evaluate_sae(runtime, path, holdout, feature_index=feature, feature_scale=1)
    assert all(row["feature_score_change"] == 0 for row in identity["behavior"]["examples"])
    removed = evaluate_sae(runtime, path, holdout, feature_index=feature, feature_scale=0)
    assert any(abs(row["feature_score_change"]) > 1e-7 for row in removed["behavior"]["examples"])
    assert removed["is_sae_holdout"] is True
    for name, value in runtime.model.state_dict().items():
        assert torch.equal(value, original[name])
    assert_clean(runtime)


def test_sae_reports_training_overlap_and_rejects_changed_revision(runtime, sae_artifact):
    path, _ = sae_artifact
    train, _ = sae_data()
    result = evaluate_sae(runtime, path, train)
    assert result["training_overlap_indices"] == [0, 1, 2, 3]
    assert result["is_sae_holdout"] is False
    original = float(runtime.workspace.read_tensor("head.bias")[0])
    runtime.workspace.edit("head.bias", [0], original + 0.01, expected_revision=0)
    with pytest.raises(ValueError, match="does not match"):
        load_sae(runtime, path)


def test_sae_rejects_tampered_artifact_and_overlapping_data(runtime, sae_artifact, tmp_path):
    import shutil
    path, _ = sae_artifact
    copied = tmp_path / "copied"
    shutil.copytree(path, copied)
    with (copied / "sae.safetensors").open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError, match="fingerprint"):
        load_sae(runtime, copied)
    train, holdout = sae_data()
    holdout[0] = train[0]
    with pytest.raises(ValueError, match="disjoint"):
        train_sae(runtime, "mlp", train, holdout, tmp_path / "invalid", steps=1)


def test_sae_cancel_does_not_write_artifact_or_change_rng(runtime, tmp_path):
    train, holdout = sae_data()
    runtime._ensure_model()
    rng = torch.random.get_rng_state().clone()
    calls = 0

    def cancel_during_training():
        nonlocal calls
        calls += 1
        if calls == 15:
            raise RuntimeError("training cancelled")

    path = tmp_path / "cancelled"
    with pytest.raises(RuntimeError, match="training cancelled"):
        train_sae(runtime, "mlp", train, holdout, path, steps=30, cancel=cancel_during_training)
    assert not path.exists()
    assert not list(tmp_path.iterdir())
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert_clean(runtime)


def test_sae_rejects_token_collisions_within_and_across_splits(runtime, tmp_path):
    runtime._ensure_model()
    assert runtime._encode("☃") == runtime._encode("☄") == [2]
    known = [{"prompt": "hello", "target": " world"}, {"prompt": "good", "target": " morning"}]
    aliases = [{"prompt": "☃", "target": " world"}, {"prompt": "☄", "target": " blue"}]
    with pytest.raises(ValueError, match="duplicate tokenized prompts"):
        train_sae(runtime, "mlp", aliases, known, tmp_path / "duplicates", steps=1)
    with pytest.raises(ValueError, match="tokenized prompts must be disjoint"):
        train_sae(runtime, "mlp", [aliases[0], known[0]], [aliases[1], known[1]],
                  tmp_path / "overlap", steps=1)
    assert not list(tmp_path.iterdir())
    assert_clean(runtime)


def test_contrastive_rejects_distinct_text_with_identical_model_tokens(runtime):
    data = contrastive_data()
    data[0]["prompt"], data[4]["prompt"] = "☃", "☄"
    with pytest.raises(ValueError, match="duplicate tokenized prompts"):
        contrastive_profile(runtime, "mlp", data, top_k=1)
    assert_clean(runtime)


def test_sae_evaluation_flags_token_alias_of_training_input(runtime, tmp_path):
    train = [{"prompt": "☃", "target": " world"}, {"prompt": "hello", "target": " world"}]
    holdout = [{"prompt": "good", "target": " morning"}, {"prompt": "the sky is", "target": " blue"}]
    path = tmp_path / "dictionary"
    trained = train_sae(runtime, "mlp", train, holdout, path, n_features=4, steps=1)
    assert trained["manifest"]["schema"] == "nwl-relu-sae-v2"
    assert trained["manifest"]["training"]["prompt_fingerprint_scheme"] == "nwl-prompt-token-ids-v1"
    assert len(trained["manifest"]["training"]["prompt_token_sha256"]) == 2
    assert runtime._encode("☄") == runtime._encode(train[0]["prompt"])
    evaluated = evaluate_sae(runtime, path, [{"prompt": "☄", "target": " blue"}])
    assert evaluated["training_overlap_indices"] == [0]
    assert evaluated["is_sae_holdout"] is False
    assert_clean(runtime)


def test_sae_rejects_legacy_or_unversioned_prompt_fingerprints(runtime, sae_artifact, tmp_path):
    import shutil
    path, _ = sae_artifact
    copied = tmp_path / "dictionary"
    shutil.copytree(path, copied)
    manifest_path = copied / "nwl_sae.json"
    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    for case in ("legacy", "missing_scheme", "unknown_scheme", "missing_tokens", "duplicate_tokens"):
        manifest = json.loads(json.dumps(original))
        training = manifest["training"]
        if case == "legacy":
            manifest["schema"] = "nwl-relu-sae-v1"
            training.pop("prompt_fingerprint_scheme")
            training.pop("prompt_token_sha256")
        elif case == "missing_scheme":
            training.pop("prompt_fingerprint_scheme")
        elif case == "unknown_scheme":
            training["prompt_fingerprint_scheme"] = "stripped-text-v1"
        elif case == "missing_tokens":
            training.pop("prompt_token_sha256")
        else:
            training["prompt_token_sha256"] = [training["prompt_token_sha256"][0]] * training["samples"]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="schema|fingerprint"):
            evaluate_sae(runtime, copied, sae_data()[1])


@pytest.fixture
def hf_runtime(tmp_path):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    path = tmp_path / "hf"
    vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "hello": 3, "world": 4, "blue": 5}
    tokenizer = tokenizers.Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", bos_token="[BOS]", eos_token="[EOS]")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model = transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=6, n_positions=32, n_embd=16,
                                                                     n_layer=1, n_head=2, bos_token_id=1, eos_token_id=2))
        model.save_pretrained(path, safe_serialization=True)
    fast.save_pretrained(path)
    workspace = TensorWorkspace(path)
    try:
        yield ResearchRuntime(workspace)
    finally:
        workspace.close()


def test_huggingface_tuple_module_patch_is_real_and_restored(hf_runtime):
    result = activation_patch(hf_runtime, "hello", "blue", " world", "transformer.h.0")
    assert result["patched_score"] == pytest.approx(result["clean_score"], abs=1e-6)
    assert abs(result["effect"]) > 1e-7
    assert_clean(hf_runtime)


def test_sae_rejects_actual_bos_fallback_collision(hf_runtime, tmp_path):
    hf_runtime._ensure_model()
    assert hf_runtime._encode("") == []
    assert hf_runtime._encode("[BOS]") == [hf_runtime._bos()]
    train = [{"prompt": "", "target": " world"}, {"prompt": "hello", "target": " world"}]
    holdout = [{"prompt": "[BOS]", "target": " blue"}, {"prompt": "blue", "target": " world"}]
    path = tmp_path / "dictionary"
    with pytest.raises(ValueError, match="tokenized prompts must be disjoint"):
        train_sae(hf_runtime, "transformer.h.0", train, holdout, path, n_features=4, steps=1)
    assert not path.exists()
    assert_clean(hf_runtime)
