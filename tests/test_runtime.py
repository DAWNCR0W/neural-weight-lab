"""Numerical and lifecycle tests; no network or downloaded model is required."""
import json

import numpy as np
import pytest

from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory):
    return create_demo(tmp_path_factory.mktemp("runtime-demo") / "model")


@pytest.fixture
def runtime(demo_dir):
    workspace = TensorWorkspace(demo_dir)
    try:
        yield ResearchRuntime(workspace)
    finally:
        workspace.close()


def test_demo_is_trained_offline_and_identified(runtime, demo_dir):
    assert runtime.info()["backend"] == "torch-demo"
    assert runtime.info()["demo"] is True
    assert runtime.model is None  # capability inspection must not load weights
    result = runtime.predict("hello", 6)
    assert result["completion"] == " world"
    assert create_demo(demo_dir) == demo_dir
    config = json.loads((demo_dir / "nwl_model.json").read_text(encoding="utf-8"))
    assert "training_corpus" in config
    assert "in-sample" in config["disclaimer"]


def test_gradient_matches_finite_difference_and_restores(runtime):
    # A counterfactual continuation avoids floating point saturation of fitted
    # training examples and gives a meaningful numerical gradient check.
    example = {"prompt": "hello", "target": " blue"}
    ranked = runtime.rank([example], "head.weight", 1)
    index = ranked["candidates"][0]["indices"]
    original = runtime.workspace.read_tensor("head.weight").copy()
    before = runtime.evaluate([example])["mean_score"]
    positive = runtime.sensitivity("hello", " blue", "head.weight", index, 0.001)
    negative = runtime.sensitivity("hello", " blue", "head.weight", index, -0.001)
    central = (positive["edited_score"] - negative["edited_score"]) / (positive["effective_delta"] - negative["effective_delta"])
    assert central == pytest.approx(positive["gradient"], rel=0.005, abs=0.002)
    assert positive["predicted_change"] == pytest.approx(positive["gradient"] * positive["effective_delta"])
    assert runtime.evaluate([example])["mean_score"] == before
    np.testing.assert_array_equal(runtime.workspace.read_tensor("head.weight"), original)
    assert runtime.workspace.summary()["revision"] == 0
    assert runtime.workspace.history() == []


def test_temporary_intervention_restores_even_after_exception(runtime):
    parameter = runtime._parameter("head.weight")
    original = parameter.detach().clone()
    with pytest.raises(RuntimeError, match="forced"):
        with runtime._temporary(parameter, torch.zeros_like(parameter)):
            assert torch.count_nonzero(parameter) == 0
            raise RuntimeError("forced")
    assert torch.equal(parameter, original)


def test_revision_sync_and_undo(runtime):
    example = {"prompt": "hello", "target": " blue"}
    before = runtime.evaluate([example])["mean_score"]
    selected = runtime.rank([example], "head.weight", 1)["candidates"][0]
    index = selected["indices"]
    old = float(runtime.workspace.read_tensor("head.weight")[tuple(index)])
    runtime.workspace.edit("head.weight", index, old + 0.2, expected_revision=0)
    after = runtime.evaluate([example])
    assert after["revision"] == 1
    assert abs(after["mean_score"] - before) > 0.001
    runtime.workspace.undo()
    assert runtime.evaluate([example])["mean_score"] == before


def test_ablation_measures_real_change_and_preserves_overlay(runtime):
    examples = [{"prompt": "hello", "target": " world", "group": "greeting"}]
    baseline = runtime.evaluate(examples)["mean_score"]
    shape = runtime.workspace.read_tensor("head.weight").shape
    result = runtime.ablate(examples, "head.weight", rows=shape[0], cols=shape[1])
    assert result["difference"] < -0.1
    assert result["modified"]["mean_score"] - result["baseline"]["mean_score"] == result["difference"]
    assert runtime.evaluate(examples)["mean_score"] == baseline
    assert runtime.workspace.summary()["edits"] == 0


def test_svd_and_activation_summary_are_measured(runtime):
    result = runtime.decompose("head.weight", 3)
    assert result["method"] == "SVD (numerical, not semantic)"
    assert result["rank"] == 3
    assert 0 < result["explained_energy"] <= 1
    assert result["relative_reconstruction_error"] ** 2 == pytest.approx(1 - result["explained_energy"])
    activations = runtime.activations("hello")
    assert {x["module"] for x in activations["activations"]} == {"embed", "mlp", "head"}
    for item in activations["activations"]:
        assert item["min"] <= item["mean"] <= item["max"]
    assert all(not module._forward_hooks for module in runtime.model.modules())


def test_optimizer_proposal_is_measured_and_not_applied(runtime):
    target = [{"prompt": "hello", "target": " blue", "group": "target"}]
    preserve = [{"prompt": "1 + 1 =", "target": " 2", "group": "arithmetic"}]
    original = runtime.workspace.read_tensor("head.weight").copy()
    before = runtime.evaluate(target)["mean_score"]
    result = runtime.optimize(target, preserve, "head.weight", step_size=0.01, max_parameters=128)
    assert result["applied"] is False
    assert result["target_change"] > 0
    assert 0 < result["proposed_parameters"] <= 128
    assert result["max_preserve_example_change"] >= 0
    assert result["step_l2"] == pytest.approx(0.01, abs=1e-6)
    np.testing.assert_array_equal(runtime.workspace.read_tensor("head.weight"), original)
    assert runtime.evaluate(target)["mean_score"] == before
    assert runtime.workspace.summary()["revision"] == 0


def test_input_and_resource_limits(runtime, monkeypatch):
    for examples in ([], [{"prompt": "hello", "target": ""}], [{"prompt": 1, "target": "x"}]):
        with pytest.raises(ValueError):
            runtime.evaluate(examples)
    with pytest.raises(ValueError, match="out of range"):
        runtime.sensitivity("hello", " world", "head.weight", [9999, 0], 0.1)
    with pytest.raises(ValueError, match="finite"):
        runtime.sensitivity("hello", " world", "head.weight", [0, 0], float("nan"))
    with pytest.raises(ValueError, match="outside"):
        runtime.ablate([{"prompt": "h", "target": "e"}], "head.weight", row=9999)
    with pytest.raises(ValueError, match="token"):
        runtime.evaluate([{"prompt": "h" * 513, "target": "e"}])
    monkeypatch.setenv("NWL_MAX_RUNTIME_PARAMETERS", "10")
    assert runtime.info()["available"] is False
    assert "Runtime limit" in runtime.info()["reason"]


def test_bfloat16_effective_delta_matches_stored_dtype(demo_dir, tmp_path):
    from safetensors.torch import load_file, save_file
    import shutil
    target = tmp_path / "bf16"
    target.mkdir()
    shutil.copyfile(demo_dir / "nwl_model.json", target / "nwl_model.json")
    tensors = load_file(str(demo_dir / "model.safetensors"))
    save_file({k: v.to(torch.bfloat16) for k, v in tensors.items()}, str(target / "model.safetensors"))
    workspace = TensorWorkspace(target)
    try:
        research = ResearchRuntime(workspace)
        original = float(workspace.read_tensor("head.weight")[4, 0])
        result = research.sensitivity("hello", " blue", "head.weight", [4, 0], 1e-8)
        assert result["original_value"] == original
        assert result["effective_delta"] == 0
        assert result["actual_change"] == 0
    finally:
        workspace.close()


def test_f64_intervention_and_proposal_match_real_workspace_edits(demo_dir, tmp_path):
    from safetensors.torch import load_file, save_file
    import shutil
    target = tmp_path / "f64"
    target.mkdir()
    shutil.copyfile(demo_dir / "nwl_model.json", target / "nwl_model.json")
    tensors = {k: v.double() for k, v in load_file(str(demo_dir / "model.safetensors")).items()}
    tensors["head.weight"][4, 0] = 0.123456789012345
    save_file(tensors, str(target / "model.safetensors"))
    workspace = TensorWorkspace(target)
    try:
        research = ResearchRuntime(workspace)
        examples = [{"prompt": "hello", "target": " blue"}]
        result = research.sensitivity("hello", " blue", "head.weight", [4, 0], 0.0123456789)
        assert result["original_value"] == 0.123456789012345
        assert research.model.head.weight.dtype == torch.float64
        assert research.provenance()["compute_dtype"] == "float64"
        workspace.edit("head.weight", [4, 0], result["new_value"], expected_revision=0)
        assert research.evaluate(examples)["mean_score"] == result["edited_score"]
        workspace.undo()
        proposal = research.optimize(examples, [{"prompt": "1 + 1 =", "target": " 2"}], "head.weight", max_parameters=128)
        workspace.apply_changes(proposal["changes"], expected_revision=proposal["revision"])
        assert research.evaluate(examples)["mean_score"] == proposal["target_after"]
    finally:
        workspace.close()


def test_decomposition_normalizes_huge_finite_f64_values(tmp_path):
    from safetensors.numpy import save_file
    path = tmp_path / "huge.safetensors"
    save_file({"matrix": np.eye(2, dtype=np.float64) * 1e300}, str(path))
    workspace = TensorWorkspace(path)
    try:
        result = ResearchRuntime(workspace).decompose("matrix", rank=1)
        assert result["explained_energy"] == pytest.approx(0.5)
        assert result["relative_reconstruction_error"] == pytest.approx(np.sqrt(0.5))
        json.dumps(result, allow_nan=False)
    finally:
        workspace.close()


def test_almost_zero_projection_is_not_normalized_into_noise(runtime, monkeypatch):
    parameter = runtime._parameter("head.weight")
    gradient = torch.linspace(1e9, 1e12, parameter.numel(), device=parameter.device).reshape_as(parameter)
    monkeypatch.setattr(runtime, "_gradient", lambda *_: gradient)
    with pytest.raises(ValueError, match="No usable"):
        runtime.optimize([{"prompt": "hello", "target": " blue"}], [{"prompt": "hello", "target": " blue"}], "head.weight", max_parameters=128)
    assert runtime.workspace.summary()["revision"] == 0


def test_unused_parameter_gradient_is_zero(runtime):
    runtime._ensure_model()
    runtime.model.register_parameter("unused", torch.nn.Parameter(torch.ones(2)))
    examples = runtime._validate_examples([{"prompt": "hello", "target": " world"}])
    gradient = runtime._gradient(examples, runtime.model.unused)
    assert torch.equal(gradient, torch.zeros_like(runtime.model.unused))


def test_config_changes_invalidate_runtime_but_not_tensor_browsing(demo_dir, tmp_path):
    import shutil
    path = tmp_path / "changed-config"
    shutil.copytree(demo_dir, path)
    workspace = TensorWorkspace(path)
    try:
        research = ResearchRuntime(workspace)
        assert research.predict("hello", 1)
        before = research.provenance()
        assert any(item["name"] == "nwl_model.json" and len(item["sha256"]) == 64 for item in before["metadata"])
        with (path / "nwl_model.json").open("a") as stream:
            stream.write("\n")
        assert research.info()["available"] is False
        with pytest.raises(ValueError, match="changed on disk"):
            research.predict("hello", 1)
        with pytest.raises(ValueError, match="changed on disk"):
            research.provenance()
        assert workspace.view("head.weight")["values"]
    finally:
        workspace.close()


def test_stored_tied_aliases_cannot_generate_one_sided_proposals(runtime):
    runtime._ensure_model()
    runtime._params["head_alias.weight"] = runtime.model.head.weight
    runtime._tensor_meta["head_alias.weight"] = dict(runtime._tensor_meta["head.weight"])
    with pytest.raises(ValueError, match="tied to multiple"):
        runtime.sensitivity("hello", " world", "head.weight", [0, 0], 0.01)


@pytest.fixture
def hf_dir(tmp_path):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    path = tmp_path / "hf"
    vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "hello": 3, "world": 4, "blue": 5, "one": 6, "two": 7}
    tokenizer = tokenizers.Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", bos_token="[BOS]", eos_token="[EOS]")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model = transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=len(vocab), n_positions=64, n_ctx=64,
                                                                     n_embd=16, n_layer=1, n_head=2, bos_token_id=1, eos_token_id=2))
        model.save_pretrained(path, safe_serialization=True)
    fast.save_pretrained(path)
    return path


def test_huggingface_local_causal_lm_no_download(hf_dir):
    workspace = TensorWorkspace(hf_dir)
    try:
        research = ResearchRuntime(workspace)
        assert research.info()["backend"] == "transformers"
        value = research.evaluate([{"prompt": "hello", "target": " world"}])
        assert np.isfinite(value["mean_score"])
        assert value["examples"][0]["target_tokens"] == 1
        candidate = research.rank([{"prompt": "hello", "target": " blue"}], "transformer.wte.weight", 1)["candidates"][0]
        result = research.sensitivity("hello", " blue", "transformer.wte.weight", candidate["indices"], 0.0001)
        assert np.isfinite(result["gradient"])
        assert result["absolute_error"] < 0.001
        assert research.predict("hello", 2)["generated_tokens"] >= 1
        assert workspace.summary()["revision"] == 0
    finally:
        workspace.close()


def test_huggingface_custom_file_does_not_execute_neighboring_checkpoint(hf_dir):
    from safetensors.torch import load_file, save_file
    tensors = load_file(str(hf_dir / "model.safetensors"))
    custom = hf_dir / "custom.safetensors"
    save_file({"transformer.wte.weight": tensors["transformer.wte.weight"]}, str(custom))
    workspace = TensorWorkspace(custom)
    try:
        research = ResearchRuntime(workspace)
        assert research.info()["available"] is False
        with pytest.raises(ValueError, match="exact model.safetensors"):
            research.evaluate([{"prompt": "hello", "target": " world"}])
        assert research.model is None
        assert workspace.view("transformer.wte.weight")["values"]
    finally:
        workspace.close()
    # The exact default file remains a supported, complete source even with a
    # custom file beside it. Tied output embeddings are deduplicated on disk.
    workspace = TensorWorkspace(hf_dir / "model.safetensors")
    try:
        result = ResearchRuntime(workspace).evaluate([{"prompt": "hello", "target": " world"}])
        assert np.isfinite(result["mean_score"])
    finally:
        workspace.close()


@pytest.mark.parametrize("invalid", ["missing", "unexpected", "shape"])
def test_huggingface_runtime_requires_exact_workspace_parameter_coverage(hf_dir, invalid):
    workspace = TensorWorkspace(hf_dir)
    try:
        research = ResearchRuntime(workspace)
        # Simulate an incomplete/mismatched workspace mapping, independently of
        # HF's own loading checks, to verify the boundary before any inference.
        if invalid == "missing":
            del research._tensor_meta["transformer.h.0.ln_1.weight"]
            expected = "does not cover all"
        elif invalid == "unexpected":
            research._tensor_meta["not_a_model_parameter"] = {"shape": [1], "dtype": "F32", "count": 1}
            expected = "not present in the executable model"
        else:
            research._tensor_meta["transformer.h.0.ln_1.weight"]["shape"] = [999]
            expected = "shape mismatch"
        with pytest.raises(ValueError, match=expected):
            research.evaluate([{"prompt": "hello", "target": " world"}])
    finally:
        workspace.close()


def _legacy_gpt2_checkpoint(hf_dir, invalid_mask=False, unknown_buffer=False):
    """Mirror the official GPT-2 source naming and old F32 causal mask."""
    from safetensors.torch import load_file, save_file
    tensors = {name.removeprefix("transformer."): value
               for name, value in load_file(str(hf_dir / "model.safetensors")).items()}
    mask = torch.tril(torch.ones(1, 1, 64, 64))
    if invalid_mask:
        mask[0, 0, 0, 0] = 0.5  # Casting to bool before checking would miss this.
    tensors["h.0.attn.bias"] = mask
    if unknown_buffer:
        tensors["h.0.attn.masked_bias"] = torch.tensor(-1e4)
    save_file(tensors, str(hf_dir / "model.safetensors"), metadata={"format": "pt"})


def test_legacy_hf_names_preserve_logits_edit_baseline_and_source(hf_dir):
    import hashlib
    from neural_weight_lab.evaluation import _checkpoint_baseline

    example = {"prompt": "hello", "target": " world"}
    with TensorWorkspace(hf_dir) as original:
        expected = ResearchRuntime(original).evaluate([example])["mean_score"]
    _legacy_gpt2_checkpoint(hf_dir)
    path = hf_dir / "model.safetensors"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with TensorWorkspace(hf_dir) as workspace:
        runtime = ResearchRuntime(workspace)
        assert runtime.evaluate([example])["mean_score"] == pytest.approx(expected, abs=1e-7)
        assert runtime._executable_parameter("wte.weight") is runtime.model.lm_head.weight
        assert runtime.provenance()["checkpoint_binding"]["validated_derived_buffers"] == ["h.0.attn.bias"]
        proposal = runtime.sensitivity("hello", " world", "ln_f.weight", [0], 0.01)
        assert proposal["absolute_error"] < 0.001
        old = float(workspace.read_tensor("ln_f.weight")[0])
        workspace.edit("ln_f.weight", [0], old + 0.5, expected_revision=0)
        current = runtime.evaluate([example])["mean_score"]
        assert current != expected
        with _checkpoint_baseline(runtime, workspace.patch()):
            assert runtime.evaluate([example])["mean_score"] == pytest.approx(expected, abs=1e-7)
        assert runtime.evaluate([example])["mean_score"] == current
        assert workspace.summary()["revision"] == 1
        workspace.undo()
        assert runtime.evaluate([example])["mean_score"] == pytest.approx(expected, abs=1e-7)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("edited", [False, True])
def test_legacy_gpt2_modified_causal_masks_cannot_be_silently_ignored(hf_dir, edited):
    _legacy_gpt2_checkpoint(hf_dir, invalid_mask=not edited)
    with TensorWorkspace(hf_dir) as workspace:
        runtime = ResearchRuntime(workspace)
        if edited:
            runtime.evaluate([{"prompt": "hello", "target": " world"}])
            workspace.edit("h.0.attn.bias", [0, 0, 0, 0], 0.5, expected_revision=0)
        with pytest.raises(ValueError, match="causal mask.*differs from the architecture"):
            runtime.evaluate([{"prompt": "hello", "target": " world"}])
        assert runtime.model is None
        assert workspace.summary()["revision"] == int(edited)


def test_legacy_gpt2_does_not_allow_arbitrary_nonpersistent_buffers(hf_dir):
    _legacy_gpt2_checkpoint(hf_dir, unknown_buffer=True)
    with TensorWorkspace(hf_dir) as workspace:
        with pytest.raises(ValueError, match="not present in the executable model"):
            ResearchRuntime(workspace).evaluate([{"prompt": "hello", "target": " world"}])


@pytest.mark.parametrize("alias", ["transformer.ln_f.weight", "lm_head.weight"])
def test_parameter_interventions_require_stored_source_names(hf_dir, alias):
    _legacy_gpt2_checkpoint(hf_dir)
    with TensorWorkspace(hf_dir) as workspace:
        runtime = ResearchRuntime(workspace)
        before = runtime.evaluate([{"prompt": "hello", "target": " world"}])
        flags = [parameter.requires_grad for parameter in runtime.model.parameters()]
        with pytest.raises(ValueError, match="not a stored checkpoint tensor"):
            runtime.sensitivity("hello", " world", alias, [0], 0.01)
        assert [parameter.requires_grad for parameter in runtime.model.parameters()] == flags
        assert runtime.evaluate([{"prompt": "hello", "target": " world"}]) == before
        assert workspace.summary()["revision"] == 0
