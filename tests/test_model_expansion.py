"""Offline compatibility checks for additional native Transformers decoder layouts."""
from __future__ import annotations

import inspect
import json

import pytest

from neural_weight_lab.exact_head import HeadEvaluator
from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.studio_inner import available_inner_layers, discover_inner
from neural_weight_lab.studio_readout import capture
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from test_model_compatibility import hashes, small_cpu, VOCAB  # noqa: E402,F401


# The shared dimensions keep the checkpoints tiny. These overrides exercise
# different structural requirements such as grouped recurrence or routed experts.
_MAMBA_HYBRID = {"mamba_n_heads": 4, "mamba_d_head": 8, "mamba_d_state": 4, "mamba_chunk_size": 4}
_GPT = {"n_embd": 16, "n_layer": 2, "n_head": 4, "n_positions": 64}
_DEEPSEEK = {"first_k_dense_replace": 1, "num_key_value_heads": 2, "kv_lora_rank": 4, "q_lora_rank": 4,
             "qk_nope_head_dim": 4, "qk_rope_head_dim": 4, "v_head_dim": 8,
             "n_group": 1, "topk_group": 1, "n_routed_experts": 4, "n_shared_experts": 1,
             "num_experts_per_tok": 2, "moe_intermediate_size": 16}

_QWEN_HYBRID = {"head_dim": 8, "linear_key_head_dim": 4, "linear_value_head_dim": 4,
                "linear_num_key_heads": 2, "linear_num_value_heads": 2,
                "layer_types": ["linear_attention", "full_attention"]}
_QWEN_EXPERTS = {"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
                 "shared_expert_intermediate_size": 16}
_QWEN4 = {**_QWEN_HYBRID, "hc_lowrank": 8, "indexer_n_heads": 2, "indexer_head_dim": 8,
          "indexer_budget": 16}
_WINDOW = {"layer_types": ["sliding_attention", "full_attention"], "sliding_window": 16}
_GEMMA4 = {**_WINDOW, "head_dim": 8, "global_head_dim": 8, "vocab_size_per_layer_input": len(VOCAB),
           "hidden_size_per_layer_input": 4, "num_kv_shared_layers": 0, "final_logit_softcapping": 30.0}

FAMILY_CASES = {
    "apertus1p5_text": {"head_dim": 8},
    "cwm": {**_WINDOW, "head_dim": 8},
    "doge": {"head_dim": 8},
    "exaone": {"head_dim": 8},
    "gemma4_text": _GEMMA4,
    "gemma4_unified_text": _GEMMA4,
    "granite_swa": {**_WINDOW, "logits_scaling": 2.0},
    "helium": {"head_dim": 8},
    "hyperclovax": {"head_dim": 8, "logits_scaling": 0.5},
    "internlm3": {"head_dim": 8},
    "jais2": {"head_dim": 8},
    "lfm3": {"head_dim": 8, "layer_types": ["conv", "full_attention"]},
    "ministral3": {"head_dim": 8},
    "nanochat": {"head_dim": 8},
    "persimmon": {"head_dim": 8},
    "qwen3_5_text": _QWEN_HYBRID,
    "qwen3_5_moe_text": {**_QWEN_HYBRID, **_QWEN_EXPERTS},
    "qwen4_text": _QWEN4,
    "qwen4_moe_text": {**_QWEN4, **_QWEN_EXPERTS, "ple_layer_ids": []},
    "seed_oss": {"head_dim": 8},
    "apertus": {},
    "arcee": {},
    "bamba": {**_MAMBA_HYBRID, "attn_layer_indices": [1]},
    "bitnet": {},
    "bloom": {"n_layer": 2, "n_head": 2},
    "codegen": {**_GPT, "n_embd": 32, "rotary_dim": 8, "n_ctx": 64},
    "cohere": {"logit_scale": 0.5},
    "cohere2": {"logit_scale": 0.5, "sliding_window": 16},
    "ctrl": {**_GPT, "dff": 32},
    "deepseek_v2": _DEEPSEEK,
    "deepseek_v3": _DEEPSEEK,
    "diffllama": {"lambda_std_dev": 0.1, "num_key_value_heads": 2},
    "ernie4_5": {"head_dim": 8},
    "exaone4": {"sliding_window": 16},
    "falcon": {"ffn_hidden_size": 32},
    "falcon_h1": {**_MAMBA_HYBRID, "mamba_d_ssm": 32, "lm_head_multiplier": 0.5},
    "falcon_mamba": {"state_size": 4},
    "flex_olmo": {"num_experts": 4, "num_experts_per_tok": 2},
    "gemma": {"head_dim": 8},
    "gemma3_text": {"head_dim": 8, "sliding_window": 16, "final_logit_softcapping": 30.0,
                    "layer_types": ["sliding_attention", "full_attention"]},
    "gemma3n_text": {"head_dim": 8, "vocab_size_per_layer_input": len(VOCAB),
                     "hidden_size_per_layer_input": 4, "num_kv_shared_layers": 0,
                     "laurel_rank": 4, "activation_sparsity_pattern": [0.0, 0.0],
                     "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 16},
    "glm": {"head_dim": 8},
    "glm4": {"head_dim": 8},
    "glm4_moe": {**_DEEPSEEK, "use_qk_norm": False},
    "gpt_bigcode": _GPT,
    "gpt_neo": {"num_layers": 2, "num_heads": 2, "attention_types": [[["global", "local"], 1]],
                "window_size": 16},
    "gpt_neox_japanese": {},
    "gpt_oss": {"head_dim": 8, "num_local_experts": 4, "num_experts_per_tok": 2,
                "sliding_window": 16, "rope_scaling": None},
    "gptj": {**_GPT, "rotary_dim": 4},
    "granite": {"logits_scaling": 2.0},
    "granitemoe": {"logits_scaling": 2.0, "num_local_experts": 4},
    "granitemoehybrid": {**_MAMBA_HYBRID, "shared_intermediate_size": 16, "num_local_experts": 4,
                         "layer_types": ["mamba", "attention"], "logits_scaling": 2.0},
    "granitemoeshared": {"shared_intermediate_size": 16, "num_local_experts": 4, "logits_scaling": 2.0},
    "jamba": {"num_experts": 4, "attn_layer_period": 2, "attn_layer_offset": 1,
              "use_mamba_kernels": False, "mamba_d_state": 4},
    "lfm2": {"block_multiple_of": 8, "layer_types": ["conv", "full_attention"]},
    "llama4_text": {"head_dim": 8, "intermediate_size_mlp": 32, "num_local_experts": 4,
                    "attention_chunk_size": 8, "no_rope_layers": [1, 0],
                    "moe_layers": [1], "attn_temperature_tuning": False},
    "mamba": {"state_size": 4},
    "mamba2": {"state_size": 4, "num_heads": 4, "head_dim": 8, "n_groups": 1, "chunk_size": 4},
    "ministral": {"head_dim": 8, "sliding_window": 16},
    "mistral": {"head_dim": 8, "sliding_window": 16},
    "modernbert-decoder": {"cls_token_id": 1, "sep_token_id": 2, "local_attention": 16},
    "mpt": {"d_model": 16, "n_heads": 2, "n_layers": 2, "max_seq_len": 64},
    "nemotron": {"head_dim": 8},
    "olmo": {},
    "olmo2": {},
    "olmo3": {"layer_types": ["sliding_attention", "full_attention"], "sliding_window": 16},
    "olmoe": {"num_experts": 4, "num_experts_per_tok": 2},
    "open-llama": {},
    "openai-gpt": _GPT,
    "phi": {},
    "qwen3_next": {"head_dim": 8, "num_experts": 4, "num_experts_per_tok": 2,
                   "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16,
                   "linear_key_head_dim": 4, "linear_value_head_dim": 4,
                   "linear_num_key_heads": 2, "linear_num_value_heads": 2,
                   "layer_types": ["linear_attention", "full_attention"]},
    "recurrent_gemma": {"attention_window_size": 16, "block_types": ["recurrent", "attention"],
                        "lru_width": 16},
    "smollm3": {},
    "stablelm": {"partial_rotary_factor": 0.5},
    "starcoder2": {},
    "vaultgemma": {"head_dim": 8, "sliding_window": 16},
    "xglm": {"d_model": 16, "attention_heads": 2, "ffn_dim": 32, "num_layers": 2},
    "zamba": {"num_hidden_layers": 5, "num_key_value_heads": 2, "attention_hidden_size": 32, "attention_head_dim": 16, "n_mamba_heads": 2,
              "attn_layer_period": 2, "attn_layer_offset": 1, "mamba_d_state": 4,
              "use_mamba_kernels": False},
    "zamba2": {"layers_block_type": ["mamba", "hybrid"], "mamba_d_state": 4,
               "n_mamba_heads": 2, "chunk_size": 4},
}


# These layouts scale, clip or functionally compute the final output.
_REPLAY_ONLY_HEADS = {
    "gemma4_text", "gemma4_unified_text", "granite_swa", "hyperclovax", "nanochat",
    "cohere", "cohere2", "falcon_h1", "gemma3_text", "gemma3n_text", "granite",
    "granitemoe", "granitemoehybrid", "granitemoeshared", "open-llama",
    "recurrent_gemma", "vaultgemma",
}
_INNER_CASES = {
    "apertus1p5_text", "cwm", "doge", "exaone", "gemma4_text", "gemma4_unified_text",
    "granite_swa", "helium", "hyperclovax", "internlm3", "jais2", "lfm3", "ministral3",
    "qwen3_5_text", "qwen4_text", "seed_oss",
    "apertus", "arcee", "bamba", "bitnet", "bloom", "codegen", "cohere", "cohere2",
    "deepseek_v2", "deepseek_v3", "diffllama", "ernie4_5", "exaone4", "falcon_h1",
    "gemma", "gemma3_text", "gemma3n_text", "glm", "glm4", "glm4_moe", "gpt_bigcode",
    "gpt_neo", "gpt_neox_japanese", "gptj", "granite", "jamba", "lfm2", "llama4_text",
    "ministral", "mistral", "modernbert-decoder", "mpt", "nemotron", "olmo", "olmo2",
    "olmo3", "open-llama", "phi", "recurrent_gemma", "smollm3", "stablelm",
    "starcoder2", "vaultgemma", "xglm",
}


def _tiny(family, directory):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    common = {
        "vocab_size": len(VOCAB), "hidden_size": 16, "intermediate_size": 32,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
        "max_position_embeddings": 64, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "attention_dropout": 0.0,
    }
    # Several families alias the same config attribute under two keyword names.
    # Passing both the canonical field and its alias can overwrite the fixture size.
    if family in {"codegen", "ctrl", "gpt_bigcode", "gptj", "openai-gpt"}:
        for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "max_position_embeddings"):
            del common[key]
    elif family in {"gpt_neo", "mpt", "xglm"}:
        del common["num_hidden_layers"]
        del common["num_attention_heads"]
        if family in {"mpt", "xglm"}:
            del common["hidden_size"]
        if family == "mpt":
            del common["max_position_embeddings"]
    if family == "open-llama":
        # Construct an independent reference for the historical decoder:
        # full K/V heads, embedding LayerNorm, tied vocabulary projection.
        common.update(num_key_value_heads=2, tie_word_embeddings=True, rms_norm_eps=1e-6)
    config = CONFIG_MAPPING["llama" if family == "open-llama" else family](**{**common, **FAMILY_CASES[family]})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5129)
        model = transformers.AutoModelForCausalLM.from_config(config).eval()
    if family == "open-llama":
        model.model.embed_layer_norm = torch.nn.LayerNorm(config.hidden_size)
        model.model.embed_tokens.register_forward_hook(lambda _, args, out: model.model.embed_layer_norm(out))
    model.save_pretrained(directory, safe_serialization=True)
    if family == "open-llama":
        config_path = directory / "config.json"
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        saved.pop("rope_parameters", None)
        saved.update(model_type=family, architectures=["OpenLlamaForCausalLM"], num_key_value_heads=1,
                     use_stable_embedding=True, shared_input_output_embedding=True, tie_word_embeddings=False)
        config_path.write_text(json.dumps(saved), encoding="utf-8")
    tokenizer = Tokenizer(WordLevel(VOCAB, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", bos_token="[BOS]", eos_token="[EOS]", pad_token="[UNK]"
    ).save_pretrained(directory)
    return model


def _logits(model, ids):
    parameters = inspect.signature(model.forward).parameters
    kwargs = {"use_cache": False} if "use_cache" in parameters else {}
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids]), return_dict=True, **kwargs).logits[0].float()


@pytest.mark.parametrize("family", FAMILY_CASES)
def test_local_model_loads_verifies_edits_and_undoes(family, tmp_path):
    reference = _tiny(family, tmp_path)
    before = hashes(tmp_path)
    ids = [VOCAB["hello"], VOCAB["the"]]
    target = VOCAB["blue"]
    example = [{"prompt": "hello the", "target": "blue"}]
    expected = _logits(reference, ids)[-1].log_softmax(-1)[target].item()
    held_token = VOCAB["world"]
    reference_pair = _logits(reference, [*ids, target]).log_softmax(-1)
    expected_pair = 0.5 * (reference_pair[-2, target].item() + reference_pair[-1, held_token].item())
    with TensorWorkspace(tmp_path) as workspace:
        runtime = ResearchRuntime(workspace, execution_precision="reference")
        readiness = runtime.compatibility()
        assert readiness["available"], readiness["blockers"]
        assert readiness["synthetic_architecture_tested"]
        assert runtime.verify()["execution_check"]["status"] == "passed"
        baseline = runtime.evaluate(example)["mean_score"]
        assert baseline == pytest.approx(expected, abs=2e-6)
        pair = runtime.evaluate([{"prompt": "hello the", "target": "blue world"}])
        assert pair["mean_score"] == pytest.approx(expected_pair, abs=2e-6)
        assert runtime.predict("hello the", 2)["generated_tokens"] >= 1
        head = runtime.model.get_output_embeddings()
        if family == "open-llama":
            # The native tied layout projects with the embedding weight directly.
            head = runtime.model.model.embed_tokens
        matches = [name for name, parameter in runtime._params.items()
                   if name in runtime._tensor_meta and parameter is head.weight]
        assert len(matches) == 1
        tensor = matches[0]
        weight = runtime._params[tensor]
        row = target
        trace = capture(runtime, ["hello the"])
        options = trace.options(target_id=target)
        assert len(options["choices"]) == 8
        evaluator = HeadEvaluator(runtime, ids, [target])
        if family in _REPLAY_ONLY_HEADS:
            assert options["candidates"] == []
            assert evaluator.eligible_ranges(tensor) == []
        else:
            assert len(options["candidates"]) == 5
            candidate = options["candidates"][0]
            assert candidate["tensor"] == tensor and candidate["eligible"]
            edited_row, col = candidate["indices"]
            assert edited_row == target
            start = row * weight.shape[1] + col
            effect = evaluator.evaluate(tensor, start, start + 1)[0]
            with runtime._temporary_sparse(weight, [(row, col)], [0.0]):
                zeroed = runtime.evaluate(example)["mean_score"]
            assert effect == pytest.approx(zeroed - baseline, abs=2e-6)
        if family in _INNER_CASES:
            layers = available_inner_layers(runtime)
            assert layers
            output = discover_inner(runtime, trace, target, layers[-1])
            assert output["candidates"]
            assert all(row["method"] == "full_model_replay" for row in output["candidates"])
        assert runtime.revision == 0 and workspace.history() == []
        current = weight[row, :].detach().clone()
        coordinate = None
        for col in range(weight.shape[1]):
            with runtime._temporary_sparse(weight, [(row, col)], [current[col].item() + 0.5]):
                modified = runtime.evaluate(example)["mean_score"]
            if abs(modified - baseline) > 1e-6:
                coordinate = col
                break
        assert coordinate is not None
        workspace.edit(tensor, [row, coordinate], current[coordinate].item() + 0.5, 0)
        assert runtime.evaluate(example)["mean_score"] == pytest.approx(modified, abs=1e-6)
        workspace.undo()
        assert runtime.evaluate(example)["mean_score"] == pytest.approx(baseline, abs=1e-6)
        assert hashes(tmp_path) == before



def test_native_auto_adapter_resolution_is_blocked(tmp_path, monkeypatch):
    _tiny("mistral", tmp_path)
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "../other-checkpoint"}), encoding="utf-8"
    )
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        lambda *args, **kwargs: pytest.fail("Adapter metadata reached the AutoModel loader."))
    with TensorWorkspace(tmp_path) as workspace:
        runtime = ResearchRuntime(workspace, execution_precision="reference")
        report = runtime.compatibility()
        assert not report["available"]
        assert "adapter_checkpoint" in {item["code"] for item in report["blockers"]}
        with pytest.raises(ValueError, match="base-model resolution"):
            runtime.verify()


def test_integer_weights_with_stripped_quantization_metadata_are_rejected(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    _tiny("bitnet", tmp_path)
    checkpoint = tmp_path / "model.safetensors"
    tensors = safetensors.load_file(checkpoint)
    tensors["lm_head.weight"] = tensors["lm_head.weight"].to(torch.int8)
    safetensors.save_file(tensors, checkpoint, metadata={"format": "pt"})
    with TensorWorkspace(tmp_path) as workspace:
        runtime = ResearchRuntime(workspace, execution_precision="reference")
        with pytest.raises(ValueError, match="integer or packed data"):
            runtime.verify()
        assert runtime.model is None
