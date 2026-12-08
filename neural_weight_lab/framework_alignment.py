"""Finite-input GPT-2 alignment against the independent legacy TransformerLens.

The optional dependency is deliberately pinned to TransformerLens 2.16.1.
TransformerLens 4 uses a Hugging Face bridge; comparing that wrapper to its
underlying model would provide different evidence. No external SAE is assigned
a verified training coordinate system by this protocol.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path

from . import interpretability as ip
from .runtime import _torch


ALIGNMENT_SCHEMA = "nwl-framework-alignment-v1"
REFERENCE_VERSION = "2.16.1"
REFERENCE_HOOK = "blocks.0.hook_resid_pre"
HF_MODULE = "transformer.drop"
MAX_EXAMPLES = 8
MAX_TOKENS_PER_EXAMPLE = 64
MAX_TOTAL_TOKENS = 256
MAX_PARAMETERS = 160_000_000
MAX_LOGIT_ELEMENTS = 4_194_304
TOLERANCES = {"activation_max_absolute": 1e-5,
              "log_probability_max_absolute": 2e-4,
              "target_score_absolute": 2e-4,
              "noop_max_absolute": 0.0}
INTERVENTION = {"kind": "add", "coordinate": 0, "delta": 0.01,
                "position": "last_prompt_token"}
PROFILES = {
    "raw": {"fold_ln": False, "center_writing_weights": False,
            "center_unembed": False, "fold_value_biases": False,
            "refactor_factored_attn_matrices": False},
    "legacy_centered": {"fold_ln": True, "center_writing_weights": True,
                        "center_unembed": True, "fold_value_biases": True,
                        "refactor_factored_attn_matrices": False},
}


def _json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":"),
                                     default=str).encode()).hexdigest()


def _tensor_digest(items):
    torch = _torch()
    digest = hashlib.sha256()
    for name, tensor in sorted(items):
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        data = memoryview(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
        for offset in range(0, len(data), 1_048_576):
            digest.update(data[offset:offset + 1_048_576])
    return digest.hexdigest()


def _tokenizer_state(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    return _json_digest({
        "class": type(tokenizer).__name__,
        "backend": backend.to_str() if backend is not None else None,
        "init_kwargs": tokenizer.init_kwargs,
        "special_tokens_map": tokenizer.special_tokens_map,
        "added_vocab": tokenizer.get_added_vocab(),
        "padding_side": tokenizer.padding_side,
        "truncation_side": tokenizer.truncation_side,
        "model_max_length": tokenizer.model_max_length,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "add_bos_token": getattr(tokenizer, "add_bos_token", None),
    })


def _state(runtime):
    model = runtime.model
    parameters = list(model.named_parameters(remove_duplicate=False))
    buffers = list(model.named_buffers(remove_duplicate=False))
    patch = runtime.workspace.patch()
    patch.pop("created_at", None)
    return {
        "model_sha256": _tensor_digest(parameters + buffers),
        "gradients_sha256": _tensor_digest([(name, value.grad) for name, value in parameters
                                            if value.grad is not None]),
        "gradient_presence": [name for name, value in parameters if value.grad is not None],
        "requires_grad": [(name, value.requires_grad) for name, value in parameters],
        "training_flags": [(name, module.training) for name, module in model.named_modules()],
        "hooks": [(name, list(module._forward_hooks), list(module._forward_pre_hooks),
                   list(module._backward_hooks), list(module._backward_pre_hooks))
                  for name, module in model.named_modules()],
        "tokenizer_sha256": _tokenizer_state(runtime.tokenizer),
        "config_sha256": _json_digest(model.config.to_dict()),
        "attention_implementation": getattr(model.config, "_attn_implementation", None),
        "revision": runtime.revision,
        "patch_sha256": _json_digest(patch),
        "history_sha256": _json_digest(runtime.workspace.history()),
        "provenance_sha256": _json_digest(runtime.provenance()),
    }


def _validate_request(examples, profiles, prepend_bos):
    if type(prepend_bos) is not bool:
        raise ValueError("prepend_bos must be an explicit boolean")
    if not prepend_bos:
        raise ValueError("This alignment protocol requires prepend_bos=True")
    if profiles is None:
        profiles = list(PROFILES)
    if (not isinstance(profiles, list) or not 1 <= len(profiles) <= len(PROFILES)
            or any(type(name) is not str or name not in PROFILES for name in profiles)
            or len(profiles) != len(set(profiles))):
        raise ValueError("profiles must be a unique list containing raw and/or legacy_centered")
    if not isinstance(examples, list) or not 1 <= len(examples) <= MAX_EXAMPLES:
        raise ValueError(f"Alignment needs between 1 and {MAX_EXAMPLES} examples")
    clean = []
    for item in examples:
        if (not isinstance(item, dict) or not isinstance(item.get("prompt"), str)
                or not isinstance(item.get("target"), str)
                or not item["prompt"] or not item["target"]
                or len(item["prompt"]) + len(item["target"]) > 8192):
            raise ValueError("Every alignment example needs nonempty prompt and target strings totaling at most 8192 characters")
        clean.append({"prompt": item["prompt"], "target": item["target"]})
    return clean, profiles


def _dependencies():
    try:
        version = importlib.metadata.version("transformer-lens")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ValueError("Install neural-weight-lab[alignment] in a compatible environment to run framework alignment") from exc
    if version != REFERENCE_VERSION:
        raise ValueError(f"Framework alignment requires transformer-lens=={REFERENCE_VERSION}; observed {version}")
    try:
        from transformer_lens import HookedTransformer, HookedTransformerConfig
        from transformer_lens.pretrained.weight_conversions.gpt2 import convert_gpt2_weights
    except (ImportError, OSError) as exc:
        raise ValueError("The optional alignment environment cannot import TransformerLens; install the pinned alignment extra") from exc
    return HookedTransformer, HookedTransformerConfig, convert_gpt2_weights


def _validate_model(runtime):
    torch = _torch()
    from transformers import GPT2LMHeadModel
    model = runtime.model
    if type(model) is not GPT2LMHeadModel or runtime._backend != "transformers":
        raise ValueError("Framework alignment supports the local GPT2LMHeadModel implementation only")
    if any(value.device.type != "cpu" or value.dtype != torch.float32 for value in model.parameters()):
        raise ValueError("Framework alignment requires CPU float32 model parameters")
    if sum(value.numel() for value in model.parameters()) > MAX_PARAMETERS:
        raise ValueError(f"Framework alignment is limited to {MAX_PARAMETERS:,} executable parameters")
    if any(module.training for module in model.modules()):
        raise ValueError("Framework alignment requires an already-evaluating model; foreign training flags are not changed")
    for module in model.modules():
        if module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks:
            raise ValueError("Framework alignment requires no preexisting model hooks; foreign hooks are not removed")
    global_hooks = torch.nn.modules.module
    if any(getattr(global_hooks, name, {}) for name in
           ("_global_forward_hooks", "_global_forward_pre_hooks", "_global_backward_hooks", "_global_backward_pre_hooks")):
        raise ValueError("Framework alignment requires no global model hooks")
    cfg = model.config
    if (cfg.add_cross_attention or cfg.reorder_and_upcast_attn or not cfg.scale_attn_weights
            or cfg.scale_attn_by_inverse_layer_idx or cfg.activation_function != "gelu_new"
            or cfg.n_inner not in (None, 4 * cfg.n_embd)
            or cfg.n_embd % cfg.n_head or cfg.n_layer < 1):
        raise ValueError("This GPT-2 configuration is outside the audited alignment contract")
    if runtime.tokenizer is None or runtime.tokenizer.bos_token_id is None:
        raise ValueError("Alignment requires an explicit tokenizer BOS token; EOS fallback is not allowed")
    if model.transformer.drop.p < 0 or type(model.transformer.drop) is not torch.nn.Dropout:
        raise ValueError("The audited HF activation binding requires transformer.drop to be a Dropout module")


def _encode_examples(runtime, examples, prepend_bos):
    # Fast tokenizers change backend padding/truncation settings during encode.
    # Even the HF side uses a copy so those changes cannot escape this protocol.
    tokenizer = copy.deepcopy(runtime.tokenizer)
    encoded, total = [], 0
    for example in examples:
        prompt = tokenizer.encode(example["prompt"], add_special_tokens=False)
        target = tokenizer.encode(example["target"], add_special_tokens=False)
        if not prompt or not target:
            raise ValueError("Alignment prompt and target must each encode to at least one token")
        if prepend_bos:
            prompt = [tokenizer.bos_token_id, *prompt]
        tokens = prompt + target
        if (len(tokens) > min(MAX_TOKENS_PER_EXAMPLE, runtime._context_limit())
                or any(type(token) is not int or not 0 <= token < runtime.model.config.vocab_size for token in tokens)):
            raise ValueError("Alignment token IDs are out of vocabulary or exceed the 64-token/context limit")
        if (len(tokens) - 1) * runtime.model.config.vocab_size > MAX_LOGIT_ELEMENTS:
            raise ValueError("Alignment full-vocabulary logits exceed the 4,194,304-element per-forward limit")
        total += len(tokens)
        if total > MAX_TOTAL_TOKENS:
            raise ValueError(f"Alignment examples exceed {MAX_TOTAL_TOKENS} total tokens")
        encoded.append({"prompt_ids": prompt, "target_ids": target, "input_ids": tokens[:-1]})
    return encoded


def _build_reference(runtime, profile, prepend_bos, dependencies):
    torch = _torch()
    HookedTransformer, HookedTransformerConfig, convert_gpt2_weights = dependencies
    source = runtime.model.config
    cfg = HookedTransformerConfig(
        n_layers=source.n_layer, d_model=source.n_embd, n_ctx=source.n_positions,
        d_head=source.n_embd // source.n_head, n_heads=source.n_head,
        d_mlp=4 * source.n_embd, d_vocab=source.vocab_size, eps=source.layer_norm_epsilon,
        act_fn=source.activation_function, normalization_type="LNPre" if PROFILES[profile]["fold_ln"] else "LN",
        original_architecture="GPT2LMHeadModel", tokenizer_name=None, model_name="local-gpt2-alignment",
        use_attn_scale=True, use_local_attn=False, scale_attn_by_inverse_layer_idx=False,
        init_weights=False, device="cpu", dtype=torch.float32, default_prepend_bos=prepend_bos,
    )
    tokenizer = copy.deepcopy(runtime.tokenizer)
    # TL's upstream BOS helper may reload this copy. Constrain that call to the
    # already-open local directory and forbid both downloads and remote code.
    tokenizer.init_kwargs.update(name_or_path=str(runtime.directory), local_files_only=True,
                                 trust_remote_code=False)
    reference = HookedTransformer(cfg, tokenizer=tokenizer, move_to_device=True)
    converted = convert_gpt2_weights(runtime.model, cfg)
    source_pointers = {value.untyped_storage().data_ptr() for value in runtime.model.parameters()}
    shared = sum(value.untyped_storage().data_ptr() in source_pointers for value in converted.values())
    # The official converter returns views of the HF parameters. Every tensor
    # must be cloned BEFORE fold_ln/centering may mutate the state dictionary.
    isolated = {name: value.detach().clone() for name, value in converted.items()}
    if any(value.untyped_storage().data_ptr() in source_pointers for value in isolated.values()):
        raise RuntimeError("Reference conversion did not isolate source parameter storage")
    del converted
    with torch.no_grad():
        reference.load_and_process_state_dict(isolated, **PROFILES[profile])
    del isolated
    reference.eval()
    if reference.tokenizer is runtime.tokenizer or any(
            value.untyped_storage().data_ptr() in source_pointers for value in reference.parameters()):
        raise RuntimeError("Reference execution unexpectedly shares source state")
    return reference, {"converter_tensors_sharing_source_storage": shared,
                       "all_converted_tensors_cloned_before_processing": True,
                       "reference_parameters_share_source_storage": False,
                       "reference_tokenizer_is_source_object": False}


def _check_token_identity(reference, examples, encoded, prepend_bos):
    for example, expected in zip(examples, encoded):
        prompt = reference.to_tokens(example["prompt"], prepend_bos=prepend_bos,
                                     truncate=False, move_to_device=False)[0].tolist()
        target = reference.to_tokens(example["target"], prepend_bos=False,
                                     truncate=False, move_to_device=False)[0].tolist()
        if prompt != expected["prompt_ids"] or target != expected["target_ids"]:
            raise ValueError("HF and TransformerLens token IDs or BOS policy differ; numerical comparison is invalid")


def _coordinate_map(value, profile):
    return value - value.mean(dim=-1, keepdim=True) if profile == "legacy_centered" else value


def _hf_forward(runtime, encoded, operation, cancel):
    torch = _torch()
    captured = []

    def transform(value):
        captured.append(value.detach().clone())
        if operation == "intervention":
            changed = value.clone()
            changed[0, len(encoded["prompt_ids"]) - 1, INTERVENTION["coordinate"]] += INTERVENTION["delta"]
            return changed
        if operation == "noop":
            return value.clone()
        return None

    ids = torch.tensor([encoded["input_ids"]], dtype=torch.long, device="cpu")
    logits = ip._hooked(runtime, runtime.model.transformer.drop,
                        lambda: runtime._logits(ids), transform, cancel)
    return logits.detach(), captured[0]


def _reference_forward(reference, encoded, profile, operation, cancel):
    torch = _torch()
    captured, calls = [], 0

    def hook(value, hook):
        nonlocal calls
        calls += 1
        ip._check(cancel)
        if calls != 1:
            raise ValueError("The reference residual hook executed more than once")
        captured.append(value.detach().clone())
        if operation == "intervention":
            delta = torch.zeros_like(value)
            delta[0, len(encoded["prompt_ids"]) - 1, INTERVENTION["coordinate"]] = INTERVENTION["delta"]
            return value + _coordinate_map(delta, profile)
        return value.clone() if operation == "noop" else value

    ip._check(cancel)
    ids = torch.tensor([encoded["input_ids"]], dtype=torch.long, device="cpu")
    with torch.no_grad():
        logits = reference.run_with_hooks(ids, fwd_hooks=[(REFERENCE_HOOK, hook)], return_type="logits")
    if calls != 1:
        raise ValueError("The reference residual hook was not executed")
    return logits.detach(), captured[0]


def _max_absolute(left, right):
    torch = _torch()
    if left.shape != right.shape or not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("Framework comparison requires identically shaped finite tensors")
    return float((left - right).abs().max())


def _target_score(log_probabilities, encoded):
    torch = _torch()
    target = torch.tensor(encoded["target_ids"], dtype=torch.long)
    return float(log_probabilities[0, len(encoded["prompt_ids"]) - 1:, :].gather(1, target[:, None]).mean())


def _source_identity(dependencies):
    import transformer_lens
    from transformer_lens import utils
    HookedTransformer, HookedTransformerConfig, convert_gpt2_weights = dependencies
    sources = {}
    package = Path(transformer_lens.__file__).resolve().parent
    for obj in (HookedTransformer, HookedTransformerConfig, convert_gpt2_weights, utils):
        path = Path(inspect.getfile(obj)).resolve()
        sources[str(path.relative_to(package))] = hashlib.sha256(path.read_bytes()).hexdigest()
    all_sources = {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(package.rglob("*.py"))}
    return {"package": "transformer-lens", "version": REFERENCE_VERSION,
            "implementation": "independent_legacy_HookedTransformer",
            "source_files_sha256": sources,
            "python_source_tree_sha256": _json_digest(all_sources),
            "python_source_file_count": len(all_sources),
            "versions": {name: importlib.metadata.version(name)
                         for name in ("torch", "transformers", "numpy", "tokenizers", "transformer-lens")}}


def verify_framework_alignment(runtime, examples, profiles=None, prepend_bos=True, cancel=None):
    """Compare supported local HF GPT-2 execution with pinned TransformerLens.

    Bounds and numerical tolerances are fixed, not fitting parameters. This
    function neither imports nor promotes an SAE artifact. It measures only the
    supplied finite inputs and the two explicitly named preprocessing profiles.
    Existing model hooks/training mode are rejected rather than overwritten.
    The caller must serialize access to this runtime, as for other experiments.
    """
    examples, profiles = _validate_request(examples, profiles, prepend_bos)
    torch = _torch()
    outer_rng = torch.random.get_rng_state().clone()
    result, preservation = None, None
    # Loading a runtime or constructing a reference can initialize tensors.
    # Scope the entire operation so even errors/cancellation preserve CPU RNG.
    with torch.random.fork_rng(devices=[]):
        ip._check(cancel)
        dependencies = _dependencies()
        runtime._ensure_model()
        _validate_model(runtime)
        before = _state(runtime)
        try:
            encoded = _encode_examples(runtime, examples, prepend_bos)
            source_identity = _source_identity(dependencies)
            records = []
            for profile in profiles:
                ip._check(cancel)
                reference, ownership = _build_reference(runtime, profile, prepend_bos, dependencies)
                try:
                    _check_token_identity(reference, examples, encoded, prepend_bos)
                    rows = []
                    for index, tokens in enumerate(encoded):
                        ip._check(cancel)
                        hf_logits, hf_activation = _hf_forward(runtime, tokens, "baseline", cancel)
                        tl_logits, tl_activation = _reference_forward(reference, tokens, profile, "baseline", cancel)
                        hf_logp, tl_logp = torch.log_softmax(hf_logits, -1), torch.log_softmax(tl_logits, -1)
                        hf_score, tl_score = _target_score(hf_logp, tokens), _target_score(tl_logp, tokens)
                        hf_noop, _ = _hf_forward(runtime, tokens, "noop", cancel)
                        tl_noop, _ = _reference_forward(reference, tokens, profile, "noop", cancel)
                        hf_changed, _ = _hf_forward(runtime, tokens, "intervention", cancel)
                        tl_changed, _ = _reference_forward(reference, tokens, profile, "intervention", cancel)
                        hf_changed_logp = torch.log_softmax(hf_changed, -1)
                        tl_changed_logp = torch.log_softmax(tl_changed, -1)
                        hf_changed_score = _target_score(hf_changed_logp, tokens)
                        tl_changed_score = _target_score(tl_changed_logp, tokens)
                        metrics = {
                            "activation_max_absolute": _max_absolute(_coordinate_map(hf_activation, profile), tl_activation),
                            "log_probability_max_absolute": _max_absolute(hf_logp, tl_logp),
                            "target_score_absolute": abs(hf_score - tl_score),
                            "hf_noop_max_absolute": _max_absolute(hf_logits, hf_noop),
                            "reference_noop_max_absolute": _max_absolute(tl_logits, tl_noop),
                            "intervention_log_probability_max_absolute": _max_absolute(hf_changed_logp, tl_changed_logp),
                            "intervention_target_score_absolute": abs(hf_changed_score - tl_changed_score),
                        }
                        passed = (metrics["activation_max_absolute"] <= TOLERANCES["activation_max_absolute"]
                                  and metrics["log_probability_max_absolute"] <= TOLERANCES["log_probability_max_absolute"]
                                  and metrics["target_score_absolute"] <= TOLERANCES["target_score_absolute"]
                                  and metrics["hf_noop_max_absolute"] == 0
                                  and metrics["reference_noop_max_absolute"] == 0
                                  and metrics["intervention_log_probability_max_absolute"] <= TOLERANCES["log_probability_max_absolute"]
                                  and metrics["intervention_target_score_absolute"] <= TOLERANCES["target_score_absolute"])
                        rows.append({"example_index": index, "passed": passed, "metrics": metrics,
                                     "hf_target_score": hf_score, "reference_target_score": tl_score,
                                     "hf_intervention_score_change": hf_changed_score - hf_score,
                                     "reference_intervention_score_change": tl_changed_score - tl_score,
                                     "raw_hf_vs_reference_activation_max_absolute": _max_absolute(hf_activation, tl_activation)})
                    records.append({"name": profile, "processing": dict(PROFILES[profile]),
                                    "coordinate_map": "x - mean(x, last_axis)" if profile == "legacy_centered" else "identity",
                                    "ownership": ownership, "passed": all(row["passed"] for row in rows), "examples": rows})
                finally:
                    del reference
                    gc.collect()
            result = {
                "schema": ALIGNMENT_SCHEMA, "status": "passed" if all(item["passed"] for item in records) else "failed",
                "example_count": len(examples), "examples_sha256": _json_digest(examples),
                "hf_module": HF_MODULE, "reference_hook": REFERENCE_HOOK,
                "hf_attention_implementation": getattr(runtime.model.config, "_attn_implementation", None),
                "tokenization": {"prepend_bos": prepend_bos, "bos_token_id": runtime.tokenizer.bos_token_id,
                                 "prompt_and_target_encoded_separately": True, "exact_ids_equal": True,
                                 "truncation": False, "padding": "single_sequence_only",
                                 "examples": [{"prompt_tokens": len(item["prompt_ids"]),
                                               "target_tokens": len(item["target_ids"]),
                                               "token_ids_sha256": _json_digest(item)} for item in encoded]},
                "bounds": {"max_examples": MAX_EXAMPLES, "max_tokens_per_example": MAX_TOKENS_PER_EXAMPLE,
                           "max_total_tokens": MAX_TOTAL_TOKENS, "max_parameters": MAX_PARAMETERS,
                           "max_logit_elements_per_forward": MAX_LOGIT_ELEMENTS,
                           "device": "cpu", "dtype": "float32"},
                "tolerances": dict(TOLERANCES), "intervention": dict(INTERVENTION),
                "reference": source_identity, "profiles": records, "model_identity": ip._identity(runtime),
                "sae_training_coordinate_system_verified": False, "external_sae_training_overlap": None,
                "limitations": [
                    "Finite supplied inputs and a fixed coordinate intervention; this is not a proof for all inputs or edits.",
                    "Both references use the same HF checkpoint values; execution implementations are separate.",
                    "Raw and centered profiles are explicit alternatives; source SAE training preprocessing remains unknown.",
                    "No imported SAE artifact binding or feature meaning is promoted by this result.",
                ],
            }
        finally:
            after = _state(runtime)
            preservation = {key: before[key] == after[key] for key in before}
            if not all(preservation.values()):
                changed = [key for key, unchanged in preservation.items() if not unchanged]
                raise RuntimeError(f"Framework alignment detected changed source state: {', '.join(changed)}")
    result["preservation"] = {**preservation, "cpu_rng": torch.equal(outer_rng, torch.random.get_rng_state()),
                              "scope": "loaded runtime, tokenizer, workspace, gradients, hooks, and CPU RNG"}
    return result
