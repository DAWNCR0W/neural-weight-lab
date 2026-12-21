"""Metadata-only readiness reports for local, checkpoint-backed execution.

Passing preflight does not prove model compatibility. Exact parameter binding
and a real forward pass are separate, explicit checks performed by the runtime.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
from functools import lru_cache

SCHEMA = "nwl-model-compatibility-v1"
MAX_CONFIG_BYTES = 1_048_576
_FLOAT_STORAGE_NAMES = {
    "F16": "float16", "BF16": "bfloat16", "F32": "float32", "F64": "float64",
    "float16": "float16", "bfloat16": "bfloat16", "float32": "float32", "float64": "float64",
}
FLOAT_DTYPES = set(_FLOAT_STORAGE_NAMES)
EXECUTION_DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}
INTEGER_DTYPES = {"BOOL", "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64",
                  "bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
# This eligibility list describes text-only, decoder execution paths. The
# installed AutoModel mapping must also contain the family. It is not a claim
# that every pretrained checkpoint or every optional kernel was validated.
TEXT_CAUSAL_TYPES = frozenset({
    "apertus", "apertus1p5_text", "arcee", "aria_text", "bamba", "biogpt", "bitnet", "bloom", "code_llama",
    "codegen", "cohere", "cohere2", "cpmant", "ctrl", "cwm", "dbrx", "deepseek_v2", "deepseek_v3",
    "diffllama", "doge", "dots1", "ernie4_5", "ernie4_5_moe", "exaone", "exaone4", "falcon", "falcon_h1",
    "falcon_mamba", "flex_olmo", "gemma", "gemma2", "gemma3_text", "gemma3n_text", "gemma4_text",
    "gemma4_unified_text", "glm", "glm4", "glm4_moe", "gpt-sw3", "gpt2", "gpt_bigcode", "gpt_neo",
    "gpt_neox", "gpt_neox_japanese", "gpt_oss", "gptj", "granite", "granite_swa", "granitemoe",
    "granitemoehybrid", "granitemoeshared", "helium", "hunyuan_v1_dense", "hunyuan_v1_moe", "hyperclovax",
    "internlm3", "jais2", "jamba", "jetmoe", "lfm2", "lfm3", "llama", "llama4_text", "longcat_flash",
    "mamba", "mamba2", "minimax", "ministral", "ministral3", "mistral", "mixtral", "modernbert-decoder",
    "mpt", "nanochat", "nemotron", "olmo", "olmo2", "olmo3", "olmoe", "open-llama", "openai-gpt", "opt",
    "persimmon", "phi", "phi3", "phimoe", "qwen2", "qwen2_moe", "qwen3", "qwen3_5_moe_text",
    "qwen3_5_text", "qwen3_moe", "qwen3_next", "qwen4_moe_text", "qwen4_text", "recurrent_gemma", "rwkv",
    "seed_oss", "smollm3", "stablelm", "starcoder2", "transfo-xl", "vaultgemma", "xglm", "xlstm", "zamba",
    "zamba2",
})
SYNTHETICALLY_TESTED_FAMILIES = frozenset({
    "apertus", "apertus1p5_text", "arcee", "bamba", "bitnet", "bloom", "codegen", "cohere", "cohere2",
    "ctrl", "cwm", "deepseek_v2", "deepseek_v3", "diffllama", "doge", "ernie4_5", "exaone", "exaone4",
    "falcon", "falcon_h1", "falcon_mamba", "flex_olmo", "gemma", "gemma2", "gemma3_text", "gemma3n_text",
    "gemma4_text", "gemma4_unified_text", "glm", "glm4", "glm4_moe", "gpt2", "gpt_bigcode", "gpt_neo",
    "gpt_neox", "gpt_neox_japanese", "gpt_oss", "gptj", "granite", "granite_swa", "granitemoe",
    "granitemoehybrid", "granitemoeshared", "helium", "hyperclovax", "internlm3", "jais2", "jamba", "lfm2",
    "lfm3", "llama", "llama4_text", "mamba", "mamba2", "ministral", "ministral3", "mistral", "mixtral",
    "modernbert-decoder", "mpt", "nanochat", "nemotron", "olmo", "olmo2", "olmo3", "olmoe", "open-llama",
    "openai-gpt", "opt", "persimmon", "phi", "phi3", "qwen2", "qwen2_moe", "qwen3", "qwen3_5_moe_text",
    "qwen3_5_text", "qwen3_moe", "qwen3_next", "qwen4_moe_text", "qwen4_text", "recurrent_gemma",
    "seed_oss", "smollm3", "stablelm", "starcoder2", "vaultgemma", "xglm", "zamba", "zamba2",
})
EXECUTION_CAPABILITIES = [
    "predict", "evaluate", "sensitivity", "rank", "ablate", "activations", "decompose", "optimize",
    "directional_sensitivity", "optimize_guarded", "resource_estimate",
]


def _dependency(module, distribution=None):
    try:
        installed = importlib.util.find_spec(module) is not None
    except (ValueError, ImportError, ModuleNotFoundError):
        installed = False
    version = None
    if installed:
        try:
            version = importlib.metadata.version(distribution or module)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"installed": installed, "version": version}


@lru_cache(maxsize=1)
def _native_causal_types():
    # The registry contains class names, not allocated models or Hub content.
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    supported = set(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES)
    if "llama" in supported:
        supported.add("open-llama")  # local compatibility adapter
    return frozenset(supported)


def read_config(path):
    if path.stat().st_size > MAX_CONFIG_BYTES:
        raise ValueError(f"{path.name} exceeds the 1 MiB configuration limit")
    with path.open("rb") as stream:
        payload = stream.read(MAX_CONFIG_BYTES + 1)
    if len(payload) > MAX_CONFIG_BYTES:
        raise ValueError(f"{path.name} exceeds the 1 MiB configuration limit")
    value = json.loads(payload.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def runtime_parameter_limit():
    try:
        text = os.getenv("NWL_MAX_RUNTIME_PARAMETERS", "100000000")
        value = int(text)
        if value <= 0 or value > 2**63 - 1:
            raise ValueError
    except (ValueError, TypeError) as exc:
        raise ValueError("NWL_MAX_RUNTIME_PARAMETERS must be a positive integer no greater than 2^63 - 1") from exc
    return value


def execution_dtype(storage_dtypes, mode):
    """Resolve execution precision from actual stored dtypes without Torch."""
    floating = {_FLOAT_STORAGE_NAMES[value] for value in storage_dtypes if value in FLOAT_DTYPES}
    if mode == "reference":
        return "float64" if "float64" in floating else "float32"
    if mode != "native":
        raise ValueError("NWL_EXECUTION_DTYPE must be reference or native.")
    if len(floating) != 1:
        listed = ", ".join(sorted(floating)) or "none"
        raise ValueError(
            f"NWL_EXECUTION_DTYPE=native requires one uniform floating-point storage dtype; found {listed}."
        )
    return next(iter(floating))


def model_context_limit(config):
    """Use explicit positive limits, never a tokenizer's huge sentinel value."""
    values = [config.get(key) for key in ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length", "n_ctx")]
    known = [value for value in values if type(value) is int and 0 < value < 2**53]
    return min(known) if known else None


def inspect_compatibility(runtime, *, max_tokens=512):
    summary = runtime.workspace.summary()
    blockers, warnings = [], []

    def block(code, message, action):
        blockers.append({"code": code, "message": message, "action": action})

    def warn(code, message):
        warnings.append({"code": code, "message": message})

    dependencies = {"torch": _dependency("torch"), "transformers": _dependency("transformers"),
                    "transformer_lens": _dependency("transformer_lens", "transformer-lens")}
    result = {
        "schema": SCHEMA, "status": "inspection_only", "available": False,
        "backend": None, "model_type": "checkpoint-only", "architectures": [], "demo": False,
        "parameters": summary["parameters"], "revision": summary["revision"],
        "storage_dtypes": sorted({meta["dtype"] for meta in runtime._tensor_meta.values()}),
        "compute_dtype": runtime._execution_dtype_name, "execution_precision": runtime._execution_precision,
        "dependencies": dependencies,
        "blockers": blockers, "warnings": warnings, "capabilities": ["decompose"],
        "context": {"model_limit": None, "runtime_limit": max_tokens, "effective_limit": max_tokens},
        "device": None, "resources": None, "execution_check": None,
        "scope": "Metadata preflight does not allocate a model, read tensor values, execute tokenizer code, or download files. Ready to load is not a successful execution check.",
        "validation_scope": "Synthetic architecture tests cover bounded CPU float32 fixtures; pretrained checkpoint, GPU, kernel and model-quality validation require separate evidence.",
        "synthetic_architecture_tested": False,
        "tokenization": {"mode": "raw_text", "chat_template_applied": False, "prompt_target": "encoded_separately"},
    }
    try:
        runtime._check_provenance()
    except (OSError, ValueError) as exc:
        tokenizer_error = (getattr(runtime, "_tokenizer_assets_error", None)
                           or getattr(runtime, "_initial_tokenizer_assets_error", None))
        if tokenizer_error:
            block("invalid_tokenizer_assets", str(exc), "Place declared tokenizer data in regular files beside tokenizer_config.json, use direct filenames, and reopen the checkpoint.")
        else:
            block("metadata_changed", str(exc), "Reopen the checkpoint to establish its current metadata identity.")
    if not dependencies["torch"]["installed"]:
        block("missing_torch", "PyTorch is not installed.", "Install the research extra to run local inference and gradient experiments.")
    config, demo = {}, runtime.directory / "nwl_model.json"
    hf_config = runtime.directory / "config.json"
    if demo.is_file():
        try:
            config = read_config(demo)
            if config.get("format") != "nwl-char-mlp-v1":
                block("unsupported_demo", "Unsupported demo model format.", "Use the built-in demo or a complete supported local causal checkpoint.")
            else:
                result.update(backend="torch-demo", model_type="tiny-char-mlp", demo=True)
                vocabulary = config.get("vocabulary")
                valid_vocab = (isinstance(vocabulary, list) and 4 <= len(vocabulary) <= 65_536
                               and all(isinstance(x, str) for x in vocabulary)
                               and vocabulary[:4] == ["<pad>", "<bos>", "<unk>", "<eos>"]
                               and len(set(vocabulary)) == len(vocabulary))
                valid_shape = all(type(config.get(key)) is int and 1 <= config[key] <= maximum
                                  for key, maximum in (("context_length", 128), ("embedding_dim", 256), ("hidden_dim", 4096)))
                if not valid_vocab or not valid_shape:
                    block("invalid_demo", "Invalid demo vocabulary or dimensions.", "Recreate the built-in demo in a new directory.")
                result["context"]["sliding_window"] = config.get("context_length") if valid_shape else None
                result["tokenization"] = {"mode": "characters", "chat_template_applied": False, "prompt_target": "encoded_separately"}
                warn("synthetic_demo", "The offline character demo demonstrates software behavior, not pretrained language ability.")
        except (ValueError, OSError) as exc:
            block("invalid_config", str(exc), "Repair the demo configuration and reopen the checkpoint.")
    elif hf_config.is_file():
        result["backend"] = "transformers"
        try:
            config = read_config(hf_config)
        except (ValueError, OSError) as exc:
            block("invalid_config", str(exc), "Provide a valid local config.json and reopen the checkpoint.")
        family = config.get("model_type")
        result["model_type"] = family if isinstance(family, str) and len(family) <= 128 else "unknown"
        architectures = config.get("architectures", [])
        result["architectures"] = [item for item in architectures[:16] if isinstance(item, str) and len(item) <= 128] if isinstance(architectures, list) else []
        result["synthetic_architecture_tested"] = family in SYNTHETICALLY_TESTED_FAMILIES if isinstance(family, str) else False
        if runtime._source_is_file and runtime._source_name != "model.safetensors":
            block("incomplete_source", "Hugging Face execution requires the checkpoint directory or its exact model.safetensors file.", "Open the complete checkpoint directory; custom single files remain available for weight inspection.")
        elif runtime._source_is_file and (runtime.directory / "model.safetensors.index.json").is_file():
            block("single_shard", "A single shard is not a complete executable model.", "Open the checkpoint directory containing its index and every shard.")
        if config.get("is_encoder_decoder") or config.get("vision_config") is not None or config.get("audio_config") is not None:
            block("unsupported_architecture", "This runtime requires a text-only decoder checkpoint.", "Use a supported text causal model; encoder-decoder and multimodal checkpoints remain inspection-only.")
        elif not isinstance(family, str) or family not in TEXT_CAUSAL_TYPES:
            block("unsupported_architecture", "The checkpoint is not a recognized native text-only causal architecture.", "Use a supported native Transformers causal model. Custom remote model code is disabled.")
        if config.get("use_bidirectional_attention") == "all" or config.get("is_causal") is False:
            block("noncausal_attention", "This decoder is configured for bidirectional attention.",
                  "Use a causal decoder so future target tokens cannot affect earlier predictions.")
        if family == "open-llama":
            if config.get("rope_scaling") is not None or config.get("rope_parameters") is not None:
                block("unsupported_rotary_positions", "OpenLlama execution requires standard rotary positions.",
                      "Use a checkpoint with standard rotary positions or inspect its weights without execution.")
            warn("legacy_decoder", "This OpenLlama checkpoint uses the local compatibility adapter based on native Llama blocks.")
        if config.get("quantization_config") is not None or config.get("load_in_4bit") or config.get("load_in_8bit"):
            block("quantized_execution", "Packed or configured quantized model execution is unsupported.", "Open Convert models to check support for this packing, or use a standalone floating-point checkpoint.")
        integer_weights = [name for name, meta in runtime._tensor_meta.items()
                           if name.endswith(".weight") and meta["dtype"] in INTEGER_DTYPES]
        if integer_weights:
            block("integer_weight_storage", f"{integer_weights[0]} stores integer or packed data.",
                  "Open a standalone checkpoint with floating-point weights.")
        adapter_path = runtime.directory / "adapter_config.json"
        if adapter_path.exists() or adapter_path.is_symlink():
            block("adapter_checkpoint", "Automatic adapter and base-model resolution are disabled.",
                  "Provide a standalone checkpoint with any desired adapter merged and saved separately.")
        if not dependencies["transformers"]["installed"]:
            block("missing_transformers", "Transformers is not installed.", "Install the research extra to execute a local Hugging Face causal model.")
        else:
            try:
                if isinstance(family, str) and family in TEXT_CAUSAL_TYPES and family not in _native_causal_types():
                    block("missing_native_architecture", f"The installed Transformers version has no native causal implementation for {family}.", "Install a compatible Transformers version within the package's supported dependency range, or use another checkpoint.")
            except (ImportError, RuntimeError, AttributeError) as exc:
                block("broken_transformers", f"The native Transformers registry could not be loaded: {exc}", "Repair the research dependencies in a clean environment.")
        files = {path.name for path in runtime.directory.iterdir() if path.is_file()}
        tokenizer_files = sorted(name for name in files if name in {"tokenizer.json", "vocab.txt", "vocab.json", "merges.txt"}
                                 or name.endswith((".model", ".tiktoken")))
        result["tokenizer_files"] = tokenizer_files
        # tokenizer_config.json alone can contain a tokenizer class or special
        # tokens, but does not establish the presence of vocabulary/model data.
        tokenizer_config = runtime.directory / "tokenizer_config.json"
        if tokenizer_config.is_file():
            try:
                token_config = read_config(tokenizer_config)
                for key in ("tokenizer_file", "vocab_file", "merges_file"):
                    name = token_config.get(key)
                    if isinstance(name, str) and name in files and name not in tokenizer_files:
                        tokenizer_files.append(name)
                versions = token_config.get("fast_tokenizer_files", [])
                if isinstance(versions, list):
                    tokenizer_files.extend(name for name in versions if isinstance(name, str)
                                           and name in files and name not in tokenizer_files)
                tokenizer_files.sort()
            except (ValueError, OSError) as exc:
                block("invalid_tokenizer_config", str(exc), "Repair tokenizer_config.json using the checkpoint's original tokenizer metadata.")
        if not any(name != "merges.txt" for name in tokenizer_files):
            block("missing_tokenizer", "No local tokenizer vocabulary or serialized tokenizer was found.", "Place the model's tokenizer files beside config.json. No files will be downloaded automatically.")
        if config.get("auto_map"):
            warn("custom_code_ignored", "Custom auto_map implementations are not executed; only the installed native architecture is eligible.")
        if not isinstance(family, str) or family not in SYNTHETICALLY_TESTED_FAMILIES:
            warn("unvalidated_family", "This family has no dedicated synthetic integration case in this release. Run the explicit execution check before analysis.")
        limit = model_context_limit(config)
        result["context"].update(model_limit=limit, effective_limit=min(max_tokens, limit) if limit else max_tokens)
        if limit is None:
            warn("unknown_context", "The configuration has no recognized positive context limit; the application token cap still applies.")
        warn("raw_text", "Inputs are raw text. Chat templates and instruction formatting are not added automatically; prompt and target are tokenized separately.")
        if runtime._execution_precision == "reference":
            warn("reference_precision", "Floating checkpoint tensors execute in float32, or float64 when any source tensor is F64. Editing still rounds to each tensor's stored dtype.")
    else:
        block("missing_config", "Inference needs nwl_model.json or a local Hugging Face config.json and tokenizer.", "Open a complete supported local model directory or start the offline demo.")
    unsupported = set(result["storage_dtypes"]) - FLOAT_DTYPES - INTEGER_DTYPES
    if unsupported:
        block("unsupported_dtype", "Unsupported execution storage dtype: " + ", ".join(sorted(unsupported)), "Use supported unquantized floating-point tensors. Inspection availability depends on the tensor format.")
    if runtime._execution_dtype_error:
        block("invalid_execution_precision", runtime._execution_dtype_error,
              "Restart with NWL_EXECUTION_DTYPE=reference, or use native with a uniform floating-point checkpoint.")
    elif runtime._execution_precision == "native":
        warn("native_precision", f"Native execution keeps stored floating-point parameters in {runtime._execution_dtype_name}. "
             "Operators can accumulate at a different precision. Run the execution check on the intended device.")
    try:
        limit = runtime_parameter_limit()
        if summary["parameters"] > limit:
            block("parameter_limit", f"Runtime limit is {limit:,} parameters; this checkpoint stores {summary['parameters']:,} scalar values.", "Use a smaller model or set --max-runtime-parameters / NWL_MAX_RUNTIME_PARAMETERS only with sufficient measured memory capacity.")
        if runtime._execution_dtype_error is None:
            resources = runtime.resource_estimate()
            result["resources"], result["device"] = resources, resources["device"]
            if not resources["within_configured_budget"]:
                block("memory_budget", "Known model buffers exceed NWL_MEMORY_BUDGET_MB.", "Use a smaller model or set --memory-budget-mb / NWL_MEMORY_BUDGET_MB with additional allowance for activations and loading temporaries.")
            if resources["cuda"] and not resources["cuda"]["available"]:
                block("device_unavailable", resources["cuda"]["reason"], "Use --device cpu / NWL_DEVICE=cpu or a working CUDA device.")
        if result["device"] == "mps" and dependencies["torch"]["installed"]:
            import torch
            if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available():
                block("device_unavailable", "MPS is unavailable in this PyTorch installation or device environment.", "Use --device cpu / NWL_DEVICE=cpu or a working MPS device.")
            elif runtime._execution_dtype_name == "float64":
                block("unsupported_device_dtype", "MPS does not support this runtime's float64 execution policy.", "Use NWL_DEVICE=cpu for an F64 checkpoint.")
            elif runtime._execution_dtype_name == "bfloat16" and not torch.backends.mps.is_macos_or_newer(14, 0):
                block("unsupported_device_dtype", "MPS bfloat16 execution requires macOS 14 or later.",
                      "Use NWL_DEVICE=cpu or restart with NWL_EXECUTION_DTYPE=reference.")
    except (ValueError, OSError, RuntimeError, AssertionError) as exc:
        block("invalid_resources", str(exc), "Correct the device, parameter limit or memory budget configuration and retry.")
    loaded = runtime.model is not None and runtime._loaded_revision == runtime.revision
    result["available"] = not blockers and result["backend"] is not None
    if result["available"]:
        result["status"] = "loaded" if loaded else "ready_to_load"
        result["capabilities"] = list(EXECUTION_CAPABILITIES)
    if loaded and getattr(runtime, "_execution_check", None) and runtime._execution_check["revision"] == runtime.revision:
        result["execution_check"] = dict(runtime._execution_check)
    if getattr(runtime, "_last_load_error", None):
        result["last_load_error"] = runtime._last_load_error
    available = result["available"]
    reason = blockers[0]["message"] if blockers else "Metadata preflight passed; exact runtime checks still apply."
    framework = (available and result["model_type"] == "gpt2" and result["device"] == "cpu"
                 and result["compute_dtype"] == "float32" and dependencies["transformer_lens"]["version"] == "2.16.1")
    editable = any(meta["dtype"] in FLOAT_DTYPES for meta in runtime._tensor_meta.values())
    result["operations"] = {
        "inspect": {"available": True, "reason": "Checkpoint metadata and supported tensor values are available without inference."},
        "edit": {"available": editable, "reason": "Only supported floating-point tensors can be edited; integer and boolean tensors are read-only."},
        "export": {"available": True, "reason": "Export writes a separate checkpoint and preserves original source files."},
        "inference": {"available": available, "reason": reason},
        "research": {"available": available, "reason": reason + " Each analysis has additional tensor, input and memory limits."},
        "certificate": {"available": available and result["demo"], "reason": "Exact affine certificates are restricted to the built-in demo's fixed-activation output head."},
        "framework_alignment": {"available": framework, "reason": "Requires local GPT-2 on CPU in float32 and the optional pinned alignment dependencies; the protocol has further token and model-size limits."},
    }
    return result
