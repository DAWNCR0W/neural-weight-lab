"""Calculate independent output-weight zeroing from a captured linear head."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .atlas_gradient import MAX_TOKENS, _bindings, _read_chunk, _storage_key, measure
from .influence_discovery import _assert_safe_to_trace
from .influence_probe import _encode_examples, _forward
from .prompting import _preserve_rng
from .runtime import _NonFiniteScoreError, _torch

# These installed causal classes use the final projection as their logits.
# Fixed casts are listed separately so a cast from FP64 fails closed.
_LINEAR_HEAD_CLASSES = {
    "apertus1p5_text": "Apertus1p5TextForCausalLM",
    "cwm": "CwmForCausalLM",
    "doge": "DogeForCausalLM",
    "exaone": "LlamaForCausalLM",
    "helium": "HeliumForCausalLM",
    "internlm3": "LlamaForCausalLM",
    "jais2": "Jais2ForCausalLM",
    "lfm3": "Lfm3ForCausalLM",
    "ministral3": "Ministral3ForCausalLM",
    "persimmon": "PersimmonForCausalLM",
    "qwen3_5_text": "Qwen3_5ForCausalLM",
    "qwen3_5_moe_text": "Qwen3_5MoeForCausalLM",
    "qwen4_text": "Qwen4ForCausalLM",
    "qwen4_moe_text": "Qwen4MoeForCausalLM",
    "seed_oss": "SeedOssForCausalLM",
    "apertus": "ApertusForCausalLM",
    "arcee": "ArceeForCausalLM",
    "bamba": "BambaForCausalLM",
    "bitnet": "BitNetForCausalLM",
    "bloom": "BloomForCausalLM",
    "code_llama": "LlamaForCausalLM",
    "codegen": "CodeGenForCausalLM",
    "ctrl": "CTRLLMHeadModel",
    "deepseek_v2": "DeepseekV2ForCausalLM",
    "deepseek_v3": "DeepseekV3ForCausalLM",
    "diffllama": "DiffLlamaForCausalLM",
    "ernie4_5": "Ernie4_5ForCausalLM",
    "exaone4": "Exaone4ForCausalLM",
    "falcon": "FalconForCausalLM",
    "falcon_mamba": "FalconMambaForCausalLM",
    "flex_olmo": "FlexOlmoForCausalLM",
    "gemma": "GemmaForCausalLM",
    "glm": "GlmForCausalLM",
    "glm4": "Glm4ForCausalLM",
    "glm4_moe": "Glm4MoeForCausalLM",
    "gpt-sw3": "GPT2LMHeadModel",
    "gpt2": "GPT2LMHeadModel",
    "gpt_bigcode": "GPTBigCodeForCausalLM",
    "gpt_neo": "GPTNeoForCausalLM",
    "gpt_neox": "GPTNeoXForCausalLM",
    "gpt_neox_japanese": "GPTNeoXJapaneseForCausalLM",
    "gpt_oss": "GptOssForCausalLM",
    "gptj": "GPTJForCausalLM",
    "jamba": "JambaForCausalLM",
    "lfm2": "Lfm2ForCausalLM",
    "llama": "LlamaForCausalLM",
    "llama4_text": "Llama4ForCausalLM",
    "mamba": "MambaForCausalLM",
    "mamba2": "Mamba2ForCausalLM",
    "ministral": "MinistralForCausalLM",
    "mistral": "MistralForCausalLM",
    "mixtral": "MixtralForCausalLM",
    "modernbert-decoder": "ModernBertDecoderForCausalLM",
    "mpt": "MptForCausalLM",
    "nemotron": "NemotronForCausalLM",
    "olmo": "OlmoForCausalLM",
    "olmo2": "Olmo2ForCausalLM",
    "olmo3": "Olmo3ForCausalLM",
    "olmoe": "OlmoeForCausalLM",
    "openai-gpt": "OpenAIGPTLMHeadModel",
    "opt": "OPTForCausalLM",
    "phi": "PhiForCausalLM",
    "phi3": "Phi3ForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
    "qwen2_moe": "Qwen2MoeForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
    "qwen3_moe": "Qwen3MoeForCausalLM",
    "qwen3_next": "Qwen3NextForCausalLM",
    "smollm3": "SmolLM3ForCausalLM",
    "stablelm": "StableLmForCausalLM",
    "starcoder2": "Starcoder2ForCausalLM",
    "xglm": "XGLMForCausalLM",
    "zamba": "ZambaForCausalLM",
    "zamba2": "Zamba2ForCausalLM",
}
_NATIVE_MODULE_NAMES = {
    "apertus1p5_text": "apertus1p5", "exaone": "llama", "internlm3": "llama",
    "qwen3_5_text": "qwen3_5", "qwen3_5_moe_text": "qwen3_5_moe",
    "qwen4_text": "qwen4", "qwen4_moe_text": "qwen4_moe",
    "code_llama": "llama", "gpt-sw3": "gpt2", "llama4_text": "llama4",
    "modernbert-decoder": "modernbert_decoder", "openai-gpt": "openai",
}
_FP32_OUTPUT_CASTS = frozenset({"codegen", "falcon_mamba", "gptj", "mamba", "mamba2"})


def _native_linear_head(model, torch):
    family = getattr(getattr(model, "config", None), "model_type", None)
    cls = type(model)
    if not isinstance(family, str):
        return None
    module = _NATIVE_MODULE_NAMES.get(family, family)
    if (cls.__name__ != _LINEAR_HEAD_CLASSES.get(family)
            or cls.__module__ != f"transformers.models.{module}.modeling_{module}"):
        return None
    head = model.get_output_embeddings()
    if type(head) is not torch.nn.Linear:
        return None
    if family in _FP32_OUTPUT_CASTS and head.weight.dtype == torch.float64:
        return None
    return head, model.get_input_embeddings()


def _lookup_embedding(embedding, torch):
    cls = type(embedding)
    # These native layers scale each looked-up vector independently.
    # An absent row cannot affect the prefix through the lookup.
    return cls is torch.nn.Embedding or (cls.__module__, cls.__name__) in {
        ("transformers.models.xglm.modeling_xglm", "XGLMScaledWordEmbedding"),
        ("transformers.models.gemma.modeling_gemma", "GemmaTextScaledWordEmbedding"),
    }


def _fallback(reason):
    return {"tensor": None, "excluded_rows": [], "eligible_coordinates": 0, "tied": False,
            "method": None, "reason": reason}


def _head_binding(runtime, torch):
    model = runtime.model
    if runtime._backend == "torch-demo":
        head, embedding = model.head, model.embed
    else:
        modules = _native_linear_head(model, torch)
        if modules is None:
            return None, "unsupported_output_architecture"
        head, embedding = modules
    if (type(head) is not torch.nn.Linear or not _lookup_embedding(embedding, torch)
            or "forward" in vars(head) or "forward" in vars(model)):
        return None, "unsupported_output_projection"
    weight = head.weight
    if weight.dtype not in {torch.float32, torch.float64}:
        return None, "output_requires_fp32_or_fp64"
    if weight.dtype == torch.float32 and torch.get_float32_matmul_precision() != "highest":
        return None, "output_requires_full_fp32_matmul"
    if runtime._device.type == "cuda" and weight.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32:
        return None, "output_requires_full_fp32_matmul"
    if weight.ndim != 2 or weight.shape[0] < 2:
        return None, "unsupported_output_projection"

    bindings, _ = _bindings(runtime)
    binding = next((item for item in bindings if len(item.parameters) == 1 and item.parameters[0] is weight), None)
    # Do not assume that every alias is the shared input embedding. A second
    # use in the network would also change hidden states under the intervention.
    if binding is None:
        return None, "unsupported_output_storage"
    tied = embedding.weight is weight
    if not tied and _storage_key(embedding.weight) == _storage_key(weight):
        return None, "unsupported_output_storage"
    owners = [module for module in model.modules() for _, parameter in module.named_parameters(
              recurse=False, remove_duplicate=False)
              if parameter is weight]
    expected = {head, embedding} if tied else {head}
    if set(owners) != expected or len(owners) != len(expected):
        return None, "shared_output_projection"
    return (head, binding.row["tensor"], tied), None


def _baseline_logits(logits):
    """Keep the complement probability of the most likely token even if p rounds to 1."""
    modes = logits.argmax(axis=1)
    peaks = logits[np.arange(len(logits)), modes].astype(np.float64)
    log_totals = np.empty(len(logits), dtype=np.float64)
    log_rests = np.empty_like(log_totals)
    for t, row in enumerate(logits):
        without_mode = row.astype(np.float64, copy=True)
        without_mode[modes[t]] = -np.inf
        runner_up = np.max(without_mode)
        log_rest = runner_up - peaks[t] + np.log(np.exp(without_mode - runner_up).sum())
        log_totals[t] = np.logaddexp(0.0, log_rest)
        log_rests[t] = log_rest - log_totals[t]
    return modes, peaks, log_totals, log_rests


def _log_multiplier(delta, log_probability, log_complement):
    """Compute log(1 + p * expm1(delta)) for both small and extreme changes."""
    extreme = (delta > 500.0) | ((delta < -0.5) & (log_probability > -np.log(2.0)))
    result = np.minimum(delta, 500.0)
    np.expm1(result, out=result)
    result *= np.exp(log_probability)
    np.log1p(result, out=result, where=~extreme)
    if extreme.any():
        log_p = log_probability[extreme]
        log_q = log_complement[extreme]
        result[extreme] = np.logaddexp(log_q, log_p + delta[extreme]) - np.logaddexp(log_q, log_p)
    return result


@dataclass
class _Projection:
    hidden: np.ndarray
    logits: np.ndarray
    targets: list[int]
    input_rows: np.ndarray

    def __post_init__(self):
        self.modes, self.peaks, self.log_totals, self.log_rests = _baseline_logits(self.logits)

    def emit(self, runtime, weight, start, scores, cancel_check):
        rows, cols = np.divmod(np.arange(start, start + len(scores)), weight.shape[1])
        eligible = ~self.input_rows[rows]
        if not eligible.any():
            return scores
        rows, cols = rows[eligible], cols[eligible]
        lo, hi = rows[0], rows[-1] + 1
        relative_rows = rows - lo
        values = _read_chunk(runtime, weight, start, len(scores)).cpu().numpy()[eligible].astype(np.float64)
        effect = np.zeros_like(values)
        for t, target in enumerate(self.targets):
            runtime._cancel(cancel_check)
            # Zeroing W[row, col] changes just logit[row] by -W[row, col] * hidden[col].
            delta = -values * self.hidden[t, cols]
            log_p = (self.logits[t, lo:hi].astype(np.float64) - self.peaks[t]) - self.log_totals[t]
            mode = self.modes[t] - lo
            log_q = np.empty_like(log_p)
            other_rows = np.arange(hi - lo) != mode
            log_q[other_rows] = np.log1p(-np.exp(log_p[other_rows]))
            if 0 <= mode < hi - lo:
                log_q[mode] = self.log_rests[t]
            multiplier = _log_multiplier(delta, log_p[relative_rows], log_q[relative_rows])
            if lo <= target < hi:
                # At the target, -log(p + q * exp(-delta)) also avoids cancelling
                # two nearly equal large terms when the target already dominates.
                selected = rows == target
                size = int(selected.sum())
                multiplier[selected] = _log_multiplier(
                    -delta[selected], np.full(size, log_q[target - lo]), np.full(size, log_p[target - lo]))
            effect -= multiplier
        with np.errstate(over="ignore"):
            scores[eligible] = effect / len(self.targets)
        if not np.isfinite(scores).all():
            raise _NonFiniteScoreError("Analytic output-weight effects exceed the atlas score range.")
        return scores


def _capture(runtime, torch, head, input_ids, targets, input_rows, cancel_check):
    samples = []

    def record(_module, args, output):
        samples.append((args[0].detach(), output.detach()))

    handle = head.register_forward_hook(record)
    try:
        with _preserve_rng(), torch.no_grad(), torch.autocast(device_type=runtime._device.type, enabled=False):
            logits = _forward(runtime, torch)(input_ids, len(targets), cancel_check)
    finally:
        handle.remove()
    if len(samples) != 1:
        return None
    hidden, raw = samples[0]
    if (hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[-1] != head.in_features
            or raw.dtype != head.weight.dtype or not torch.equal(raw[0, -len(targets):], logits)):
        return None
    suffix = hidden[0, -len(targets):].cpu().numpy()
    return _Projection(suffix, logits.cpu().numpy(), targets, input_rows)


def measure_head(runtime, example, emit, cancel_check=None):
    """Stream the first-order map with eligible linear-head effects replaced.

    An analytic effect uses a captured FP32/FP64 forward, double-precision
    softmax arithmetic, and the same teacher-forced target score as the scan.
    Direct forwards can differ by execution rounding. With shared input and
    output weights the approach applies only to rows absent from the prefix
    and the teacher-forced context for this example.
    """
    torch = _torch()
    runtime._cancel(cancel_check)
    spec, reason = _head_binding(runtime, torch)
    if spec is None:
        return {**measure(runtime, example, emit, cancel_check), "head": _fallback(reason)}
    head, tensor, tied = spec
    _assert_safe_to_trace(runtime, torch)
    (prompt, target), = _encode_examples(runtime, [example], generation_tokens=0)
    limit = min(MAX_TOKENS, runtime._context_limit())
    if len(prompt) + len(target) > limit:
        raise ValueError(f"Weight scanning supports up to {limit} prompt and target tokens per example.")
    runtime._preflight_resources(tensor, analysis="gradient")
    input_ids = prompt + target[:-1]
    excluded = sorted(set(input_ids)) if tied else []
    eligible = head.weight.numel() - len(excluded) * head.in_features
    if not eligible:
        return {**measure(runtime, example, emit, cancel_check), "head": _fallback("head_rows_all_used_as_input")}
    input_rows = np.zeros(head.out_features, dtype=bool)
    input_rows[excluded] = True
    try:
        trace = _capture(runtime, torch, head, input_ids, target, input_rows, cancel_check)
    except (MemoryError, torch.OutOfMemoryError) as exc:
        raise ValueError("The output projection capture ran out of memory. Shorten the example or use a larger device.") from exc
    if trace is None:
        return {**measure(runtime, example, emit, cancel_check), "head": _fallback("head_does_not_emit_final_logits")}

    replaced = 0
    weight = head.weight.detach()

    def publish(name, start, scores):
        nonlocal replaced
        if name == tensor:
            scores = trace.emit(runtime, weight, start, scores, cancel_check)
            replaced += len(scores)
        emit(name, start, scores)

    report = measure(runtime, example, publish, cancel_check)
    if replaced != weight.numel():
        raise ValueError("The output head did not emit its full coordinate map.")
    return {**report, "head": {"tensor": tensor, "excluded_rows": excluded,
                               "eligible_coordinates": eligible, "tied": tied,
                               "method": "analytic_single_logit", "reason": None}}
