"""Capture next-token evidence and propose interpretable output-weight changes."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .atlas_gradient import _bindings, _storage_key
from .atlas_head import _lookup_embedding, _native_linear_head
from .influence_probe import _display_token, _forward
from .prompting import _preserve_rng
from .runtime import _torch

MAX_PROMPTS = 8
MAX_PROMPT_CHARS = 8192
MAX_PROMPT_TOKENS = 256
CHOICE_COUNT = 8
WEIGHT_COUNT = 5
OTHER_COUNT = 5
# Leave room for the rounding differences between the formula and another forward.
LOGIT_MARGIN = 0.05
SPILLOVER_MAX_CHANGE_RATIO = 4


def _readout(runtime, torch):
    """Find a canonical stored coefficient and establish sole (or tied) ownership."""
    model = runtime.model
    if runtime._backend == "torch-demo":
        head, embedding = model.head, model.embed
    else:
        modules = _native_linear_head(model, torch)
        if modules is None:
            return None, None, False
        head, embedding = modules

    if (type(head) is not torch.nn.Linear or not _lookup_embedding(embedding, torch)
            or "forward" in vars(head) or "forward" in vars(model)):
        return None, None, False
    weight = head.weight
    tied = embedding.weight is weight
    if not tied and _storage_key(embedding.weight) == _storage_key(weight):
        return None, None, False
    owners = [module for module in model.modules() for _, parameter in module.named_parameters(
        recurse=False, remove_duplicate=False
    ) if parameter is weight]
    expected = {head, embedding} if tied else {head}
    if set(owners) != expected or len(owners) != len(expected):
        return None, None, False

    bindings, _ = _bindings(runtime)
    for binding in bindings:
        if len(binding.parameters) == 1 and binding.parameters[0] is weight:
            names = {binding.row["tensor"], *binding.row["aliases"]}
            stored = names.intersection(runtime._tensor_meta)
            if len(stored) == 1:
                return head, binding.row["tensor"], tied
    return None, None, False


def _supports_formula(runtime, torch, head):
    if head is None or head.weight.dtype not in {torch.float32, torch.float64}:
        return False
    if head.weight.dtype == torch.float64:
        return True
    return (torch.get_float32_matmul_precision() == "highest"
            and (runtime._device.type != "cuda" or not torch.backends.cuda.matmul.allow_tf32))


def _read_prompt(runtime, torch, forward, head, ids):
    records = []

    def record(_module, args, output):
        records.append((args[0][0, -1].detach(), output[0, -1].detach()))

    handle = head.register_forward_hook(record) if head is not None else None
    try:
        logits = forward(ids, 1, None)[-1]
    finally:
        if handle is not None:
            handle.remove()
    activation = None
    if len(records) == 1:
        hidden, raw = records[0]
        if torch.equal(raw.to(logits.dtype), logits) and torch.isfinite(hidden).all():
            # On Metal a combined transfer and cast can try float64 on the GPU.
            activation = hidden.cpu().double().numpy()
            activation.setflags(write=False)
    vector = logits.cpu().double().numpy()
    if vector.ndim != 1 or vector.size < 2:
        raise ValueError("Expected causal next-token logits with at least two vocabulary entries.")
    vector.setflags(write=False)
    return vector, activation


def _winner(logit, token_id, other_logit, other_id):
    return logit > other_logit or (logit == other_logit and token_id < other_id)


def _top_indices(values, limit):
    """Top finite scores in descending order, with ties resolved by token ID."""
    if len(values) <= limit:
        return np.argsort(-values, kind="stable")
    cutoff = np.partition(values, len(values) - limit)[-limit]
    higher = np.flatnonzero(values > cutoff)
    tied = np.flatnonzero(values == cutoff)[:limit - len(higher)]
    return np.concatenate((higher[np.argsort(-values[higher], kind="stable")], tied))


def _sum_without(values, target):
    other = np.concatenate((values[:target], values[target + 1:]))
    peak = float(other.max())
    return peak + math.log(float(np.exp(other - peak).sum()))


def _probability(logit, logsumexp_other):
    return math.exp(-float(np.logaddexp(0.0, logsumexp_other - logit)))


@dataclass(frozen=True)
class Trace:
    """A snapshot held under the workspace lock when captured and inspected."""

    runtime: object
    model: object
    revision: int
    prompts: tuple[str, ...]
    token_ids: tuple[tuple[int, ...], ...]
    logits: tuple[np.ndarray, ...]
    activations: tuple[np.ndarray | None, ...]
    tensor: str | None
    tied: bool
    formula_supported: bool

    def check(self):
        if self.runtime.revision != self.revision or self.runtime.model is not self.model:
            raise ValueError("The model changed. Run the prompt again before editing.")
        self.runtime.workspace._ensure_unchanged()
        self.runtime._check_provenance()

    def resolve_target(self, target_id=None, target=""):
        if not isinstance(target, str) or len(target) > MAX_PROMPT_CHARS:
            raise ValueError(f"Target text must fit within {MAX_PROMPT_CHARS} characters.")
        if target_id is not None and target:
            raise ValueError("Choose a token ID or type its text.")
        remainder = ""
        if target:
            ids = self.runtime._encode(target)
            if not ids:
                raise ValueError("The target text did not produce a token.")
            target_id = ids[0]
            if self.runtime._backend == "torch-demo":
                if target_id == 2:
                    raise ValueError("The demo does not have that character. Choose a listed token or type a known character.")
                remainder = target[1:]
            else:
                remainder = self.runtime.tokenizer.decode(
                    ids[1:], skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
        if target_id is None:
            target_id = int(self.logits[0].argmax())
        if type(target_id) is not int or not 0 <= target_id < len(self.logits[0]):
            raise ValueError("Target token ID is out of range.")
        return target_id, remainder

    def _token(self, token_id, logit):
        return {"token_id": int(token_id), "token": _display_token(self.runtime, int(token_id)),
                "logit": float(logit)}

    def stats(self, logits, target_id):
        """A selected token, exact normalizer of the rest, and leading alternatives."""
        values = np.asarray(logits, dtype=np.float64)
        if values.ndim != 1 or values.shape != self.logits[0].shape or not np.isfinite(values).all():
            raise ValueError("The forward must supply one finite logit per vocabulary entry.")
        if type(target_id) is not int or not 0 <= target_id < len(values):
            raise ValueError("Target token ID is out of range.")
        logit = float(values[target_id])
        ranking = _top_indices(values, OTHER_COUNT + 1)
        other_ids = [index for index in ranking if index != target_id][:OTHER_COUNT]
        logsumexp_other = _sum_without(values, target_id)
        rank = 1 + int(np.count_nonzero(values > logit) + np.count_nonzero(values[:target_id] == logit))
        return {**self._token(target_id, logit), "logsumexp_other": logsumexp_other, "rank": rank,
                "probability": _probability(logit, logsumexp_other),
                "others": [self._token(index, values[index]) for index in other_ids]}

    def _contexts(self, target_id):
        rows = []
        for i, (prompt, ids, logits, activation) in enumerate(
            zip(self.prompts, self.token_ids, self.logits, self.activations)
        ):
            if self.tensor is None or activation is None:
                reason = "unsupported_output_projection"
            elif self.tied and target_id in ids:
                reason = "shared_weight_used_in_input"
            elif not self.formula_supported:
                reason = "execution_precision_requires_replay"
            else:
                reason = None
            stats = self.stats(logits, target_id)
            rows.append({**stats, "prompt": prompt, "prompt_index": i, "eligible": reason is None,
                         "reason": reason})
        return rows

    def _suggestions(self, contexts, activations, current):
        """Evaluate both edit magnitude and the count of affected control predictions."""
        primary = contexts[0]
        if not primary["eligible"]:
            return {}
        competitor = primary["others"][0]
        direction = -1 if primary["rank"] == 1 else 1
        ideal_logit = competitor["logit"] + direction * LOGIT_MARGIN
        diff = ideal_logit - primary["logit"]
        available = np.flatnonzero(np.abs(activations) >= 1e-8)
        tensor_spec = self.runtime.workspace._spec(self.tensor)
        suggestions = {}
        for col in available.tolist():
            requested = float(current[col] + diff / activations[col])
            try:
                stored = self.runtime.workspace._cast(tensor_spec, requested)
            except ValueError:
                continue
            delta = stored - float(current[col])
            primary_after = primary["logit"] + delta * float(activations[col])
            if (primary_after - competitor["logit"]) * direction <= 0:
                continue

            effects, unknown, maximum = 0, 0, 0.0
            for row, hidden in zip(contexts[1:], self.activations[1:]):
                if not row["eligible"]:
                    unknown += 1
                    continue
                other = row["others"][0]
                logit = row["logit"] + delta * float(hidden[col])
                flipped = _winner(logit, row["token_id"], other["logit"], other["token_id"]) != (row["rank"] == 1)
                effects += int(flipped)
                change = abs(_probability(logit, row["logsumexp_other"]) - row["probability"])
                maximum = max(maximum, change)
            suggestions[col] = {"suggested_value": stored, "side_effects": effects,
                                "controls_requiring_replay": unknown, "max_control_probability_shift": maximum,
                                "suggested_change_magnitude": abs(delta)}
        return suggestions

    def _candidates(self, target_id, contexts):
        primary = contexts[0]
        if self.tensor is None or self.activations[0] is None:
            return []
        parameter = self.runtime._params[self.tensor]
        current = parameter[target_id].detach().cpu().double().numpy()
        activation = self.activations[0]
        contributions = current * activation
        if not np.isfinite(contributions).all():
            raise ValueError("The output weight contribution is not finite.")
        suggestions = self._suggestions(contexts, activation, current)

        def priority(col):
            suggestion = suggestions.get(col)
            if suggestion:
                return (0, suggestion["side_effects"], suggestion["suggested_change_magnitude"],
                        suggestion["max_control_probability_shift"], col)
            return (1, 0, -float(abs(contributions[col])), 0, col)

        ordered = sorted(range(len(current)), key=priority)
        first = ordered[0]
        low_spillover = None
        if suggestions and any(row["eligible"] for row in contexts[1:]):
            # Surface a different intervention when it preserves controls better
            # without needing an edit far larger than the smallest viable one.
            minimum = min(item["suggested_change_magnitude"] for item in suggestions.values())
            limit = minimum * SPILLOVER_MAX_CHANGE_RATIO
            def spillover(col):
                item = suggestions[col]
                return item["side_effects"], item["max_control_probability_shift"]

            comparison = min(
                (col for col, item in suggestions.items() if item["suggested_change_magnitude"] <= limit),
                key=lambda col: (*spillover(col), suggestions[col]["suggested_change_magnitude"], col),
            )
            if spillover(comparison) < spillover(first):
                low_spillover = comparison
                ordered.remove(comparison)
                ordered.insert(1, comparison)

        spec = self.runtime.workspace._spec(self.tensor)
        rows = []
        for col in ordered[:WEIGHT_COUNT]:
            indices = [target_id, col]
            flat = self.runtime.workspace._flat(spec, indices)
            original = self.runtime.workspace._original(spec, flat)
            proposed = suggestions.get(col, {"suggested_value": None, "side_effects": None,
                                              "controls_requiring_replay": None,
                                              "max_control_probability_shift": None,
                                              "suggested_change_magnitude": None})
            rows.append({
                **proposed, "tensor": self.tensor, "indices": indices, "value": float(current[col]),
                "priority": ("small_change" if col == first and col in suggestions
                             else "low_spillover" if col == low_spillover else "alternative"),
                "original": original if math.isfinite(original) else None,
                "activation": float(activation[col]), "contribution": float(contributions[col]),
                "eligible": primary["eligible"], "reason": primary["reason"],
                "contexts": [
                    {**row, "activation": None if hidden is None else float(hidden[col]),
                     "contribution": None if hidden is None else float(current[col] * hidden[col])}
                    for row, hidden in zip(contexts, self.activations)
                ],
            })
        return rows

    def options(self, target_id=None, target=""):
        self.check()
        target_id, remainder = self.resolve_target(target_id, target)
        primary = self.logits[0]
        leading = _top_indices(primary, CHOICE_COUNT)
        logsumexp = float(np.logaddexp.reduce(primary))
        choices = [
            {**self._token(index, primary[index]), "rank": rank,
             "probability": math.exp(float(primary[index]) - logsumexp)}
            for rank, index in enumerate(leading, 1)
        ]
        contexts = self._contexts(target_id)
        selected = contexts[0]
        spec = self.runtime._tensor_meta.get(self.tensor)
        return {"choices": choices, "selected": selected, "target_text": target, "remainder": remainder,
                "contexts": contexts, "candidates": self._candidates(target_id, contexts),
                "tensor": self.tensor, "tied": self.tied, "dtype": spec["dtype"] if spec else None,
                "execution_dtype": self.runtime._execution_dtype_name,
                "reason": selected["reason"], "prompts": list(self.prompts),
                "suggestion_goal": "favor_runner_up" if selected["rank"] == 1 else "favor_selected"}


def capture(runtime, prompts: list[str]) -> Trace:
    """Run one model forward per prompt, with no gradients or checkpoint writes."""
    if (not isinstance(prompts, (list, tuple)) or not 1 <= len(prompts) <= MAX_PROMPTS
            or any(not isinstance(item, str) or len(item) > MAX_PROMPT_CHARS for item in prompts)):
        raise ValueError(f"Provide one to {MAX_PROMPTS} prompts with at most {MAX_PROMPT_CHARS} characters each.")
    torch = _torch()
    runtime._assert_probe_hooks_absent()
    runtime._ensure_model()
    runtime._assert_probe_hooks_absent()
    if any(module.training for module in runtime.model.modules()):
        raise ValueError("Weight Studio requires evaluation mode.")
    runtime.workspace._ensure_unchanged()
    model, revision = runtime.model, runtime.revision

    limit = min(MAX_PROMPT_TOKENS, runtime._context_limit())
    rows = tuple(tuple(runtime._encode(prompt) or [runtime._bos()]) for prompt in prompts)
    if any(len(ids) > limit for ids in rows):
        raise ValueError(f"Use prompts of at most {limit} tokens for next-token analysis.")
    forward = _forward(runtime, torch)
    head, tensor, tied = _readout(runtime, torch)
    with _preserve_rng(), torch.no_grad(), torch.autocast(device_type=runtime._device.type, enabled=False):
        observed = [_read_prompt(runtime, torch, forward, head, ids) for ids in rows]
    logits, activations = zip(*observed)
    trace = Trace(runtime, model, revision, tuple(prompts), rows, logits, activations, tensor, tied,
                  _supports_formula(runtime, torch, head))
    trace.check()
    return trace
