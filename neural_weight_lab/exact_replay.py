"""Measure independent zero interventions with original model forward operators."""

from __future__ import annotations

import math
from collections import defaultdict
from numbers import Integral

import numpy as np

from .atlas_gradient import _bindings
from .influence_probe import _forward
from .prompting import _preserve_rng
from .runtime import _NonFiniteScoreError, _torch

MAX_REPLAY_BATCH = 128
# Includes full-vocabulary outputs, float64 normalization buffers and attention.
# This bounds temporary working arrays. Backend workspace and model storage are separate.
_BATCH_WORKING_BYTES = 128 * 1024 * 1024
_QWEN_MODULE = "transformers.models.qwen2.modeling_qwen2"


class _UnsupportedReplay(Exception):
    pass


def _flat_index(flat, shape):
    position = []
    for dimension in reversed(shape):
        flat, index = divmod(flat, dimension)
        position.append(index)
    return tuple(reversed(position))


def _is_qwen(module, name):
    cls = type(module)
    return cls.__module__ == _QWEN_MODULE and cls.__name__ == name


class ReplayEvaluator:
    """Score fixed target tokens after independently zeroing one stored scalar.

    The caller keeps model operations serialized for this evaluator's lifetime.
    Codec and model revision identity must match the analysis plan. Scores are
    means of target log probabilities, reduced on CPU in float64. Batch replay
    uses a matched control lane and may round differently from a single forward.
    """

    def __init__(self, runtime, prompt, target, cancel_check=None, *, batch_size=1, strategy="auto"):
        if strategy not in ("auto", "full"):
            raise ValueError("Replay strategy must be auto or full.")
        if type(batch_size) is not int or not 1 <= batch_size <= MAX_REPLAY_BATCH:
            raise ValueError(f"Replay batch size must be between 1 and {MAX_REPLAY_BATCH}.")
        if not prompt or not target:
            raise ValueError("Replay needs encoded prompt and target tokens.")
        self.runtime = runtime
        self.torch = torch = _torch()
        self.cancel_check = cancel_check
        self.batch_size = batch_size
        self.revision = runtime.revision
        runtime._cancel(cancel_check)
        self.model = runtime.model
        self.forward = _forward(runtime, torch)
        runtime._assert_probe_hooks_absent()
        if self.model is None or any(module.training for module in self.model.modules()):
            raise ValueError("Replay requires a loaded model in evaluation mode.")
        self.parameters = {
            binding.row["tensor"]: binding.parameters[0] for binding in _bindings(runtime)[0]
        }
        self.ids = list(prompt) + list(target[:-1])
        self.target = torch.tensor(target, device="cpu", dtype=torch.long)
        self.keep = len(target)
        self.vocabulary_size = None
        self.baseline_score = None
        self.prefix = None
        self._closed = False
        self.layers = ()
        self.norm = None
        self.head = None
        self.routes = {}
        if strategy == "auto":
            self._find_routes()

    def _find_routes(self):
        model = self.model
        if not _is_qwen(model, "Qwen2ForCausalLM") or not _is_qwen(model.model, "Qwen2Model"):
            return
        if any("forward" in vars(module) for module in model.modules()):
            return
        torch = self.torch
        trunk = model.model
        layers = list(trunk.layers)
        if (not layers or len(layers) != model.config.num_hidden_layers
                or not all(_is_qwen(layer, "Qwen2DecoderLayer") for layer in layers)
                or not _is_qwen(trunk.norm, "Qwen2RMSNorm") or type(model.lm_head) is not torch.nn.Linear):
            return

        # Any shared owner or other view of a parameter's storage may make an
        # edit visible earlier than its nominal decoder block. Use full replay.
        storage_owners = defaultdict(list)
        for _, owner in model.named_modules(remove_duplicate=False):
            for name, parameter in owner.named_parameters(recurse=False, remove_duplicate=False):
                if parameter.layout == torch.strided and not parameter.is_meta:
                    storage_owners[(parameter.device, parameter.untyped_storage().data_ptr())].append((owner, name))
        layer_indices = {id(module): index for index, layer in enumerate(layers) for module in layer.modules()}
        layer_indices[id(trunk.norm)] = len(layers)
        for tensor, parameter in self.parameters.items():
            owners = storage_owners[(parameter.device, parameter.untyped_storage().data_ptr())]
            if len(owners) != 1:
                continue
            module, field = owners[0]
            index = layer_indices.get(id(module))
            if index is not None:
                self.routes[tensor] = index, module, field
        self.layers, self.norm, self.head = layers, trunk.norm, model.lm_head

    def _check(self):
        self.runtime._cancel(self.cancel_check)
        if (self._closed or self.runtime.model is not self.model or self.runtime.revision != self.revision
                or self.runtime._loaded_revision != self.revision):
            raise ValueError("Replay requires the same loaded model and workspace revision.")

    def _full_logits(self):
        return self.forward(self.ids, self.keep, self.cancel_check)

    def _baseline(self, capture):
        if self.baseline_score is not None and (not capture or self.prefix is not None):
            return
        inputs = {}
        handles = []

        def observe(index):
            def capture_input(_module, args, kwargs):
                if (len(args) == 1 and self.torch.is_tensor(args[0]) and args[0].ndim == 3
                        and args[0].shape[0] == 1 and kwargs.get("past_key_values") is None
                        and kwargs.get("past_key_value") is None and not kwargs.get("use_cache")):
                    inputs[index] = args[0].detach().clone(), dict(kwargs)
            return capture_input

        try:
            if capture:
                for index, layer in enumerate([*self.layers, self.norm]):
                    handles.append(layer.register_forward_pre_hook(observe(index), with_kwargs=True))
            logits = self._full_logits()
        finally:
            for handle in handles:
                handle.remove()
        self.vocabulary_size = logits.shape[-1]
        self.baseline_score = self._scores(logits.unsqueeze(0))[0]
        if capture:
            self.prefix = inputs if len(inputs) == len(self.layers) + 1 else {}
            if self.prefix:
                # Verify the expected layer contract before using the cache.
                try:
                    replayed = self._suffix(0)
                    if not self.torch.equal(replayed[0], logits):
                        self.prefix.clear()
                except _UnsupportedReplay:
                    self.prefix.clear()

    def _suffix(self, index, lanes=1):
        hidden = self.prefix[index][0]
        if lanes > 1:
            hidden = hidden.expand(lanes, -1, -1).contiguous()
        for position in range(index, len(self.layers)):
            self.runtime._cancel(self.cancel_check)
            hidden = self.layers[position](hidden, **self.prefix[position][1])
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            if not self.torch.is_tensor(hidden) or hidden.ndim != 3:
                raise _UnsupportedReplay
        hidden = self.norm(hidden)
        logits = self.head(hidden[:, -self.keep:, :])
        if logits.dtype != self.torch.float64:
            logits = logits.float()
        return logits

    def _scores(self, logits):
        torch = self.torch
        terms = [[] for _ in range(logits.shape[0])]
        if not torch.isfinite(logits).all().item():
            raise _NonFiniteScoreError("Zeroing a weight produced non-finite logits.")
        for start in range(0, self.keep, 8):
            self.runtime._cancel(self.cancel_check)
            block = logits[:, start:start + 8, :].to(device="cpu", dtype=torch.float64)
            wanted = self.target[start:start + 8].view(1, -1, 1).expand(len(terms), -1, 1)
            selected = block.log_softmax(-1).gather(-1, wanted).squeeze(-1).tolist()
            for row, values in zip(terms, selected):
                row.extend(values)
        scores = np.asarray([math.fsum(row) / len(row) for row in terms], dtype=np.float64)
        if not np.isfinite(scores).all():
            raise _NonFiniteScoreError("Zeroing a weight produced a non-finite target score.")
        return scores

    def _batch_limit(self, module, field, parameter):
        torch = self.torch
        if (self.batch_size <= 1 or type(module) is not torch.nn.Linear or field not in ("weight", "bias")
                or parameter.device.type not in ("cpu", "cuda") or parameter.dtype not in (torch.float32, torch.float64)
                or (parameter.dtype == torch.float32
                    and (torch.get_float32_matmul_precision() != "highest"
                         or (parameter.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32)))):
            return 1
        config = self.model.config
        token_count = len(self.ids)
        logits_cells = self.keep * self.vocabulary_size
        activations = max(config.hidden_size, config.intermediate_size) * token_count
        attention = token_count**2 * config.num_attention_heads
        per_lane = 8 * (logits_cells + 3 * activations + attention + 2 * min(self.keep, 8) * config.vocab_size)
        return max(1, min(self.batch_size, _BATCH_WORKING_BYTES // per_lane - 1))

    def _batch_scores(self, index, module, field, parameter, positions, capacity):
        torch = self.torch
        device = parameter.device
        count = len(positions)
        # Keep the same input shape for every job slice. This avoids a
        # different backend kernel on a short or prioritized range.
        padded = positions + [positions[-1]] * (capacity - count)
        lanes = torch.arange(1, capacity + 1, dtype=torch.long, device=device)
        rows = torch.tensor([item[0] for item in padded], dtype=torch.long, device=device)
        cols = None
        changed_lanes = None
        if field == "weight":
            cols = torch.tensor([item[1] for item in padded], dtype=torch.long, device=device)

        def recompute_rows(linear, args, output):
            nonlocal changed_lanes
            # Copy only the chosen rows. Each dot product sees exactly one
            # edited row, in an independent lane. Recomputing that dot product
            # also avoids subtracting from a previously rounded activation.
            changed = linear.weight.index_select(0, rows)
            bias = linear.bias.index_select(0, rows) if linear.bias is not None and cols is not None else None
            inputs = args[0][1:]
            if cols is not None:
                active = inputs[lanes - 1, :, cols].ne(0).any(dim=1)
                changed_lanes = changed[lanes - 1, cols].ne(0) & active
                changed[lanes - 1, cols] = 0
            else:
                changed_lanes = linear.bias[rows].ne(0)
            values = torch.bmm(inputs, changed.unsqueeze(-1)).squeeze(-1)
            if bias is not None:
                values.add_(bias[:, None])
            original = output[lanes, :, rows]
            output[lanes, :, rows] = torch.where(changed_lanes[:, None], values, original)
            return output

        handle = module.register_forward_hook(recompute_rows)
        try:
            logits = self._suffix(index, capacity + 1)
            scores = self._scores(logits)
        finally:
            handle.remove()
        # The batch has its own unchanged lane to anchor effects when the
        # backend chooses different kernels for batch and single execution.
        if changed_lanes is None:
            raise _UnsupportedReplay
        return np.where(changed_lanes[:count].cpu().numpy(), scores[1:count + 1] - scores[0], 0.0)

    def _singles(self, parameter, positions, index):
        deltas = np.zeros(len(positions), dtype=np.float64)
        for lane, position in enumerate(positions):
            self.runtime._cancel(self.cancel_check)
            if parameter[position].item() == 0:
                continue
            with self.runtime._temporary_sparse(parameter, [position], [0.0]):
                logits = self._full_logits().unsqueeze(0) if index is None else self._suffix(index)
                deltas[lane] = self._scores(logits)[0] - self.baseline_score
        return deltas

    def evaluate(self, tensor, start, stop):
        """Return signed scores and evidence source for a flat half-open range."""
        if type(start) is not int or type(stop) is not int or start < 0 or start >= stop:
            raise ValueError("Replay needs a nonempty flat coordinate range.")
        return self.evaluate_indices(tensor, range(start, stop))

    def evaluate_indices(self, tensor, indices):
        """Return scores in the requested order for individual flat coordinates."""
        self._check()
        parameter = self.parameters.get(tensor)
        if parameter is None:
            raise ValueError("Tensor is outside the executable scalar layout.")
        indices = list(indices)
        if not indices or any(isinstance(item, bool) or not isinstance(item, Integral)
                              or not 0 <= item < parameter.numel() for item in indices):
            raise ValueError("Replay coordinate is outside the selected tensor.")
        positions = [_flat_index(int(item), parameter.shape) for item in indices]
        route = self.routes.get(tensor)
        torch = self.torch
        with _preserve_rng(), torch.no_grad(), torch.autocast(device_type=parameter.device.type, enabled=False):
            self._baseline(capture=route is not None)
            index = route[0] if route and self.prefix else None
            if index is not None:
                _, module, field = route
                limit = self._batch_limit(module, field, parameter)
                if limit > 1:
                    try:
                        deltas = np.concatenate([
                            self._batch_scores(index, module, field, parameter, positions[start:start + limit], limit)
                            for start in range(0, len(positions), limit)
                        ])
                    except torch.OutOfMemoryError as exc:
                        raise ValueError(
                            "Zero-intervention batch ran out of memory. Start a new run with a smaller batch size "
                            "or resume on a compatible device with more available memory."
                        ) from exc
                    except _UnsupportedReplay:
                        pass
                    else:
                        self._check()
                        return deltas, "batch"
            try:
                deltas = self._singles(parameter, positions, index)
            except _UnsupportedReplay:
                index = None
                deltas = self._singles(parameter, positions, index)
            self._check()
            return deltas, "replay" if index is not None else "full"

    def close(self):
        """Release all cached activation tensors."""
        self._closed = True
        self.prefix = None
        self.vocabulary_size = None
        self.baseline_score = None
