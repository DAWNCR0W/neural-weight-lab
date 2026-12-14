"""Finite single-weight removal in a native Qwen2 decoder's final MLP and norm."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .atlas_gradient import _bindings
from .influence_probe import _forward
from .prompting import _preserve_rng
from .runtime import _NonFiniteScoreError, _torch

_QWEN2 = "transformers.models.qwen2.modeling_qwen2"
_SCORE_ELEMENTS = 1_048_576
_VOCABULARY_BLOCK = 8192
_HEAD_STAGE_ELEMENTS = 4_194_304
_DIRECTION_ROWS = 8
_MAX_LOGIT_ELEMENTS = 33_554_432


def _native(module, name, source=_QWEN2):
    return type(module).__name__ == name and type(module).__module__ == source and "forward" not in vars(module)


@dataclass
class _Modules:
    layer: object
    norm: object
    head: object
    names: dict


def _compatible_tail(runtime, target_count):
    torch = _torch()
    model = runtime.model
    if (target_count < 1 or runtime._backend != "transformers" or runtime._device.type not in {"cpu", "cuda"}
            or not _native(model, "Qwen2ForCausalLM") or not _native(model.model, "Qwen2Model")
            or not model.model.layers or len(model.model.layers) != model.config.num_hidden_layers
            or model.config.hidden_act != "silu" or torch.get_float32_matmul_precision() != "highest"
            or any("forward" in vars(module) or module.training for module in model.modules())):
        return None
    if runtime._device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
        return None

    layer = model.model.layers[-1]
    norm, head = model.model.norm, model.lm_head
    if (not _native(layer, "Qwen2DecoderLayer") or not _native(layer.mlp, "Qwen2MLP")
            or not _native(norm, "Qwen2RMSNorm") or not _native(layer.post_attention_layernorm, "Qwen2RMSNorm")
            or not _native(layer.mlp.act_fn, "SiLUActivation", "transformers.activations")):
        return None
    linears = (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj, head)
    if any(type(module) is not torch.nn.Linear or module.bias is not None or "forward" in vars(module)
           for module in linears):
        return None
    if any(module.weight.dtype != torch.float32 or module.weight.device != runtime._device
           for module in (*linears, norm)):
        return None

    # Budget the persistent FP64 logits and the largest streaming projection.
    # An especially long target can always use the independent replay path.
    logits = head.out_features * target_count
    if logits > _MAX_LOGIT_ELEMENTS:
        return None
    memory = runtime.resource_estimate(analysis="inference")
    tail_bytes = 8 * (logits + 4 * _SCORE_ELEMENTS + _HEAD_STAGE_ELEMENTS
                      + head.out_features * _DIRECTION_ROWS
                      + max(module.weight.numel() for module in linears[:-1])
                      + 3 * target_count * layer.mlp.gate_proj.out_features)
    budget = memory["budget_bytes"]
    if budget is not None and memory["estimated_known_bytes"] + tail_bytes > budget:
        return None
    cuda = memory["cuda"]
    if cuda and cuda["available"] and tail_bytes > cuda["free_bytes"] + cuda["reserved_bytes"] - cuda["allocated_bytes"]:
        return None

    # Ablation is analytic only when the scalar has one owner. Output embedding
    # tying is fine here because the head is a constant in these interventions.
    prefix = f"model.layers.{len(model.model.layers) - 1}.mlp"
    paths = {f"{prefix}.{name}_proj.weight": getattr(layer.mlp, f"{name}_proj")
             for name in ("gate", "up", "down")}
    paths["model.norm.weight"] = norm
    bindings, _ = _bindings(runtime)
    owners = {id(module.weight): [] for module in paths.values()}
    for module in model.modules():
        for parameter in module.parameters(recurse=False):
            if id(parameter) in owners:
                owners[id(parameter)].append(module)
    names = {}
    for binding in bindings:
        name = binding.row["tensor"]
        owner = paths.get(name)
        if (owner is not None and not binding.row["aliases"] and len(binding.parameters) == 1
                and binding.parameters[0] is owner.weight and owners[id(owner.weight)] == [owner]):
            names[name] = name.rsplit(".", 2)[-2].removesuffix("_proj")
    return _Modules(layer, norm, head, names)


class TailEvaluator:
    """Compute finite single-weight zeroing scores in FP64 from cached FP32 inputs.

    The captured prefix ends before the final MLP. Its outputs are held fixed.
    The remaining SiLU, RMSNorm, projection and full-vocabulary normalization
    are evaluated on the changed activations. Floating-point ordering differs
    from replaying the original FP32 model after changing a parameter.
    """

    def __init__(self, runtime, prompt, target, cancel_check=None):
        self.runtime = runtime
        self.prompt = tuple(prompt)
        self.target = tuple(target)
        self.model = runtime.model
        self.revision = runtime.revision
        self.cancel_check = cancel_check
        if not self.prompt or not self.target:
            raise ValueError("Finite final-layer analysis requires an encoded prompt and target.")
        self._checked_modules = False
        self._modules = None
        self._trace = None

    def supports(self, tensor: str) -> bool:
        if not tensor.endswith((".gate_proj.weight", ".up_proj.weight", ".down_proj.weight", "model.norm.weight")):
            return False
        if not self._checked_modules:
            self._modules = _compatible_tail(self.runtime, len(self.target))
            self._checked_modules = True
        return self._modules is not None and tensor in self._modules.names

    def evaluate(self, tensor: str, start: int, stop: int) -> np.ndarray:
        if (self.runtime.model is not self.model or self.runtime.revision != self.revision
                or self.runtime._loaded_revision != self.revision):
            raise ValueError("Model changed during finite final-layer analysis.")
        if not self.supports(tensor):
            raise ValueError(f"Finite final-layer calculation is unavailable for {tensor}.")
        parameter = self.runtime._params[tensor]
        if not 0 <= start <= stop <= parameter.numel():
            raise ValueError("The requested range falls outside the tensor.")
        if start == stop:
            return np.empty(0, dtype=np.float64)

        torch = _torch()
        with torch.no_grad(), torch.autocast(device_type=parameter.device.type, enabled=False):
            self.runtime._cancel(self.cancel_check)
            if self._trace is None:
                self.runtime._assert_probe_hooks_absent()
                with _preserve_rng():
                    self._trace = _TailTrace(self.runtime, self._modules, self.prompt, self.target, self.cancel_check)
            trace = self._trace
            kind = self._modules.names[tensor]
            results = np.empty(stop - start, dtype=np.float64)
            if kind == "norm":
                for left in range(start, stop, trace.batch):
                    self.runtime._cancel(self.cancel_check)
                    right = min(left + trace.batch, stop)
                    results[left - start:right - start] = trace.norm_scores(left, right).cpu().numpy()
            else:
                width = parameter.shape[1]
                left = start
                while left < stop:
                    self.runtime._cancel(self.cancel_check)
                    row, column = divmod(left, width)
                    count = min(trace.batch, stop - left, width - column)
                    values = parameter[row, column:column + count].double()
                    right = left + count
                    results[left - start:right - start] = trace.mlp_scores(kind, row, column, values).cpu().numpy()
                    left = right
        if not np.isfinite(results).all():
            raise _NonFiniteScoreError("Finite final-layer ablation produced a non-finite effect.")
        return results

    def close(self):
        self._trace = None


class _TailTrace:
    def __init__(self, runtime, modules, prompt, target, cancel_check):
        torch = _torch()
        self.torch = torch
        layer, self.norm, self.head = modules.layer, modules.norm, modules.head.weight
        self.down = layer.mlp.down_proj.weight
        self.target = torch.tensor(target, dtype=torch.long, device=self.head.device)
        self.positions = torch.arange(len(target), device=self.head.device)
        block_size = min(self.head.shape[0], _VOCABULARY_BLOCK)
        self.batch = max(1, min(64, _SCORE_ELEMENTS // (len(target) * block_size)))
        self.blocks = []
        for start in range(0, self.head.shape[0], block_size):
            stop = min(start + block_size, self.head.shape[0])
            positions = [i for i, token in enumerate(target) if start <= token < stop]
            if positions:
                sub_positions = torch.tensor(positions, dtype=torch.long, device=self.head.device)
                self.blocks.append((start, stop, sub_positions, self.target[sub_positions] - start))
            else:
                self.blocks.append((start, stop, None, None))
        self.runtime, self.cancel_check = runtime, cancel_check
        self.direction_block = None
        samples = {}

        def capture(name):
            def hook(_module, args):
                samples[name] = args[0][0, -len(target):].detach().to(dtype=torch.float64)
            return hook

        pre_norm = layer.post_attention_layernorm.register_forward_pre_hook(capture("residual"))
        mlp = layer.mlp.register_forward_pre_hook(capture("input"))
        try:
            _forward(runtime, torch)(list(prompt + target[:-1]), len(target), cancel_check)
        finally:
            mlp.remove()
            pre_norm.remove()
        self.input = samples["input"]
        self.gate = self.input @ layer.mlp.gate_proj.weight.double().T
        self.up = self.input @ layer.mlp.up_proj.weight.double().T
        self.activation = torch.nn.functional.silu(self.gate) * self.up
        self.hidden = samples["residual"] + self.activation @ self.down.double().T
        self.gain = self.norm.weight.double()
        self.denominator = self._rms(self.hidden)
        self.relative = self._project(self.hidden * self.gain)
        self.relative.sub_(self.relative[self.positions, self.target, None])
        self.base = self._score(self.denominator, self._baseline_scores)[0]

    def _project(self, hidden):
        # Stage only slices in FP64. Qwen's vocabulary matrix can be over 1 GB
        # and stays in its original execution dtype throughout the scan.
        vocab, width = self.head.shape
        logits = hidden.new_empty((len(hidden), vocab))
        stride = max(1, _HEAD_STAGE_ELEMENTS // width)
        for start in range(0, vocab, stride):
            self.runtime._cancel(self.cancel_check)
            stop = min(vocab, start + stride)
            logits[:, start:stop] = hidden @ self.head[start:stop].double().T
        return logits

    def _rms(self, hidden):
        return (hidden.square().mean(dim=-1, keepdim=True) + self.norm.variance_epsilon).sqrt()

    def _score(self, denominator, update):
        # Sum over the entire vocabulary, omitting the target from the running
        # sum and adding it back at the end. This also resolves very small
        # negative log probabilities for nearly certain targets.
        torch = self.torch
        total = None
        for start, stop, positions, targets in self.blocks:
            self.runtime._cancel(self.cancel_check)
            relative = update(start, stop) / denominator
            if positions is not None:
                relative[:, positions, targets] = -torch.inf
            terms = relative.logsumexp(dim=-1)
            total = terms if total is None else torch.logaddexp(total, terms)
        return -torch.logaddexp(total, torch.zeros_like(total)).mean(dim=-1)

    def _baseline_scores(self, start, stop):
        return self.relative[None, :, start:stop]

    def norm_scores(self, start, stop):
        # The normalization denominator depends on the pre-norm hidden state
        # and stays fixed when only one learned normalization gain is zeroed.
        dropped = (self.hidden[:, start:stop] * self.gain[start:stop]).T
        target_columns = self.head[self.target, start:stop].T.double()

        def update(left, right):
            head = self.head[left:right, start:stop].T.double()
            return self._baseline_scores(left, right) - dropped[..., None] * (
                head[:, None, :] - target_columns[..., None]
            )
        result = self._score(self.denominator, update) - self.base
        return self.torch.where((dropped != 0).any(dim=-1), result, 0.0)

    def mlp_scores(self, kind, row, column, weights):
        torch = self.torch
        if kind == "down":
            step = -self.activation[:, column:column + len(weights)] * weights
            hidden = self.hidden.expand(len(weights), -1, -1).clone()
            hidden[:, :, row] += step.T
            logits_direction = self.head[:, row].double() * self.gain[row]
        else:
            step = -self.input[:, column:column + len(weights)] * weights
            if kind == "gate":
                gate = self.gate[:, row:row + 1]
                step = (torch.nn.functional.silu(gate + step) - torch.nn.functional.silu(gate)) * self.up[:, row:row + 1]
            else:
                step = step * torch.nn.functional.silu(self.gate[:, row:row + 1])
            direction = self.down[:, row].double()
            hidden = self.hidden[None, :, :] + step.T[..., None] * direction
            block_start = row - row % _DIRECTION_ROWS
            if self.direction_block is None or self.direction_block[0] != block_start:
                block = self.down[:, block_start:block_start + _DIRECTION_ROWS].T.double() * self.gain
                self.direction_block = block_start, self._project(block)
            logits_direction = self.direction_block[1][row - block_start]

        target_direction = logits_direction[self.target, None]

        def update(start, stop):
            relative_direction = logits_direction[start:stop] - target_direction
            return self._baseline_scores(start, stop) + step.T[..., None] * relative_direction
        result = self._score(self._rms(hidden), update) - self.base
        return torch.where((step != 0).any(dim=0), result, 0.0)
