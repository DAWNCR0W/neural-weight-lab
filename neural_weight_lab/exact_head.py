"""Evaluate finite interventions on independent output projection weights."""

from __future__ import annotations

import numpy as np

from .atlas_head import _capture, _head_binding
from .runtime import _torch

_CHUNK_COORDINATES = 262_144


class UnsupportedHeadError(ValueError):
    """The loaded projection cannot be evaluated by the single-logit formula."""


class HeadEvaluator:
    """Compute mean target log-probability changes for one encoded example.

    A single coefficient changes one vocabulary logit at each target position.
    The captured logits and pre-projection activations give the softmax of that
    finite change without gradients or further model passes. The score uses
    double-precision arithmetic and can differ from the model's weight-edit and
    forward path because its matrix multiply is rounded separately.

    The caller serializes runtime access and keeps the loaded weights unchanged
    between calls. Shared input rows used in the example require replay.
    """

    def __init__(self, runtime, prompt: list[int], target: list[int], cancel_check=None):
        runtime._cancel(cancel_check)
        if not prompt or not target:
            raise ValueError("Output analysis requires an encoded prompt and target.")
        self.runtime = runtime
        self.cancel_check = cancel_check
        self.revision = runtime.revision
        self.model = runtime.model
        self.torch = _torch()
        self.spec, _ = _head_binding(runtime, self.torch)
        self.input_ids = [*prompt, *target[:-1]]
        self.target = list(target)
        self.ranges = []
        self.excluded = []
        self.trace = None
        if self.spec is None:
            return

        head, _, tied = self.spec
        self.excluded = sorted(set(self.input_ids)) if tied else []
        if any(not 0 <= row < head.out_features for row in [*self.excluded, *target]):
            self.spec = None
            return

        # Every excluded token row is a hole in the flat row-major range.
        start = 0
        for row in self.excluded:
            stop = row * head.in_features
            if start < stop:
                self.ranges.append((start, stop))
            start = stop + head.in_features
        if start < head.weight.numel():
            self.ranges.append((start, head.weight.numel()))

    def eligible_ranges(self, tensor: str) -> list[tuple[int, int]]:
        """Return half-open tensor-local coordinate ranges eligible for the formula."""
        if self.spec is None or tensor != self.spec[1]:
            return []
        return list(self.ranges)

    def evaluate(self, tensor: str, start: int, stop: int) -> np.ndarray:
        self.runtime._cancel(self.cancel_check)
        if self.runtime.revision != self.revision or self.runtime.model is not self.model:
            raise ValueError("Model changed during output-weight analysis.")
        if not any(lo <= start < stop <= hi for lo, hi in self.eligible_ranges(tensor)):
            raise UnsupportedHeadError("This range includes weights that require a model replay.")

        head = self.spec[0]
        if self.trace is None:
            self.runtime._assert_probe_hooks_absent()
            if any(module.training for module in self.model.modules()):
                raise ValueError("Output-weight analysis requires evaluation mode.")
            input_rows = np.zeros(head.out_features, dtype=bool)
            input_rows[self.excluded] = True
            self.trace = _capture(
                self.runtime, self.torch, head, self.input_ids, self.target, input_rows, self.cancel_check
            )
            if self.trace is None:
                self.spec = None
                raise UnsupportedHeadError("The projection output differs from the model's final logits.")

        weight = head.weight.detach()
        effects = np.empty(stop - start, dtype=np.float64)
        for offset in range(0, len(effects), _CHUNK_COORDINATES):
            self.runtime._cancel(self.cancel_check)
            scores = effects[offset:offset + _CHUNK_COORDINATES]
            # The shared emitter expects pre-existing scores for input rows.
            # Every row in an eligible range is replaced by the finite formula.
            scores.fill(0.0)
            self.trace.emit(self.runtime, weight, start + offset, scores, self.cancel_check)
        return effects

    def close(self):
        """Release the cached activations and vocabulary logits."""
        self.trace = None
