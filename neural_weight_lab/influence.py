"""From example-based discovery to measured, checkpoint-local weight profiles."""
from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .influence_probe import MAX_FORWARDS, probe
from .prompting import _preserve_rng, _check_state, prepare_prompt_dataset
from .runtime import _finite_mean

SCHEMA = "nwl-influence-map-v1"
SPLITS = {"discover": "edit", "control": "validation", "holdout": "holdout"}


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Example(_Input):
    prompt: str = Field(max_length=8192)
    target: str = Field(min_length=1, max_length=2048)
    group: str = Field(default="target", min_length=1, max_length=80, pattern=r"\S")
    split: Literal["discover", "holdout", "control"] = "discover"


class _Coordinate(_Input):
    tensor: str = Field(min_length=1, max_length=2048)
    indices: list[Annotated[int, Field(ge=0)]] = Field(max_length=32)


class _PromptFormat(_Input):
    mode: Literal["raw", "chat"] = "raw"
    system: str = Field(default="", max_length=2048)
    template_name: str | None = Field(default=None, min_length=1, max_length=128)
    enable_thinking: bool | None = None


class InfluenceRequest(_Input):
    examples: list[_Example] = Field(min_length=1, max_length=64)
    prompt_format: _PromptFormat = Field(default_factory=_PromptFormat)
    coordinates: list[_Coordinate] = Field(default_factory=list, max_length=16)
    scope: str = Field(default="", max_length=2048)
    top_k: int = Field(default=4, ge=1, le=16)
    fraction: float = Field(default=0.1, gt=0, le=1)
    pairs: int = Field(default=1, ge=0, le=8)
    generation_tokens: int = Field(default=0, ge=0, le=16)

    @model_validator(mode="after")
    def validate_plan(self):
        size = len(self.coordinates) or self.top_k
        if self.coordinates and self.scope:
            raise ValueError("Choose either a projection search scope or explicit coordinates.")
        if self.prompt_format.mode == "raw" and (
            self.prompt_format.system or self.prompt_format.template_name or self.prompt_format.enable_thinking is not None
        ):
            raise ValueError("Choose chat mode to use template options.")
        n_discover = sum(row.split == "discover" for row in self.examples)
        if not n_discover or (not self.coordinates and n_discover > 16):
            raise ValueError("Use at least one discovery example and at most 16 for automatic search.")
        tests = 1 + 3 * size + min(self.pairs, math.comb(size, 2))
        if tests * len(self.examples) * max(1, self.generation_tokens) > MAX_FORWARDS:
            raise ValueError("Probe plan exceeds 8,192 forwards. Reduce the generation length, weights or examples.")
        return self


def prepare_examples(runtime, request, cancel_check=None):
    """Use the evaluation pipeline for collision checks and native template identity."""
    source = [{**row.model_dump(), "split": SPLITS[row.split]} for row in request.examples]
    effective, manifest = prepare_prompt_dataset(
        runtime, source, request.prompt_format.model_dump(), check_cancel=cancel_check
    )
    return [{**row.model_dump(), "prompt": frozen["prompt"]}
            for row, frozen in zip(request.examples, effective["examples"])], manifest


def _profile(weight, baseline, examples):
    """Infer a hypothesis from discovery only. Keep tests on other splits separate."""
    observations = weight["zero"]["observations"]
    by_group = {}
    for i, example in enumerate(examples):
        by_group.setdefault((example["split"], example["group"]), []).append(i)

    def summarise(indices):
        deltas = [observations[i]["delta"] for i in indices]
        return {
            "count": len(indices), "mean_delta": _finite_mean(deltas),
            "mean_abs_delta": _finite_mean(map(abs, deltas)),
            "mean_tv": _finite_mean(observations[i]["tv"] for i in indices),
            "mean_plus": _finite_mean(weight["plus"]["observations"][i]["delta"] for i in indices),
            "mean_minus": _finite_mean(weight["minus"]["observations"][i]["delta"] for i in indices),
            "increases": sum(x > 0 for x in deltas), "decreases": sum(x < 0 for x in deltas),
            "unchanged": deltas.count(0),
            "top_changes": sum(observations[i]["top_id"] != baseline[i]["top_id"] for i in indices),
        }

    groups = [{"split": split, "group": group, **summarise(indices)}
              for (split, group), indices in by_group.items()]
    main = max((g for g in groups if g["split"] == "discover"), key=lambda g: g["mean_abs_delta"])
    label = main["group"]
    if not main["mean_abs_delta"]:
        summary = "Zeroing had no measured effect on the discovery target scores."
    elif main["increases"] and main["decreases"]:
        summary = f"Mixed effects on {label}. Zeroing raised some target scores and lowered others."
    else:
        verb = "lowered" if main["decreases"] else "raised"
        summary = f"Zeroing {verb} target scores for {label} on {main['increases'] + main['decreases']} of {main['count']} discovery inputs."
    sign = 1 if main["mean_delta"] > 0 else -1 if main["mean_delta"] < 0 else 0
    held = by_group.get(("holdout", label), [])
    controls = [i for i, row in enumerate(examples) if row["split"] == "control"]
    return {
        "summary": summary, "groups": groups, "primary_group": label,
        "peak_tv": max(row["tv"] for row in observations),
        "top_changes": sum(g["top_changes"] for g in groups),
        "discovery_effect": main["mean_abs_delta"],
        "control_peak_tv": max((observations[i]["tv"] for i in controls), default=None),
        "control_count": len(controls), "holdout_count": len(held),
        "holdout_same_direction": sum(sign * observations[i]["delta"] > 0 for i in held) if sign else None,
        "holdout_neutral": sum(observations[i]["delta"] == 0 for i in held),
    }


def _progress(check, phase, completed=0, total=1):
    notify = getattr(check, "report_progress", None)
    if notify:
        notify({"phase": phase, "task_id": None, "completed_tasks": completed, "total_tasks": total})


def _plan_resources(runtime, request):
    plan = runtime._preflight_resources()
    scratch = 0
    if not request.coordinates:
        width = max((sum(meta["shape"]) for meta in runtime._tensor_meta.values()
                     if len(meta["shape"]) == 2), default=0)
        scratch = 16 * 1024 * 1024 + 256 * width * 4
    known = plan["estimated_known_bytes"] + scratch
    if plan["budget_bytes"] is not None and known > plan["budget_bytes"]:
        raise ValueError(f"Candidate screening plans for {known:,} bytes before activations. "
                         "Try explicit coordinates or review NWL_MEMORY_BUDGET_MB.")
    return {**plan, "screening_allowance_bytes": scratch, "planned_bytes": known,
            "additional_exclusions": ["activation traces", "retained baseline distributions", "kernel scratch space"]}


def run_influence(runtime, request: InfluenceRequest, cancel_check=None):
    """Run under the caller's serialized model lock. Never publish partial rankings."""
    from .influence_discovery import discover

    revision = runtime.revision
    runtime._cancel(cancel_check)
    _progress(cancel_check, "preflight")
    resources = _plan_resources(runtime, request)
    with _preserve_rng():
        runtime._assert_probe_hooks_absent()
        examples, manifest = prepare_examples(runtime, request, cancel_check)
        runtime._assert_probe_hooks_absent()
        if any(module.training for module in runtime.model.modules()):
            raise ValueError("Influence analysis requires evaluation mode.")
        selection = [i for i, row in enumerate(examples) if row["split"] == "discover"]
        if request.coordinates:
            coords = [row.model_dump() for row in request.coordinates]
            discovery = {"candidates": coords, "modules": [], "layers": [], "coverage": {"method": "manual"}}
        else:
            _progress(cancel_check, "screening")
            discovery = discover(
                runtime, [examples[i] for i in selection], scope=request.scope, top_k=request.top_k,
                cancel_check=cancel_check,
                progress=lambda i, n: _progress(cancel_check, "screening", i, n),
            )
            coords = [{"tensor": row["tensor"], "indices": row["indices"]} for row in discovery["candidates"]]
            if not coords:
                raise ValueError("No eligible projection was active. Try another example, scope or explicit weight.")
        _progress(cancel_check, "probing")
        measurements = probe(
            runtime, examples, coords, fraction=request.fraction, pairs=request.pairs,
            generation_tokens=request.generation_tokens, cancel_check=cancel_check,
            progress=lambda i, n: _progress(cancel_check, "probing", i, n),
        )
        for weight in measurements["weights"]:
            actual = runtime._params[weight["tensor"]][tuple(weight["indices"])].detach()
            if actual.item() != weight["value"]:
                runtime._loaded_revision = None
                raise RuntimeError("Coordinate restoration check failed. Reload the model.")
            weight["profile"] = _profile(weight, measurements["baseline"], examples)
        _check_state(runtime, revision, cancel_check)
        _progress(cancel_check, "completed", 1, 1)
        return {
            "schema": SCHEMA, "revision": revision, "settings": request.model_dump(exclude={"examples"}),
            "examples": [x.model_dump() for x in request.examples], "prompt_manifest": manifest,
            "discovery_example_indices": selection, "discovery": discovery,
            "runtime_provenance": runtime.provenance(), "resource_estimate": resources,
            "restoration": {"verified_coordinates": len(coords), "revision_unchanged": True},
            "interpretation": "Local measurements on the current weights. Groups are supplied labels. "
                              "Hypotheses use the largest discovery mean absolute score shift under zeroing. "
                              "Holdout agreement is a descriptive count for the same group, not a confidence probability. "
                              "Example independence across runs and training data is unknown.",
            **measurements,
        }
