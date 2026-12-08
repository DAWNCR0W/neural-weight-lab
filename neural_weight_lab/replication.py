"""Frozen campaign replications with a shared, question-level evaluation unit.

Every campaign starts from the same initial-current model. All proposals are
fixed before any multiple-choice scores are observed. The workspace is never
edited, and no best candidate or test-driven retry is selected by this module.
"""
from __future__ import annotations

from contextlib import ExitStack
import copy
import hashlib
import json
import math
import re
import statistics
import time

from .campaigns import _all_cohorts, _token_checks, run_campaign, validate_campaign
from .evaluation import _loads, normalized_text, paired_bootstrap
from .jobs import JobCancelled
from .lm_eval_adapter import RuntimeHarnessEngine
from .multiple_choice import METRICS, NORMALIZATIONS, _measure, _prepare_inputs, validate_multiple_choice
from .runtime import MAX_DIRECTION_COORDINATES, _torch

REPLICATION_SCHEMA = "nwl-replication-plan-v1"
REPLICATION_REPORT_SCHEMA = "nwl-replication-report-v1"
MAX_REPLICATION_CELLS = 12
MAX_REPLICATION_COORDINATES = 32_768
MAX_REPLICATION_PLAN_BYTES = 2 * 1024 * 1024
MAX_REPLICATION_REPORT_BYTES = 8 * 1024 * 1024
MAX_REPLICATION_SNAPSHOT_BYTES = 64 * 1024 * 1024


class ReplicationError(RuntimeError):
    """An incomplete study, with restored state and explicitly partial evidence."""

    def __init__(self, message, partial_result):
        super().__init__(message)
        self.partial_result = partial_result


class ReplicationCancelled(JobCancelled):
    """Cooperative cancellation retaining partial evidence, never an aggregate."""

    def __init__(self, message, partial_result):
        super().__init__(message)
        self.partial_result = partial_result


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _mapping(value, allowed, label):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"Invalid or unknown {label} fields")


def _integer(value, label, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer between {low} and {high}")
    return value


def _campaign_identity(plan):
    # IDs/names identify records; they do not create a different optimization.
    effective = {key: value for key, value in plan.items()
                 if key not in {"name", "plan_sha256", "counts", "leakage_checks"}}
    effective["steps"] = [{key: value for key, value in step.items() if key != "id"}
                          for step in plan["steps"]]
    return _digest(effective)


def _reuse_summary(cohorts):
    pairs = []
    for left, (left_id, left_roles) in enumerate(cohorts):
        for right_id, right_roles in cohorts[left + 1:]:
            overlap = set(left_roles) & set(right_roles)
            pairs.append({"left": left_id, "right": right_id,
                          "shared_campaign_prompts": len(overlap),
                          "shared_audit_prompts": sum(left_roles[key] == right_roles[key] == "audit"
                                                      for key in overlap),
                          "audit_to_other_role_overlap": sum((left_roles[key] == "audit")
                                                              != (right_roles[key] == "audit")
                                                              for key in overlap)})
    return {"pairs": pairs, "declared_prompt_uses": sum(len(roles) for _, roles in cohorts),
            "unique_campaign_prompts": len(set().union(*(set(roles) for _, roles in cohorts))),
            "scope": "Shared campaign data across fixed cells is reported, not counted as independent evidence."}


def validate_replication(plan: str | dict) -> dict:
    """Freeze all cells and one common holdout before the runtime sees outcomes.

    selection_seed is an auditable caller-declared data-selection label. This
    function never resamples examples, changes random state or tunes campaigns.
    """
    if isinstance(plan, str):
        if len(plan.encode("utf-8")) > MAX_REPLICATION_PLAN_BYTES:
            raise ValueError("Replication plan exceeds the 2 MiB input budget")
        plan = _loads(plan)
    _mapping(plan, {"schema", "name", "cells", "evaluation_dataset", "normalization",
                    "bootstrap_samples", "bootstrap_seed", "plan_sha256", "counts", "data_reuse"},
             "replication plan")
    if plan.get("schema", REPLICATION_SCHEMA) != REPLICATION_SCHEMA:
        raise ValueError("Unsupported replication plan schema")
    name = plan.get("name", "Frozen campaign replication")
    if not isinstance(name, str) or not 1 <= len(name) <= 160:
        raise ValueError("Replication name must have 1 to 160 characters")
    cells = plan.get("cells")
    if not isinstance(cells, list) or not 1 <= len(cells) <= MAX_REPLICATION_CELLS:
        raise ValueError(f"Replication needs 1 to {MAX_REPLICATION_CELLS} cells")
    normalization = plan.get("normalization", "sum")
    if normalization not in NORMALIZATIONS:
        raise ValueError("Replication normalization must be sum, char or token")
    samples = _integer(plan.get("bootstrap_samples", 1000), "bootstrap_samples", 100, 5000)
    seed = _integer(plan.get("bootstrap_seed", 1729), "bootstrap_seed", 0, 2**32 - 1)
    dataset = validate_multiple_choice(plan.get("evaluation_dataset"))
    if (not 1 <= len(dataset["examples"]) <= 256
            or any(row["split"] != "holdout" for row in dataset["examples"])
            or sum(len(row["choices"]) for row in dataset["examples"]) > 2048):
        raise ValueError("Replication evaluation requires 1..256 holdout-only questions and at most 2048 choices")
    evaluation_prompts = {normalized_text(row["prompt"]) for row in dataset["examples"]}
    canonical_cells, identifiers, campaign_identities, cohorts = [], set(), set(), []
    for cell in cells:
        _mapping(cell, {"id", "selection_seed", "campaign"}, "replication cell")
        identifier = cell.get("id")
        if (not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", identifier)
                or identifier in identifiers):
            raise ValueError("Replication cell IDs must be unique 1..64 character ASCII identifiers")
        identifiers.add(identifier)
        selection_seed = _integer(cell.get("selection_seed"), "selection_seed", 0, 2**32 - 1)
        campaign = validate_campaign(cell.get("campaign"))
        effective = _campaign_identity(campaign)
        if effective in campaign_identities:
            raise ValueError("Duplicate effective campaigns: different names, IDs or seed labels are not distinct conditions")
        campaign_identities.add(effective)
        roles = {normalized_text(row["prompt"]): role for role, rows in _all_cohorts(campaign) for row in rows}
        if evaluation_prompts & set(roles):
            raise ValueError("Evaluation holdout overlaps a campaign cohort; every cell must be separated")
        cohorts.append((identifier, roles))
        canonical_cells.append({"id": identifier, "selection_seed": selection_seed, "campaign": campaign})
    coordinate_budget = sum(cell["campaign"]["counts"]["coordinate_budget"] for cell in canonical_cells)
    if coordinate_budget > MAX_REPLICATION_COORDINATES:
        raise ValueError(f"Replication total coordinate budget exceeds {MAX_REPLICATION_COORDINATES}")
    canonical = {"schema": REPLICATION_SCHEMA, "name": name, "cells": canonical_cells,
                 "evaluation_dataset": dataset, "normalization": normalization,
                 "bootstrap_samples": samples, "bootstrap_seed": seed}
    if len(_canonical(canonical)) > MAX_REPLICATION_PLAN_BYTES:
        raise ValueError("Canonical replication plan exceeds the 2 MiB budget")
    return {**canonical, "plan_sha256": _digest(canonical),
            "counts": {"cells": len(canonical_cells), "evaluation_examples": len(dataset["examples"]),
                       "coordinate_budget": coordinate_budget,
                       "unique_selection_seed_labels": len({cell["selection_seed"] for cell in canonical_cells})},
            "data_reuse": {"normalized_text": _reuse_summary(cohorts),
                           "shared_evaluation_examples": len(dataset["examples"]),
                           "evaluation_overlap_with_campaigns": 0,
                           "token_check_requires_model": True,
                           "selection_seed_role": "Caller-declared data-selection label; actual supplied rows are frozen. No resampling or optimizer randomization occurs here."}}


def _finite_mean(values):
    values = list(values)
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("Replication summaries require nonempty finite measurements")
    result = math.fsum(value / len(values) for value in values)
    if not math.isfinite(result):
        raise ValueError("Replication mean is non-finite")
    return result


def _measurement_summary(measured):
    return {"aggregate": measured["aggregate"], "groups": measured["groups"], "cost": measured["cost"],
            "examples": [{key: row[key] for key in ("id", "group", "answer", "predictions", "prediction",
                           "tie_indices", "metrics", "prompt_token_sha256", "choice_token_sha256")}
                         for row in measured["examples"]]}


def _cell_difference(baseline, current):
    rows = []
    if [row["id"] for row in baseline["examples"]] != [row["id"] for row in current["examples"]]:
        raise ValueError("Replication evaluation row identities changed")
    for before, after in zip(baseline["examples"], current["examples"]):
        delta = {metric: after["metrics"][metric] - before["metrics"][metric] for metric in METRICS}
        if not all(math.isfinite(value) for value in delta.values()):
            raise ValueError("Replication evaluation difference is non-finite")
        rows.append({"id": before["id"], "group": before["group"], "metrics": delta,
                     "win": not bool(before["metrics"]["accuracy"]) and bool(after["metrics"]["accuracy"]),
                     "loss": bool(before["metrics"]["accuracy"]) and not bool(after["metrics"]["accuracy"]),
                     "flipped": before["prediction"] != after["prediction"]})

    def summary(selected):
        return {"examples": len(selected),
                "metrics": {metric: _finite_mean(row["metrics"][metric] for row in selected) for metric in METRICS},
                "worst_example_delta": {metric: min(row["metrics"][metric] for row in selected) for metric in METRICS},
                "wins": sum(row["win"] for row in selected), "losses": sum(row["loss"] for row in selected),
                "flips": sum(row["flipped"] for row in selected)}

    return {"aggregate": summary(rows),
            "groups": {group: summary([row for row in rows if row["group"] == group])
                       for group in sorted({row["group"] for row in rows})},
            "examples": rows, "direction": "Cell policy minus the shared initial-current model",
            "inference": "Per-cell and group summaries are descriptive; no per-cell significance or winner selection."}


def summarize_replications(cells, *, bootstrap_samples=1000, bootstrap_seed=1729):
    """Average fixed-cell deltas per question, then bootstrap question indices.

    Cells are conditions, not extra independent examples or a random sample of
    all edit seeds/tensors. This single primary interval is conditional on them.
    """
    if (not isinstance(cells, list) or not 1 <= len(cells) <= MAX_REPLICATION_CELLS
            or any(not isinstance(cell, dict) or cell.get("status") != "completed" for cell in cells)):
        raise ValueError("Every planned replication cell must complete before aggregation")
    first = cells[0]["difference"]["examples"]
    identities = [(row["id"], row["group"]) for row in first]
    if not 1 <= len(first) <= 256 or len({identity for identity, _ in identities}) != len(first):
        raise ValueError("Replication aggregation needs 1..256 unique evaluation question IDs")
    for cell in cells:
        if [(row["id"], row["group"]) for row in cell["difference"]["examples"]] != identities:
            raise ValueError("All replication cells must use the same evaluation questions in the same order")
    by_question = []
    for index, (identity, group) in enumerate(identities):
        by_question.append({"id": identity, "group": group,
                            "mean_deltas": {metric: _finite_mean(cell["difference"]["examples"][index]["metrics"][metric]
                                                                  for cell in cells) for metric in METRICS}})

    def summary(rows):
        return {"examples": len(rows),
                "mean_deltas": {metric: _finite_mean(row["mean_deltas"][metric] for row in rows) for metric in METRICS}}

    primary = paired_bootstrap([row["mean_deltas"]["accuracy"] for row in by_question],
                               samples=bootstrap_samples, seed=bootstrap_seed)
    primary.update(method="Shared-question percentile bootstrap of the equal-weight fixed-cell mean accuracy delta",
                   cell_count=len(cells), cell_resampling=False,
                   assumption="Question IDs are representative independent sampling units. All cells share each sampled question index. Conditional on these fixed cells; no uncertainty estimate across seeds, tensors or models.")
    # Derive descriptive values from the same rows; never trust cached means.
    per_cell = [_finite_mean(row["metrics"]["accuracy"] for row in cell["difference"]["examples"])
                for cell in cells]
    return {"status": "complete", "cells": len(cells), "unique_evaluation_examples": len(first),
            "cell_example_pairs": len(cells) * len(first), "independent_unit_claim": "Evaluation questions, not cell-question pairs",
            **summary(by_question), "primary_metric": "accuracy", "primary_confidence_interval": primary,
            "cell_accuracy_delta_distribution": {"mean": _finite_mean(per_cell), "minimum": min(per_cell),
                                                  "maximum": max(per_cell),
                                                  "sample_standard_deviation": statistics.stdev(per_cell) if len(per_cell) > 1 else None,
                                                  "interpretation": "Descriptive variation of fixed conditions; no seed-population confidence interval"},
            "groups": {group: summary([row for row in by_question if row["group"] == group])
                       for group in sorted({row["group"] for row in by_question})},
            "examples": by_question, "winner_selected": False,
            "selection_policy": "All prespecified cells receive equal weight, including rejected campaigns whose policy keeps the baseline. Failed/cancelled studies have no aggregate.",
            "multiplicity": "Only the prespecified aggregate accuracy has an interval. Other metrics, cells and groups are descriptive; no simultaneous significance or post-selection claim."}


def _campaign_summary(report):
    keys = ("schema", "name", "plan", "plan_sha256", "revision", "score_name", "base_fingerprint",
            "initial_patch_sha256", "initial_active_edit_count", "runtime", "leakage_checks",
            "audit_examples_sha256", "audit_prompt_token_sha256", "audit_policy", "interpretation",
            "accepted", "accepted_steps", "rejected_steps", "proposed_parameters", "rejection_reason",
            "audit_evaluated", "audit_gate_enforced", "audit_error", "target_report", "cumulative_preserve_report",
            "audit_report", "retention_summary")
    result = {key: copy.deepcopy(report.get(key)) for key in keys}
    result["steps"] = [{key: copy.deepcopy(value) for key, value in step.items() if key != "candidate_changes"}
                       for step in report["steps"]]
    return result


def _observed_audit_reuse(current, previous):
    """Only returned, explicitly evaluated audits count as known observations."""
    fingerprints = set(current["campaign_result"].get("audit_prompt_token_sha256") or [])
    matches, evaluated = [], 0
    for cell in previous:
        campaign = cell.get("campaign_result")
        if not isinstance(campaign, dict) or campaign.get("audit_evaluated") is not True:
            continue
        evaluated += 1
        shared = fingerprints.intersection(campaign.get("audit_prompt_token_sha256") or [])
        if shared:
            matches.append({"cell_id": cell["id"], "shared_audit_prompt_token_sha256": sorted(shared)})
    return {"current_audit_evaluated": current["campaign_result"].get("audit_evaluated") is True,
            "previous_evaluated_audit_cells": evaluated, "matches": matches,
            "scope": "Current declared audit versus earlier cells with audit_evaluated=true in this invocation. Future, failed, cancelled or external observations are not established by this check."}


def _partial(result, status, phase, exc):
    result.update(status=status, phase=phase, aggregate=None,
                  error={"type": type(exc).__name__, "message": str(exc)[:2048]})
    try:
        if len(_canonical(result)) <= MAX_REPLICATION_REPORT_BYTES:
            return copy.deepcopy(result)
    except (ValueError, TypeError, OverflowError):
        pass
    # Never serialize invalid or oversized numeric evidence as a completed run.
    return {"schema": REPLICATION_REPORT_SCHEMA, "name": result["name"], "plan_sha256": result["plan_sha256"],
            "status": status, "phase": phase, "aggregate": None, "error": result["error"],
            "restoration": result.get("restoration"), "partial_report_truncated": True,
            "cells": [{key: cell.get(key) for key in ("id", "selection_seed", "status", "phase")}
                      for cell in result["cells"]],
            "warning": "Detailed partial evidence exceeded the report budget or contained invalid values; no aggregate was produced."}


def run_replication(runtime, plan: str | dict, cancel_check=None) -> dict:
    """Execute every frozen cell from one current state and restore it exactly.

    Callers must serialize runtime/workspace access. Incomplete execution raises
    ReplicationError or ReplicationCancelled with an explicit partial_result.
    """
    started = time.perf_counter()
    plan = validate_replication(plan)
    result = {"schema": REPLICATION_REPORT_SCHEMA, "name": plan["name"], "plan": plan,
              "plan_sha256": plan["plan_sha256"], "status": "running", "phase": "preflight",
              "baseline_reference": "Initial current model, including any pre-existing workspace overlay",
              "baseline": None, "aggregate": None, "applied": False, "winner_selected": False,
              "cells": [{"id": cell["id"], "selection_seed": cell["selection_seed"],
                         "campaign_plan_sha256": cell["campaign"]["plan_sha256"],
                         "tensors": sorted({step["tensor"] for step in cell["campaign"]["steps"]}),
                         "status": "pending", "phase": "pending", "campaign_result": None,
                         "evaluation": None, "difference": None} for cell in plan["cells"]],
              "data_reuse": copy.deepcopy(plan["data_reuse"]), "restoration": None,
              "warnings": ["Cells share one holdout. Their question-level outcomes are correlated; cell count does not multiply independent evidence.",
                           "The single primary interval is conditional on the frozen cells; no seed/tensor/model population uncertainty or best-cell significance is claimed.",
                           "Exact text/token separation does not detect semantic paraphrases, unknown pretraining contamination or prior use outside this study.",
                           "No differential-privacy reusable-holdout algorithm is implemented. Reusing results to design later studies can introduce adaptive selection bias."]}
    initial_model, parameters, snapshots, flags, gradients = None, {}, {}, [], []
    initial_patch, initial_history, revision = None, None, None
    snapshots_complete = False
    active_cell = None

    def state_check(*, cancellation=True, values=True):
        if cancellation:
            runtime._cancel(cancel_check)
        runtime._check_provenance()
        runtime.workspace._ensure_unchanged()
        patch = runtime.workspace.patch()
        patch.pop("created_at", None)
        if (runtime.model is not initial_model or runtime.revision != revision
                or patch != initial_patch or runtime.workspace.history() != initial_history):
            raise ValueError("Model, workspace revision, overlay or history changed during replication")
        if values:
            torch = _torch()
            if any(not torch.equal(parameters[name].detach().cpu(), saved) for name, saved in snapshots.items()):
                raise ValueError("A campaign did not restore its selected tensor before the next replication")
            if any(parameter.requires_grad != required for parameter, required in flags):
                raise ValueError("A campaign did not restore parameter gradient flags")
            for parameter, original, saved in gradients:
                if parameter.grad is not original or (saved is not None and not torch.equal(original.detach().cpu(), saved)):
                    raise ValueError("A campaign did not preserve pre-existing gradient buffers")

    def restore():
        if initial_model is None:
            return {"initialized": False, "selected_tensors_restored": True, "workspace_unchanged": True,
                    "gradient_flags_restored": True, "gradient_buffers_restored": True}
        torch = _torch()
        restored = True
        for name, saved in snapshots.items():
            try:
                with torch.no_grad():
                    parameters[name].copy_(saved.to(parameters[name].device))
            except Exception:
                restored = False
        flags_restored, gradients_restored = True, True
        for parameter, required in flags:
            try:
                parameter.requires_grad_(required)
            except Exception:
                flags_restored = False
        for parameter, original, saved in gradients:
            try:
                parameter.grad = original
                if saved is not None:
                    with torch.no_grad():
                        original.copy_(saved.to(original.device))
            except Exception:
                gradients_restored = False
        unchanged = False
        try:
            state_check(cancellation=False)
            unchanged = True
        except Exception:
            if runtime.model is initial_model:
                runtime._loaded_revision = None
        return {"initialized": True, "selected_tensors_restored": restored,
                "workspace_unchanged": unchanged,
                "gradient_flags_restored": flags_restored and all(p.requires_grad == value for p, value in flags),
                "gradient_buffers_restored": gradients_restored,
                "snapshots_complete": snapshots_complete,
                "snapshot_tensors": len(snapshots), "snapshot_bytes": sum(value.numel() * value.element_size() for value in snapshots.values()),
                "gradient_snapshot_bytes": sum(saved.numel() * saved.element_size() for _, _, saved in gradients if saved is not None),
                "scope": "Every declared edit tensor, pre-existing gradient buffer, gradient flag, initial overlay, revision and transaction history; source-file signatures remain checked."}

    try:
        runtime._cancel(cancel_check)
        runtime._ensure_model()
        initial_model, revision = runtime.model, runtime.revision
        initial_patch = runtime.workspace.patch()
        initial_patch.pop("created_at", None)
        initial_history = runtime.workspace.history()
        flags = [(parameter, parameter.requires_grad) for parameter in initial_model.parameters()]
        result.update(revision=revision, initial_patch_sha256=_digest(initial_patch),
                      initial_active_edit_count=len(initial_patch["edits"]), base_fingerprint=initial_patch["base"],
                      runtime=runtime.provenance())
        for cell in plan["cells"]:
            for step in cell["campaign"]["steps"]:
                name = step["tensor"]
                parameters[name] = runtime._executable_parameter(name)
        for parameter in parameters.values():
            if any(other is not parameter and other.untyped_storage().data_ptr() == parameter.untyped_storage().data_ptr()
                   for other in runtime._params.values()):
                raise ValueError("Replication does not support shared storage between distinct executable parameters")
        preexisting_gradients = [(parameter, parameter.grad) for parameter in initial_model.parameters()]
        if any(gradient is not None and gradient.layout != _torch().strided for _, gradient in preexisting_gradients):
            raise ValueError("Replication supports only dense pre-existing gradient buffers")
        snapshot_bytes = (sum(parameter.numel() * parameter.element_size() for parameter in parameters.values())
                          + sum(gradient.numel() * gradient.element_size() for _, gradient in preexisting_gradients
                                if gradient is not None))
        if snapshot_bytes > MAX_REPLICATION_SNAPSHOT_BYTES:
            raise ValueError("Replication selected-tensor snapshots exceed the 64 MiB budget")
        estimate = runtime.resource_estimate()
        if estimate["budget_bytes"] is not None and estimate["estimated_known_bytes"] + 2 * snapshot_bytes > estimate["budget_bytes"]:
            raise ValueError("Replication state snapshots exceed NWL_MEMORY_BUDGET_MB planning capacity")
        snapshots = {name: parameter.detach().cpu().clone() for name, parameter in parameters.items()}
        gradients = [(parameter, gradient, gradient.detach().cpu().clone() if gradient is not None else None)
                     for parameter, gradient in preexisting_gradients]
        snapshots_complete = True
        engine = RuntimeHarnessEngine(runtime, check_cancel=cancel_check)
        prepared, token_audit = _prepare_inputs(engine, plan["evaluation_dataset"], "holdout", cancel_check)
        evaluation_tokens = {tuple(pairs[0][0]) for _row, pairs, _audit in prepared}
        token_roles = []
        for cell in plan["cells"]:
            state_check()
            _token_checks(runtime, cell["campaign"])
            roles = {}
            for role, rows in _all_cohorts(cell["campaign"]):
                for row in rows:
                    tokens = tuple(runtime._encode(row["prompt"]) or [runtime._bos()])
                    if tokens in evaluation_tokens:
                        raise ValueError("Token-identical evaluation and campaign prompts overlap")
                    roles[_digest(list(tokens))] = role
            token_roles.append((cell["id"], roles))
        result["data_reuse"].update(token_check_requires_model=False, runtime_token_audit=token_audit,
                                    token_sequences=_reuse_summary(token_roles), token_overlap_with_evaluation=0)
        proposals = []
        result["phase"] = "campaigns"
        for position, (cell, record) in enumerate(zip(plan["cells"], result["cells"])):
            active_cell = record
            state_check()
            record.update(status="running", phase="campaign")
            campaign_started = time.perf_counter()
            campaign = run_campaign(runtime, cell["campaign"], cancel_check=cancel_check)
            record["campaign_elapsed_seconds"] = time.perf_counter() - campaign_started
            record["campaign_result"] = _campaign_summary(campaign)
            record["audit_reuse_within_study"] = _observed_audit_reuse(record, result["cells"][:position])
            state_check()
            record.update(status="candidate_ready", phase="awaiting_shared_evaluation")
            proposals.append(copy.deepcopy(campaign["changes"]) if campaign["accepted"] else [])
            if len(_canonical(result)) > MAX_REPLICATION_REPORT_BYTES:
                raise ValueError("Replication report exceeds the 8 MiB evidence budget")
        active_cell = None
        result["phase"] = "baseline_evaluation"
        state_check()
        baseline = _measure(engine, prepared, plan["normalization"], cancel_check)
        result["baseline"] = _measurement_summary(baseline)
        state_check()
        result["phase"] = "candidate_evaluation"
        for record, changes in zip(result["cells"], proposals):
            active_cell = record
            state_check()
            record.update(status="running", phase="evaluation")
            evaluation_started = time.perf_counter()
            if not changes:
                measured = baseline
                record["reused_baseline_measurement"] = True
                record["evaluation_policy"] = "Rejected campaign keeps the unchanged initial-current model; verified baseline measurements are reused."
                record["additional_evaluation_forward_calls"] = 0
            else:
                record["reused_baseline_measurement"] = False
                grouped = {}
                for change in changes:
                    name = change["tensor"]
                    if name not in record["tensors"]:
                        raise ValueError("Replication proposal contains an undeclared tensor")
                    parameter = parameters[name]
                    index = runtime._indices(parameter, change["indices"])
                    if float(parameter[index].detach()) != change["old_value"]:
                        raise ValueError("Replication candidate is not relative to the initial-current model")
                    grouped.setdefault(name, []).append((index, change["new_value"]))
                with ExitStack() as stack:
                    for name, entries in grouped.items():
                        for start in range(0, len(entries), MAX_DIRECTION_COORDINATES):
                            chunk = entries[start:start + MAX_DIRECTION_COORDINATES]
                            stack.enter_context(runtime._temporary_sparse(parameters[name], [index for index, _ in chunk],
                                                                          [value for _, value in chunk]))
                    state_check(values=False)
                    measured = _measure(engine, prepared, plan["normalization"], cancel_check)
                state_check()
                record["evaluation_policy"] = "Measure the prespecified accepted candidate once, then restore the initial-current model."
                record["additional_evaluation_forward_calls"] = measured["cost"]["model_forward_calls"]
            record.update(evaluation=_measurement_summary(measured), difference=_cell_difference(baseline, measured),
                          evaluation_elapsed_seconds=time.perf_counter() - evaluation_started,
                          status="completed", phase="completed")
            if len(_canonical(result)) > MAX_REPLICATION_REPORT_BYTES:
                raise ValueError("Replication report exceeds the 8 MiB evidence budget")
        active_cell = None
        state_check()
        result["aggregate"] = summarize_replications(result["cells"], bootstrap_samples=plan["bootstrap_samples"],
                                                     bootstrap_seed=plan["bootstrap_seed"])
        result["aggregate"]["normalization"] = plan["normalization"]
        result["restoration"] = restore()
        if not all(result["restoration"][key] for key in ("selected_tensors_restored", "workspace_unchanged",
                                                        "gradient_flags_restored", "gradient_buffers_restored")):
            raise ValueError("Replication restoration could not be verified")
        result.update(status="completed", phase="completed", elapsed_seconds=time.perf_counter() - started)
        if len(_canonical(result)) > MAX_REPLICATION_REPORT_BYTES:
            raise ValueError("Replication report exceeds the 8 MiB evidence budget")
        return result
    except BaseException as exc:
        cancelled = isinstance(exc, (JobCancelled, KeyboardInterrupt, InterruptedError))
        status = "cancelled" if cancelled else "failed"
        if active_cell is not None:
            active_cell.update(status=status)
            if active_cell["phase"] == "campaign" and active_cell["campaign_result"] is None:
                active_cell["audit_observation_status"] = "Unknown: the campaign did not return a complete report; some audit inputs may have been observed."
        result["restoration"] = restore()
        result["elapsed_seconds"] = time.perf_counter() - started
        partial = _partial(result, status, result["phase"], exc)
        error = ReplicationCancelled if cancelled else ReplicationError
        raise error(f"Replication {status} during {result['phase']}: {str(exc)[:2048]}", partial) from exc
