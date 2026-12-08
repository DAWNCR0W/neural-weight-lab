"""Frozen, bounded sequential-edit experiments with an untouched final audit.

Campaigns only simulate edits in the loaded model. Their resulting proposal is
relative to the initial *current* workspace, and must be applied separately.
All active interventions are unwound before returning or propagating an error.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from contextlib import ExitStack

from .evaluation import normalized_text
from .runtime import SCORE_NAME, _NonFiniteScoreError, _finite_mean

CAMPAIGN_SCHEMA = "nwl-edit-campaign-v1"
CAMPAIGN_REPORT_SCHEMA = "nwl-edit-campaign-report-v1"
PROMPT_FINGERPRINT_SCHEME = "nwl-prompt-token-ids-v1"
MAX_CAMPAIGN_BYTES = 262_144
MAX_CAMPAIGN_STEPS = 8
MAX_CAMPAIGN_COORDINATES = 16_384
MAX_CAMPAIGN_REPORT_BYTES = 8 * 1024 * 1024


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate campaign JSON key: {key}")
        result[key] = value
    return result


def _bad_number(value):
    raise ValueError(f"Campaign JSON cannot contain {value}")


def _mapping(value, allowed, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {name} fields: {', '.join(sorted(map(str, unknown)))}")


def _text(value, name, maximum, *, empty=False):
    if not isinstance(value, str) or len(value) > maximum or (not empty and not value):
        raise ValueError(f"{name} must be a {'possibly empty ' if empty else 'nonempty '}string of at most {maximum} characters")
    return value


def _integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _finite(value, name, minimum=0.0, maximum=100.0):
    try:
        number = float(value) if not isinstance(value, bool) and isinstance(value, (int, float)) else math.nan
    except (OverflowError, ValueError):
        number = math.nan
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError(f"{name} must be finite and between {minimum} and {maximum}")
    return number


def _examples(value, name, maximum):
    if not isinstance(value, list) or not 1 <= len(value) <= maximum:
        raise ValueError(f"{name} needs 1 to {maximum} examples")
    rows = []
    for index, row in enumerate(value):
        label = f"{name}[{index}]"
        _mapping(row, {"prompt", "target", "group"}, label)
        prompt = _text(row.get("prompt"), f"{label}.prompt", 8192, empty=True)
        target = _text(row.get("target"), f"{label}.target", 2048)
        group = _text(row.get("group", "default"), f"{label}.group", 80)
        if len(prompt) + len(target) > 8192:
            raise ValueError(f"{label} exceeds 8192 combined characters")
        rows.append({"prompt": prompt, "target": target, "group": group})
    return rows


def _all_cohorts(plan):
    yield "preserve", plan["preserve_examples"]
    for step in plan["steps"]:
        yield f"{step['id']}:target", step["target_examples"]
        yield f"{step['id']}:holdout", step["holdout_examples"]
    yield "audit", plan["audit_examples"]


def validate_campaign(plan: str | dict) -> dict:
    """Copy a strict plan, fill defaults and regenerate its identity metadata.

    This function checks text separation only. Actual token separation and all
    context budgets are checked against the selected model before any scoring.
    Revalidating a returned object does not trust its supplied derived fields.
    """
    if isinstance(plan, str):
        if len(plan.encode("utf-8")) > MAX_CAMPAIGN_BYTES:
            raise ValueError(f"Campaign input must be at most {MAX_CAMPAIGN_BYTES} bytes")
        plan = json.loads(plan, object_pairs_hook=_object, parse_constant=_bad_number)
    derived = {"plan_sha256", "counts", "leakage_checks"}
    allowed = {"schema", "name", "steps", "preserve_examples", "audit_examples", "protect_previous_targets",
               "max_cumulative_preserve_drop", "max_previous_target_drop", "max_audit_drop"} | derived
    _mapping(plan, allowed, "campaign")
    if plan.get("schema", CAMPAIGN_SCHEMA) != CAMPAIGN_SCHEMA:
        raise ValueError("Unsupported campaign schema")
    steps = plan.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_CAMPAIGN_STEPS:
        raise ValueError(f"Campaign needs 1 to {MAX_CAMPAIGN_STEPS} ordered steps")
    protect = plan.get("protect_previous_targets", True)
    if type(protect) is not bool:
        raise ValueError("protect_previous_targets must be a boolean")
    canonical = {
        "schema": CAMPAIGN_SCHEMA,
        "name": _text(plan.get("name", "Sequential edit campaign"), "name", 120),
        "preserve_examples": _examples(plan.get("preserve_examples"), "preserve_examples", 16),
        "audit_examples": _examples(plan.get("audit_examples"), "audit_examples", 32),
        "protect_previous_targets": protect,
        "max_cumulative_preserve_drop": _finite(plan.get("max_cumulative_preserve_drop", 0.001), "max_cumulative_preserve_drop"),
        "max_previous_target_drop": _finite(plan.get("max_previous_target_drop", 0.001), "max_previous_target_drop"),
        "max_audit_drop": (None if plan.get("max_audit_drop", 0.001) is None
                           else _finite(plan.get("max_audit_drop", 0.001), "max_audit_drop")),
        "steps": [],
    }
    identifiers = set()
    for index, step in enumerate(steps):
        _mapping(step, {"id", "tensor", "target_examples", "holdout_examples", "step_size", "max_parameters",
                        "max_backtracks", "min_target_gain", "max_preserve_drop", "max_holdout_drop"}, f"step {index + 1}")
        identifier = step.get("id", f"step-{index + 1}")
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", identifier) or identifier in identifiers:
            raise ValueError("Campaign step IDs must be unique 1..64 character ASCII identifiers")
        identifiers.add(identifier)
        radius = _finite(step.get("step_size", 0.01), "step_size", 0, 1)
        if not radius:
            raise ValueError("step_size must be greater than zero")
        canonical["steps"].append({
            "id": identifier,
            "tensor": _text(step.get("tensor"), "tensor", 2048),
            "target_examples": _examples(step.get("target_examples"), f"{identifier}.target_examples", 4),
            "holdout_examples": _examples(step.get("holdout_examples"), f"{identifier}.holdout_examples", 8),
            "step_size": radius,
            "max_parameters": _integer(step.get("max_parameters", 256), "max_parameters", 1, 4096),
            "max_backtracks": _integer(step.get("max_backtracks", 8), "max_backtracks", 0, 12),
            "min_target_gain": _finite(step.get("min_target_gain", 0.0), "min_target_gain"),
            "max_preserve_drop": _finite(step.get("max_preserve_drop", 0.001), "max_preserve_drop"),
            "max_holdout_drop": _finite(step.get("max_holdout_drop", 0.001), "max_holdout_drop"),
        })
    if sum(step["max_parameters"] for step in canonical["steps"]) > MAX_CAMPAIGN_COORDINATES:
        raise ValueError(f"Campaign total coordinate budget must not exceed {MAX_CAMPAIGN_COORDINATES}")
    seen, count = {}, 0
    for name, rows in _all_cohorts(canonical):
        count += len(rows)
        for row in rows:
            key = normalized_text(row["prompt"])
            if key in seen:
                raise ValueError(f"Duplicate or overlapping campaign prompt in {seen[key]} and {name}; all cohorts must be disjoint")
            seen[key] = name
    encoded = json.dumps(canonical, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > MAX_CAMPAIGN_BYTES:
        raise ValueError(f"Canonical campaign must be at most {MAX_CAMPAIGN_BYTES} bytes")
    return {**canonical, "plan_sha256": _digest(canonical),
            "counts": {"steps": len(steps), "examples": count,
                       "target_examples": sum(len(step["target_examples"]) for step in canonical["steps"]),
                       "coordinate_budget": sum(step["max_parameters"] for step in canonical["steps"])},
            "leakage_checks": {"normalized_prompt_disjoint": True, "token_prompt_disjoint": False,
                               "token_check_requires_model": True}}


def _token_checks(runtime, plan):
    seen, fingerprints = {}, {}
    for name, rows in _all_cohorts(plan):
        fingerprints[name] = []
        for row in rows:
            prompt = runtime._encode(row["prompt"]) or [runtime._bos()]
            target = runtime._encode(row["target"])
            if not target or len(prompt) + len(target) > runtime._context_limit():
                raise ValueError(f"Campaign {name} has an empty encoded target or exceeds the research context budget")
            fingerprint = _digest({"scheme": PROMPT_FINGERPRINT_SCHEME, "input_ids": prompt})
            if fingerprint in seen:
                raise ValueError(f"Token-identical campaign prompts overlap in {seen[fingerprint]} and {name}")
            seen[fingerprint] = name
            fingerprints[name].append(fingerprint)
    return fingerprints


def _measure(runtime, rows, cancel_check):
    report = runtime.evaluate(rows, cancel_check=cancel_check)
    runtime._comparison(report, report)  # Validate every score and group, not only the mean.
    return report


def _delta(before, after):
    value = after - before
    if not all(math.isfinite(v) for v in (before, after, value)):
        raise _NonFiniteScoreError("Campaign comparison has a non-finite score or difference")
    return value


def _retention(columns, scores, acquired, best, accepted_ids, *, final=False):
    rows = []
    for index in sorted(acquired):
        rows.append({"id": columns[index]["id"], "step_id": columns[index]["step_id"],
                     "score": scores[index], "acceptance_score": acquired[index], "best_score": best[index],
                     "change_since_acceptance": _delta(acquired[index], scores[index]),
                     "change_from_best": _delta(best[index], scores[index])})
    groups = []
    for identifier in accepted_ids:
        group = [row for row in rows if row["step_id"] == identifier]
        groups.append({"step_id": identifier, "examples": len(group),
                       "mean_change_since_acceptance": _finite_mean(row["change_since_acceptance"] for row in group),
                       "worst_change_since_acceptance": min(row["change_since_acceptance"] for row in group)})
    earlier = groups[:-1] if final else groups
    return {"examples": rows, "steps": groups,
            "worst_change_since_acceptance": min((row["change_since_acceptance"] for row in rows), default=None),
            "worst_change_from_best": min((row["change_from_best"] for row in rows), default=None),
            "backward_transfer_mean": (_finite_mean(row["mean_change_since_acceptance"] for row in earlier)
                                       if earlier else None),
            "backward_transfer_step_count": len(earlier),
            "reference": "Per-target score immediately after its own accepted edit; prior best is a separate diagnostic. Backward transfer averages prior acquired step means; the final summary excludes the most recent acquired step.",
            "scope": "Reused edit targets and mean target-token log probability, not independent holdout accuracy."}


def _proposal_summary(proposal):
    names = ("accepted", "rejection_reason", "target_change", "preserve_change", "holdout_evaluated",
             "step_l2", "trust_radius", "constraint_rank", "retained_gradient_fraction", "proposed_parameters",
             "line_search", "thresholds", "holdout_policy")
    result = {name: proposal.get(name) for name in names}
    holdout = proposal.get("holdout_report")
    result["holdout_worst_example_change"] = holdout.get("worst_example_change") if holdout else None
    result["holdout_worst_group_change"] = holdout.get("worst_group_change") if holdout else None
    return result


def run_campaign(runtime, plan: str | dict, cancel_check=None) -> dict:
    """Simulate a frozen sequence, audit its final candidate once, then restore.

    The caller must serialize this operation with other model/workspace use.
    Final audit outcomes never choose a step, retry, coordinate or step size.
    A new invocation with the same audit is a reuse, not a fresh holdout.
    """
    plan = validate_campaign(plan)
    runtime._cancel(cancel_check)
    runtime._ensure_model()
    initial_model, revision = runtime.model, runtime.revision
    flags = [(parameter, parameter.requires_grad) for parameter in initial_model.parameters()]
    patch = runtime.workspace.patch()
    patch_identity = {key: value for key, value in patch.items() if key != "created_at"}
    fingerprints = _token_checks(runtime, plan)
    parameters = {}
    for step in plan["steps"]:
        name = step["tensor"]
        if name not in runtime._tensor_meta:
            raise ValueError("Campaign tensors must be stored checkpoint parameters")
        parameter = runtime._executable_parameter(name)
        pointer = parameter.untyped_storage().data_ptr()
        if any(other is not parameter and other.untyped_storage().data_ptr() == pointer
               for other in runtime._params.values()):
            raise ValueError("Campaigns do not support shared storage between distinct executable parameters")
        parameters[name] = parameter

    def check():
        runtime._cancel(cancel_check)
        runtime._check_provenance()
        runtime.workspace._ensure_unchanged()
        if runtime.revision != revision or runtime.model is not initial_model:
            raise ValueError("Model or workspace changed during the campaign")

    columns, targets = [], []
    for step in plan["steps"]:
        for index, example in enumerate(step["target_examples"]):
            columns.append({"id": f"{step['id']}:{index + 1}", "step_id": step["id"], **example})
            targets.append(example)
    result = {"schema": CAMPAIGN_REPORT_SCHEMA, "name": plan["name"], "plan": plan,
              "plan_sha256": plan["plan_sha256"], "revision": revision, "score_name": SCORE_NAME,
              "base_fingerprint": patch["base"], "initial_patch_sha256": _digest(patch_identity),
              "initial_active_edit_count": len(patch["edits"]), "runtime": runtime.provenance(),
              "accepted": False, "applied": False, "changes": [], "rejection_reason": None,
              "steps": [], "accepted_steps": 0, "rejected_steps": 0,
              "audit_evaluated": False, "audit_report": None, "audit_error": None,
              "audit_gate_enforced": plan["max_audit_drop"] is not None,
              "audit_examples_sha256": _digest([{key: row[key] for key in ("prompt", "target")}
                                                for row in plan["audit_examples"]]),
              "audit_prompt_token_sha256": fingerprints["audit"],
              "leakage_checks": {"normalized_prompt_disjoint": True, "token_prompt_disjoint": True,
                                 "prompt_fingerprint_scheme": PROMPT_FINGERPRINT_SCHEME,
                                 "token_fingerprints": fingerprints,
                                 "cross_run_audit_reuse_checked": False},
              "audit_policy": "One final comparison after the frozen sequence. Audit scores never select steps or retry the campaign. Prior or later use of these audit inputs must be tracked externally; this module does not establish cross-run independence.",
              "interpretation": "Empirical surrogate-score gates on the supplied data. Local target gain does not ensure every final target exceeds its initial score. Retention targets are reused selection data; token separation is not semantic decontamination or a guarantee of general capability preservation."}
    acquired, best, accepted_ids, initial_values = {}, {}, [], {}
    audit_after, net_changes = None, []
    try:
        check()
        before_targets = _measure(runtime, targets, cancel_check)
        before_preserve = _measure(runtime, plan["preserve_examples"], cancel_check)
        current_targets, current_preserve = before_targets, before_preserve
        result["initial_targets"] = before_targets
        result["target_score_matrix"] = {"columns": columns, "rows": [
            {"after_step_id": None, "scores": [row["score"] for row in before_targets["examples"]]}]}
        with ExitStack() as accepted_stack:
            for step in plan["steps"]:
                check()
                previous_targets = [targets[index] for index in sorted(acquired)]
                preserve = plan["preserve_examples"] + (previous_targets if plan["protect_previous_targets"] else [])
                options = {key: step[key] for key in ("tensor", "step_size", "max_parameters", "max_backtracks",
                                                       "min_target_gain", "max_preserve_drop", "max_holdout_drop")}
                proposal = runtime.optimize_guarded(step["target_examples"], preserve, step["holdout_examples"],
                                                    cancel_check=cancel_check, **options)
                check()
                record = {"id": step["id"], "accepted": False, "reason": proposal.get("rejection_reason"),
                          "local_proposal": _proposal_summary(proposal), "cumulative_preserve_report": None,
                          "previous_target_retention": None, "candidate_changes": []}
                result["steps"].append(record)
                if not proposal["accepted"]:
                    continue
                changes = proposal["changes"]
                if not changes:
                    record["reason"] = "The local optimizer returned no effective changes."
                    continue
                parameter = parameters[step["tensor"]]
                indices, values = [], []
                for change in changes:
                    if change["tensor"] != step["tensor"]:
                        raise ValueError("A campaign step returned a change outside its declared tensor")
                    index = runtime._indices(parameter, change["indices"])
                    current = float(parameter[index].detach())
                    if not math.isfinite(current) or current != change["old_value"]:
                        raise ValueError("Campaign proposal old value no longer matches its simulated model")
                    value = runtime._quantized(step["tensor"], change["new_value"])
                    if value != change["new_value"]:
                        raise ValueError("Campaign proposal was not rounded to its checkpoint dtype")
                    initial_values.setdefault((step["tensor"], index), current)
                    indices.append(index)
                    values.append(value)
                record["candidate_changes"] = changes
                with ExitStack() as candidate_stack:
                    candidate_stack.enter_context(runtime._temporary_sparse(parameter, indices, values))
                    check()
                    try:
                        measured_preserve = _measure(runtime, plan["preserve_examples"], cancel_check)
                        cumulative = runtime._comparison(before_preserve, measured_preserve)
                        measured_targets = _measure(runtime, targets, cancel_check)
                        scores = [row["score"] for row in measured_targets["examples"]]
                        retention = _retention(columns, scores, acquired, best, accepted_ids)
                    except _NonFiniteScoreError:
                        record["reason"] = "Non-finite cumulative preservation or retention evidence; step rejected."
                        continue
                    record.update(cumulative_preserve_report=cumulative, previous_target_retention=retention)
                    if min(cumulative["worst_example_change"], cumulative["worst_group_change"]) < -plan["max_cumulative_preserve_drop"]:
                        record["reason"] = "Cumulative preservation drop from the initial current model exceeded its limit."
                        continue
                    if (retention["worst_change_since_acceptance"] is not None
                            and retention["worst_change_since_acceptance"] < -plan["max_previous_target_drop"]):
                        record["reason"] = "An earlier accepted target regressed beyond its acquisition-score limit."
                        continue
                    check()
                    # Transfer cleanup ownership only after all non-audit gates
                    # pass; rejected candidates immediately restore prior edits.
                    accepted_stack.enter_context(candidate_stack.pop_all())
                    record.update(accepted=True, reason=None)
                    accepted_ids.append(step["id"])
                    for index, column in enumerate(columns):
                        if column["step_id"] == step["id"]:
                            acquired[index] = scores[index]
                            best[index] = scores[index]
                        elif index in best:
                            best[index] = max(best[index], scores[index])
                    current_preserve, current_targets = measured_preserve, measured_targets
                    result["target_score_matrix"]["rows"].append({"after_step_id": step["id"], "scores": scores})
            check()
            for (name, index), old in sorted(initial_values.items()):
                new = float(parameters[name][index].detach())
                if not math.isfinite(new):
                    raise _NonFiniteScoreError("Final campaign weights must be finite")
                if new != old:
                    net_changes.append({"tensor": name, "indices": list(index), "old_value": old, "new_value": new})
            result["cumulative_preserve_report"] = runtime._comparison(before_preserve, current_preserve)
            result["target_report"] = runtime._comparison(before_targets, current_targets)
            result["retention_summary"] = _retention(columns, [row["score"] for row in current_targets["examples"]],
                                                       acquired, best, accepted_ids, final=True)
            if net_changes:
                result["audit_evaluated"] = True
                try:
                    audit_after = _measure(runtime, plan["audit_examples"], cancel_check)
                except _NonFiniteScoreError:
                    result["audit_error"] = "The final candidate produced non-finite audit evidence."
        # Every simulated edit is now restored. Only at this final stage is the
        # initial-current audit baseline scored; it never reaches the optimizer.
        check()
        if result["audit_evaluated"]:
            try:
                audit_before = _measure(runtime, plan["audit_examples"], cancel_check)
                if audit_after is not None:
                    result["audit_report"] = runtime._comparison(audit_before, audit_after)
            except _NonFiniteScoreError:
                result["audit_error"] = "The initial-current audit or its comparison produced non-finite evidence."
        result["accepted_steps"] = len(accepted_ids)
        result["rejected_steps"] = len(plan["steps"]) - len(accepted_ids)
        if not net_changes:
            result["rejection_reason"] = "No nonzero cumulative proposal remained after the step gates."
        elif result["audit_error"]:
            result["rejection_reason"] = result["audit_error"]
        elif plan["max_audit_drop"] is not None and min(result["audit_report"]["worst_example_change"],
                                                         result["audit_report"]["worst_group_change"]) < -plan["max_audit_drop"]:
            result["rejection_reason"] = "The final untouched audit rejected the cumulative proposal; no campaign retry was performed."
        else:
            result.update(accepted=True, changes=net_changes)
        result["proposed_parameters"] = len(result["changes"])
        check()
        # Keep the result readable by the workbench's bounded journal reader.
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
        if len(encoded.encode("utf-8")) > MAX_CAMPAIGN_REPORT_BYTES:
            raise ValueError("Campaign report exceeds the 8 MiB evidence budget; use fewer steps or coordinates")
        return result
    except BaseException:
        # A caller violating the serialization contract may have triggered a
        # workspace resynchronization while temporary values were active.
        # Force the next operation to synchronize from the authoritative overlay.
        if runtime.model is initial_model:
            runtime._loaded_revision = None
        raise
    finally:
        for parameter, required in flags:
            parameter.requires_grad_(required)
