"""Frozen multi-task comparisons of actual generated answers.

Tasks are fixed conditions, not a sampled population of abilities. Version 1
resamples paired examples within tasks; version 2 jointly resamples explicitly
linked cases. Every task is prepared before the first scientific model score.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import hashlib
import json
import math
import random
import re
import time

import numpy as np

from .evaluation import (
    METRICS, SPLITS, _checkpoint_baseline, _difference, _generation_protocol,
    _loads, _prepare, _run, normalized_text, paired_bootstrap, paired_generation_diagnostics, parse_dataset,
)
from .jobs import JobCancelled
from .prompting import _assert_deterministic_tokenizer, parse_prompt_format, prepare_prompt_dataset
from .runtime import _torch

SUITE_SCHEMA = "nwl-evaluation-suite-v1"
SUITE_REPORT_SCHEMA = "nwl-evaluation-suite-report-v1"
LINKED_SUITE_SCHEMA = "nwl-evaluation-suite-v2"
LINKED_SUITE_REPORT_SCHEMA = "nwl-evaluation-suite-report-v2"
PRIMARY_METRIC = "normalized_exact_match"
MAX_SUITE_TASKS = 8
MAX_SUITE_EXAMPLES = 256
MAX_SUITE_DECLARED_EXAMPLES = 1024
MAX_SUITE_BYTES = 2 * 1024 * 1024
MAX_SUITE_REPORT_BYTES = 8 * 1024 * 1024
SUITE_REPORT_ANNOTATION_HEADROOM_BYTES = 64 * 1024
MAX_SUITE_SNAPSHOT_BYTES = 64 * 1024 * 1024


class SuiteError(RuntimeError):
    """An incomplete comparison with bounded, explicitly partial evidence."""

    def __init__(self, message, partial_result):
        super().__init__(message)
        self.partial_result = partial_result


class SuiteCancelled(JobCancelled):
    """Cancellation after temporary state restoration, retaining observations."""

    def __init__(self, message, partial_result):
        super().__init__(message)
        self.partial_result = partial_result


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _report_fits(value):
    # Match the job evidence serializer and reserve room for persistence status,
    # experiment IDs and bounded journal errors added by API/CLI wrappers.
    return len(_canonical(value)) <= MAX_SUITE_REPORT_BYTES - SUITE_REPORT_ANNOTATION_HEADROOM_BYTES


def _mapping(value, allowed, label):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"Invalid or unknown {label} fields")


def _name(value, label, limit=160):
    if not isinstance(value, str) or not 1 <= len(value) <= limit:
        raise ValueError(f"{label} must have 1 to {limit} characters")
    return value


def _linked_sampling(raw, selected):
    """Freeze a balanced mapping without inferring relatedness from row order."""
    _mapping(raw, {"unit", "cases"}, "linked-case sampling")
    if raw.get("unit") != "linked_case":
        raise ValueError("Version 2 sampling unit must be linked_case")
    cases = raw.get("cases")
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_SUITE_EXAMPLES:
        raise ValueError("Linked sampling requires 1 to 256 declared cases")
    identifiers, used, result = set(), {identity: set() for identity in selected}, []
    for case in cases:
        _mapping(case, {"id", "members"}, "linked case")
        identity = case.get("id")
        if (not isinstance(identity, str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", identity) is None
                or identity in identifiers):
            raise ValueError("Case IDs must be unique 1 to 64 character ASCII identifiers")
        identifiers.add(identity)
        members = case.get("members")
        if not isinstance(members, dict) or set(members) != set(selected):
            raise ValueError(f"Linked case {identity} must name every suite task exactly once")
        ordered = {}
        for task_id in sorted(selected):
            example_id = members[task_id]
            if not isinstance(example_id, str) or example_id not in selected[task_id]:
                raise ValueError(f"Linked case {identity} refers to an unselected or missing example in task {task_id}")
            if example_id in used[task_id]:
                raise ValueError(f"Selected example {task_id}/{example_id} appears in more than one linked case")
            used[task_id].add(example_id)
            ordered[task_id] = example_id
        result.append({"id": identity, "members": ordered})
    if any(used[identity] != rows for identity, rows in selected.items()):
        raise ValueError("Linked cases must cover every selected example exactly once; some examples have no case")
    return {"unit": "linked_case", "cases": sorted(result, key=lambda case: case["id"])}


def _require_authored_selected_ids(data, split):
    """Inspect the already validated source representation, before default IDs."""
    if isinstance(data, str):
        text = data.strip()
        try:
            data = _loads(text)
        except json.JSONDecodeError:
            data = [_loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        rows = [data] if "prompt" in data else data["examples"]
    else:
        rows = data
    if any(row["split"] == split and "id" not in row for row in rows):
        raise ValueError("Linked-suite selected rows require explicit example IDs; case links cannot use generated row-position IDs")


def parse_suite(data: str | dict) -> dict:
    """Validate and freeze input without importing or loading a model.

    All declared rows participate in cross-task text checks, including rows
    outside the selected split. Derived identities are regenerated on parsing.
    """
    if isinstance(data, str):
        if len(data.encode("utf-8")) > MAX_SUITE_BYTES:
            raise ValueError("Evaluation suite exceeds the 2 MiB input budget")
        data = _loads(data)
    try:
        _canonical(data)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError("Evaluation suite must contain finite JSON values") from exc
    allowed = {"schema", "name", "tasks", "suite_sha256", "counts", "leakage_checks"}
    if isinstance(data, dict) and data.get("schema") == LINKED_SUITE_SCHEMA:
        allowed.update({"sampling", "sampling_sha256"})
    _mapping(data, allowed, "evaluation suite")
    schema = data.get("schema", SUITE_SCHEMA)
    if schema not in (SUITE_SCHEMA, LINKED_SUITE_SCHEMA):
        raise ValueError("Unsupported evaluation suite schema")
    name = _name(data.get("name", "Frozen generated-answer comparison"), "Suite name")
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, list) or not 1 <= len(raw_tasks) <= MAX_SUITE_TASKS:
        raise ValueError(f"Evaluation suite requires 1 to {MAX_SUITE_TASKS} tasks")
    tasks, identifiers, prompts = [], set(), {}
    selected_count = declared_count = 0
    for raw in raw_tasks:
        _mapping(raw, {"id", "name", "dataset", "split", "max_new_tokens", "stop", "prompt_format"}, "suite task")
        identity = raw.get("id")
        if (not isinstance(identity, str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", identity) is None
                or identity in identifiers):
            raise ValueError("Task IDs must be unique 1 to 64 character ASCII identifiers")
        identifiers.add(identity)
        dataset = parse_dataset(raw.get("dataset"))
        split = raw.get("split", "holdout")
        if not isinstance(split, str) or split not in SPLITS:
            raise ValueError("Task split must be edit, validation, or holdout")
        if schema == LINKED_SUITE_SCHEMA:
            _require_authored_selected_ids(raw.get("dataset"), split)
        selected = dataset["split_counts"][split]
        if not 1 <= selected <= MAX_SUITE_EXAMPLES:
            raise ValueError("Every task needs 1 to 256 examples in its selected split")
        protocol = _generation_protocol(raw.get("max_new_tokens", 16), raw.get("stop", []))
        # An explicit null stop list must not silently choose another protocol.
        if raw.get("stop", []) is None:
            raise ValueError("Task stop must be an explicit list, not null")
        if len(set(protocol["stop"])) != len(protocol["stop"]):
            raise ValueError("Task stop sequences must be unique")
        prompt_format = parse_prompt_format(raw.get("prompt_format"))
        for row in dataset["examples"]:
            key = normalized_text(row["prompt"])
            label = f"{identity}/{row['id']}"
            if key in prompts:
                raise ValueError(f"Cross-task normalized prompt overlap: {prompts[key]} and {label}")
            prompts[key] = label
        selected_count += selected
        declared_count += len(dataset["examples"])
        tasks.append({"id": identity, "name": _name(raw.get("name", identity), "Task name"),
                      "dataset": dataset, "split": split, "max_new_tokens": protocol["max_new_tokens"],
                      "stop": protocol["stop"], "prompt_format": prompt_format})
    if selected_count > MAX_SUITE_EXAMPLES:
        raise ValueError(f"Suite selected-example budget exceeds {MAX_SUITE_EXAMPLES}")
    if declared_count > MAX_SUITE_DECLARED_EXAMPLES:
        raise ValueError(f"Suite declared-example budget exceeds {MAX_SUITE_DECLARED_EXAMPLES}")
    counts = {"tasks": len(tasks), "selected_examples": selected_count, "declared_examples": declared_count}
    if schema == LINKED_SUITE_SCHEMA:
        tasks.sort(key=lambda task: task["id"])
        for task in tasks:
            task["dataset"] = parse_dataset({**task["dataset"], "examples": sorted(
                task["dataset"]["examples"], key=lambda row: row["id"])})
        sampling = _linked_sampling(data.get("sampling"), {
            task["id"]: {row["id"] for row in task["dataset"]["examples"] if row["split"] == task["split"]}
            for task in tasks})
        counts["linked_cases"] = len(sampling["cases"])
    canonical = {"schema": schema, "name": name, "tasks": tasks}
    if schema == LINKED_SUITE_SCHEMA:
        canonical["sampling"] = sampling
    if len(_canonical(canonical)) > MAX_SUITE_BYTES:
        raise ValueError("Canonical evaluation suite exceeds the 2 MiB budget")
    result = {**canonical, "suite_sha256": _digest(canonical), "counts": counts,
            "leakage_checks": {"cross_task_normalized_prompt_collisions": 0,
                               "token_check_requires_model": True,
                               "normalization": "Unicode NFKC, casefold, whitespace collapse; punctuation retained",
                               "scope": "All declared rows in this suite only. No semantic-paraphrase, external-use, or pretraining independence claim."}}
    if schema == LINKED_SUITE_SCHEMA:
        result["sampling_sha256"] = _digest(sampling)
    return result


def _finite_mean(values):
    values = list(values)
    if not values or any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in values):
        raise ValueError("Suite summaries need nonempty finite numeric measurements")
    result = math.fsum(float(x) / len(values) for x in values)
    if not math.isfinite(result):
        raise ValueError("Suite summary exceeds finite numeric range")
    return result


def _task_results(tasks):
    """Validate paired measurements and collect fixed-task descriptive scores."""
    if (not isinstance(tasks, list) or not 1 <= len(tasks) <= MAX_SUITE_TASKS
            or any(not isinstance(task, dict) or task.get("status") != "completed" for task in tasks)):
        raise ValueError("Every planned task must complete before suite aggregation")
    identifiers, per_task, deltas = set(), [], []
    for task in tasks:
        identity = task.get("id")
        if not isinstance(identity, str) or identity in identifiers:
            raise ValueError("Suite summary task identities must be unique")
        identifiers.add(identity)
        comparison = task.get("comparison") or {}
        before, after = (comparison.get(key, {}).get("examples") for key in ("baseline", "current"))
        if (not isinstance(before, list) or not isinstance(after, list) or not 1 <= len(before) <= MAX_SUITE_EXAMPLES
                or [(row.get("id"), row.get("group"), row.get("split")) for row in before]
                != [(row.get("id"), row.get("group"), row.get("split")) for row in after]
                or len({row.get("id") for row in before}) != len(before)):
            raise ValueError("Suite task measurements must retain their paired example identities")
        metrics = {}
        for metric in METRICS:
            old = [row["metrics"][metric] for row in before]
            new = [row["metrics"][metric] for row in after]
            baseline, current = _finite_mean(old), _finite_mean(new)
            if metric == PRIMARY_METRIC and any(value not in (0.0, 1.0) for value in old + new):
                raise ValueError("Normalized exact-match observations must be binary")
            changes = [b - a for a, b in zip(old, new)]
            delta = _finite_mean(changes)
            metrics[metric] = {"baseline": baseline, "current": current, "delta": delta,
                               "worst_example_delta": min(changes),
                               "regressed_examples": sum(value < 0 for value in changes),
                               "improved_examples": sum(value > 0 for value in changes)}
            if metric == PRIMARY_METRIC:
                deltas.append(np.asarray(changes, dtype=np.float64))
        primary = metrics[PRIMARY_METRIC]
        per_task.append({"id": identity, "name": task.get("name", identity), "examples": len(before),
                         "weight": 1 / len(tasks), **primary, "metrics": metrics})
    total = sum(task["examples"] for task in per_task)
    if total > MAX_SUITE_EXAMPLES:
        raise ValueError("Suite summary exceeds the total selected-example budget")
    return per_task, deltas, total


def summarize_suite(tasks, *, bootstrap_samples=1000, seed=1729, sampling=None):
    """Summarize fixed tasks under their explicitly declared sampling design."""
    paired_bootstrap([0.0], samples=bootstrap_samples, seed=seed)
    if sampling is not None:
        return _summarize_linked_suite(tasks, sampling, bootstrap_samples, seed)
    per_task, deltas, total = _task_results(tasks)
    primary_delta = _finite_mean(task["delta"] for task in per_task)
    interval = {"method": "Stratified paired-example percentile bootstrap of the equal-weight fixed-task mean",
                "confidence": 0.95, "samples": bootstrap_samples, "seed": seed,
                "task_count": len(tasks), "example_count": total, "mean_delta": primary_delta,
                "interval": None, "task_resampling": False,
                "assumption": "Examples are representative independent sampling units within each task, and task samples are independent. Task weights and task membership remain fixed; no task/model/ability-population uncertainty is estimated."}
    warnings = []
    if any(len(values) < 20 for values in deltas):
        warnings.append("At least one task has fewer than 20 examples; small-sample percentile intervals can be unstable.")
    if any(len(values) < 2 for values in deltas):
        interval["status"] = "insufficient_examples"
        warnings.append("At least one task has only one example; no suite interval is reported.")
    else:
        rng = np.random.Generator(np.random.PCG64(seed))
        means = np.zeros(bootstrap_samples, dtype=np.float64)
        for values in deltas:
            indices = rng.integers(0, len(values), size=(bootstrap_samples, len(values)))
            means += (values[indices] / len(values)).sum(axis=1) / len(tasks)
        interval.update(status="estimated", interval=[float(x) for x in np.quantile(means, [0.025, 0.975])])
        if np.all(means == means[0]):
            warnings.append("The observed stratified bootstrap is degenerate; it does not establish zero population uncertainty.")
    interval["warnings"] = warnings
    secondary = {metric: {key: _finite_mean(task["metrics"][metric][key] for task in per_task)
                          for key in ("baseline", "current", "delta")}
                 for metric in METRICS if metric != PRIMARY_METRIC}
    return {"status": "complete", "tasks": len(tasks), "examples": total, "primary_metric": PRIMARY_METRIC,
            "weighting": "Each declared task receives equal weight; example counts do not change task weights.",
            "baseline": _finite_mean(task["baseline"] for task in per_task),
            "current": _finite_mean(task["current"] for task in per_task), "mean_delta": primary_delta,
            "primary_confidence_interval": interval, "task_results": per_task, "secondary_metrics": secondary,
            "worst_task_delta": min(task["delta"] for task in per_task),
            "worst_example_delta": min(task["worst_example_delta"] for task in per_task),
            "regressed_examples": sum(task["regressed_examples"] for task in per_task),
            "improved_examples": sum(task["improved_examples"] for task in per_task),
            "applied": False, "winner_selected": False,
            "multiplicity": "One fixed suite primary interval; per-task/group intervals and secondary scores are descriptive, without simultaneous-error or post-selection claims.",
            "interpretation": "An equal-weight summary of these declared generated-answer tasks, not a general capability score or proof of preserving unmeasured abilities."}


def _ordered_linked_tasks(tasks):
    """Pair by explicit identities before computing order-invariant summaries."""
    if (not isinstance(tasks, list) or not 1 <= len(tasks) <= MAX_SUITE_TASKS
            or any(not isinstance(task, dict) or task.get("status") != "completed" for task in tasks)):
        raise ValueError("Every planned task must complete before suite aggregation")
    identifiers, result = set(), []
    for task in tasks:
        identity = task.get("id")
        if not isinstance(identity, str) or identity in identifiers:
            raise ValueError("Suite summary task identities must be unique")
        identifiers.add(identity)
        comparison = task.get("comparison")
        if not isinstance(comparison, dict):
            raise ValueError("Linked task measurements need paired baseline/current records")
        ordered = dict(comparison)
        for condition in ("baseline", "current"):
            measured = comparison.get(condition)
            rows = measured.get("examples") if isinstance(measured, dict) else None
            if (not isinstance(rows, list) or not 1 <= len(rows) <= MAX_SUITE_EXAMPLES
                    or any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in rows)):
                raise ValueError("Linked task measurements need paired example identities")
            ordered[condition] = {**measured, "examples": sorted(rows, key=lambda row: row["id"])}
        result.append({**task, "comparison": ordered})
    return sorted(result, key=lambda task: task["id"])


def _summarize_linked_suite(tasks, sampling, bootstrap_samples, seed):
    tasks = _ordered_linked_tasks(tasks)
    per_task, _, total = _task_results(tasks)
    measured = {}
    for task in tasks:
        comparison = task["comparison"]
        before, after = (comparison[key]["examples"] for key in ("baseline", "current"))
        if any(not isinstance(row.get("completion"), str) for row in before + after):
            raise ValueError("Linked case outcomes require the recorded complete answer strings")
        measured[task["id"]] = ({row["id"]: row for row in before}, {row["id"]: row for row in after})
    sampling = _linked_sampling(sampling, {identity: set(pair[0]) for identity, pair in measured.items()})
    cases = []
    for case in sampling["cases"]:
        members = []
        for task_id, example_id in case["members"].items():
            before, after = (rows[example_id] for rows in measured[task_id])
            baseline, current = before["metrics"][PRIMARY_METRIC], after["metrics"][PRIMARY_METRIC]
            members.append({"task_id": task_id, "example_id": example_id,
                            "baseline": baseline, "current": current, "delta": current - baseline,
                            "normalized_completion_changed": normalized_text(before["completion"]) != normalized_text(after["completion"])})
        before, after = [row["baseline"] for row in members], [row["current"] for row in members]
        changes = [row["delta"] for row in members]
        cases.append({"id": case["id"], "members": dict(case["members"]),
                      "baseline": _finite_mean(before), "current": _finite_mean(after),
                      "mean_delta": _finite_mean(changes),
                      "baseline_all_correct": all(value == 1 for value in before),
                      "current_all_correct": all(value == 1 for value in after),
                      "baseline_correctness_consistent": len(set(before)) == 1,
                      "current_correctness_consistent": len(set(after)) == 1,
                      "any_regression": any(value < 0 for value in changes),
                      "any_improvement": any(value > 0 for value in changes),
                      "regressed_examples": sum(value < 0 for value in changes),
                      "improved_examples": sum(value > 0 for value in changes),
                      "normalized_completion_changes": sum(row["normalized_completion_changed"] for row in members),
                      "task_results": members})
    case_count, primary_delta = len(cases), _finite_mean(case["mean_delta"] for case in cases)
    interval = {"method": "Paired linked-case percentile bootstrap of the equal-weight fixed-task mean",
                "confidence": 0.95, "samples": bootstrap_samples, "seed": seed,
                "sampling_unit": "linked_case", "case_count": case_count, "task_count": len(tasks),
                "example_count": total, "mean_delta": primary_delta, "interval": None,
                "task_resampling": False, "joint_case_resampling": True,
                "assumption": "Declared cases are representative independent sampling units. Every task member and source/current pair stays together when its case is resampled. Tasks and phrasings remain fixed; no uncertainty over all tasks, phrasings, entities or models is estimated. Case IDs do not establish independence."}
    warnings = []
    if case_count < 20:
        warnings.append("Fewer than 20 linked cases are declared; small-sample percentile intervals can be unstable.")
    if case_count < 2:
        interval["status"] = "insufficient_cases"
        warnings.append("Only one linked case is declared; no suite interval is reported.")
    else:
        rng = np.random.Generator(np.random.PCG64(seed))
        # A case mean is linear in its fixed task vector, so sampling these
        # means is exactly joint resampling of every member of each case.
        values = np.asarray([case["mean_delta"] for case in cases], dtype=np.float64)
        indices = rng.integers(0, case_count, size=(bootstrap_samples, case_count))
        means = (values[indices] / case_count).sum(axis=1)
        interval.update(status="estimated", interval=[float(value) for value in np.quantile(means, [0.025, 0.975])])
        if np.all(means == means[0]):
            warnings.append("The observed linked-case bootstrap is degenerate; it does not establish zero population uncertainty.")
    if len(tasks) == 1:
        warnings.append("With one task per case, correctness consistency is always true and measures no cross-phrasing agreement.")
    interval["warnings"] = warnings
    secondary = {metric: {key: _finite_mean(task["metrics"][metric][key] for task in per_task)
                          for key in ("baseline", "current", "delta")}
                 for metric in METRICS if metric != PRIMARY_METRIC}
    outcomes = {f"{condition}_all_correct_cases": sum(case[f"{condition}_all_correct"] for case in cases)
                for condition in ("baseline", "current")}
    outcomes.update({f"{condition}_any_incorrect_cases": case_count - outcomes[f"{condition}_all_correct_cases"]
                     for condition in ("baseline", "current")})
    outcomes.update({f"{condition}_correctness_consistent_cases": sum(case[f"{condition}_correctness_consistent"] for case in cases)
                     for condition in ("baseline", "current")})
    outcomes.update(cases_with_any_regression=sum(case["any_regression"] for case in cases),
                    cases_with_any_improvement=sum(case["any_improvement"] for case in cases),
                    cases_with_normalized_completion_changes=sum(case["normalized_completion_changes"] > 0 for case in cases),
                    normalized_completion_changes=sum(case["normalized_completion_changes"] for case in cases))
    return {"status": "complete", "tasks": len(tasks), "examples": total, "primary_metric": PRIMARY_METRIC,
            "sampling_unit": "linked_case", "case_count": case_count, "answer_observations": total,
            "sampling_sha256": _digest(sampling),
            "weighting": "Each declared case and each fixed task within a case receive equal weight. The balanced design has one selected answer per task per case.",
            "baseline": _finite_mean(case["baseline"] for case in cases),
            "current": _finite_mean(case["current"] for case in cases), "mean_delta": primary_delta,
            "primary_confidence_interval": interval, "task_results": per_task, "secondary_metrics": secondary,
            "worst_task_delta": min(task["delta"] for task in per_task),
            "worst_example_delta": min(task["worst_example_delta"] for task in per_task),
            "worst_case_delta": min(case["mean_delta"] for case in cases),
            "regressed_examples": sum(task["regressed_examples"] for task in per_task),
            "improved_examples": sum(task["improved_examples"] for task in per_task),
            "case_results": cases, "case_outcomes": outcomes,
            "case_outcome_interpretation": "Correctness consistency means that all tested members have the same binary match status, including all-wrong cases. It does not establish correctness, semantic agreement, or paraphrase validity. Normalized completion changes compare each member with itself across conditions, not different phrasings with each other.",
            "applied": False, "winner_selected": False,
            "multiplicity": "One fixed linked-suite primary interval; per-task/group intervals and case outcomes are descriptive, without simultaneous-error or post-selection claims.",
            "interpretation": "A summary of the declared cases under these fixed prompts and answer rules, not a general capability score, a semantic judgment, or proof of preserving unmeasured abilities."}


def _patch(runtime):
    patch = runtime.workspace.patch()
    patch.pop("created_at", None)
    return patch


class _SuiteState:
    """Bounded snapshots of state this read-only protocol can temporarily alter."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.patch = _patch(runtime)
        self.history = runtime.workspace.history()
        self.revision = runtime.revision
        self.model = None
        self.tokenizer, self.eos_ids = None, None
        self.values, self.flags, self.gradients, self.training = [], [], [], []
        self.snapshot_bytes = 0

    def capture(self):
        runtime, torch = self.runtime, _torch()
        runtime._assert_probe_hooks_absent()
        _assert_deterministic_tokenizer(runtime)
        training = [(module, module.training) for module in runtime.model.modules()]
        if any(flag for _, flag in training):
            raise ValueError("Evaluation suite requires evaluation mode on every module")
        flags = [(parameter, parameter.requires_grad) for parameter in runtime.model.parameters()]
        gradients = [(parameter, parameter.grad) for parameter, _ in flags]
        if any(value is not None and value.layout != torch.strided for _, value in gradients):
            raise ValueError("Evaluation suite supports only dense pre-existing gradient buffers")
        grouped, state = defaultdict(list), runtime._checkpoint_state()
        for edit in self.patch["edits"]:
            value = state.get(edit["tensor"])
            if value is None:
                raise ValueError("An edited tensor is missing from the executable model")
            indices = tuple(edit["indices"])
            if len(indices) != value.ndim or any(type(i) is not int or not 0 <= i < size for i, size in zip(indices, value.shape)):
                raise ValueError("An edited coordinate is invalid for the executable model")
            grouped[edit["tensor"]].append(indices)
        self.snapshot_bytes = (sum(value.numel() * value.element_size() for _, value in gradients if value is not None)
                               + sum(len(indices) * (state[name].element_size() + 8 * state[name].ndim)
                                     for name, indices in grouped.items()))
        if self.snapshot_bytes > MAX_SUITE_SNAPSHOT_BYTES:
            raise ValueError("Evaluation suite state snapshots exceed the 64 MiB budget")
        estimate = runtime.resource_estimate()
        if estimate["budget_bytes"] is not None and estimate["estimated_known_bytes"] + 2 * self.snapshot_bytes > estimate["budget_bytes"]:
            raise ValueError("Evaluation suite state snapshots exceed NWL_MEMORY_BUDGET_MB planning capacity")
        # Eligibility failures do not take ownership of caller state. Once
        # eligible, capture every bounded snapshot before any baseline write.
        self.model, self.training, self.flags = runtime.model, training, flags
        self.tokenizer, self.eos_ids = runtime.tokenizer, tuple(sorted(runtime._eos_ids()))
        self.gradients = [(parameter, value, value.detach().cpu().clone() if value is not None else None)
                          for parameter, value in gradients]
        for name, indices in grouped.items():
            value = state[name]
            index = tuple(torch.tensor([row[axis] for row in indices], dtype=torch.long, device=value.device)
                          for axis in range(value.ndim)) if value.ndim else ()
            self.values.append((value, index, value[index].detach().cpu().clone()))
        self.check()

    def check(self):
        runtime, torch = self.runtime, _torch()
        runtime._check_provenance()
        runtime.workspace._ensure_unchanged()
        if runtime.revision != self.revision or _patch(runtime) != self.patch or runtime.workspace.history() != self.history:
            raise ValueError("Workspace revision, edits or history changed during the evaluation suite")
        if self.model is not None:
            if runtime.model is not self.model:
                raise ValueError("Executable model changed during the evaluation suite")
            if runtime.tokenizer is not self.tokenizer:
                raise ValueError("Executable tokenizer changed during the evaluation suite")
            _assert_deterministic_tokenizer(runtime)
            if tuple(sorted(runtime._eos_ids())) != self.eos_ids:
                raise ValueError("Generation EOS IDs changed during the evaluation suite")
            runtime._assert_probe_hooks_absent()
            if any(module.training != expected for module, expected in self.training):
                raise ValueError("Module training state changed during the evaluation suite")
            if any(parameter.requires_grad != expected for parameter, expected in self.flags):
                raise ValueError("Gradient flags changed during the evaluation suite")
            if any(not torch.equal(value[index].detach().cpu(), saved) for value, index, saved in self.values):
                raise ValueError("Temporary baseline values were not restored during the evaluation suite")
            for parameter, original, saved in self.gradients:
                if parameter.grad is not original or (saved is not None and not torch.equal(original.detach().cpu(), saved)):
                    raise ValueError("Pre-existing gradient buffers changed during the evaluation suite")

    def restore(self):
        torch = _torch()
        restored = True
        with torch.no_grad():
            for value, index, saved in self.values:
                try:
                    value[index] = saved.to(value.device)
                except Exception:
                    restored = False
            for parameter, original, saved in self.gradients:
                try:
                    parameter.grad = original
                    if saved is not None:
                        original.copy_(saved.to(original.device))
                except Exception:
                    restored = False
        for parameter, flag in self.flags:
            try:
                parameter.requires_grad_(flag)
            except Exception:
                restored = False
        for module, flag in self.training:
            try:
                module.training = flag
            except Exception:
                restored = False
        verified, error = True, None
        try:
            self.check()
        except Exception as exc:
            verified, error = False, str(exc)[:1024]
            self.runtime._loaded_revision = None
        try:
            workspace_unchanged = (self.runtime.revision == self.revision
                                   and _patch(self.runtime) == self.patch
                                   and self.runtime.workspace.history() == self.history)
        except Exception:
            workspace_unchanged = False
        return {"initialized": self.model is not None, "restored": restored and verified,
                "workspace_unchanged": workspace_unchanged,
                "snapshot_bytes": self.snapshot_bytes, "edited_tensor_snapshots": len(self.values),
                "gradient_buffer_snapshots": sum(saved is not None for _, _, saved in self.gradients),
                "verification_error": error,
                "scope": "Temporary edited-coordinate values, existing gradient buffers and flags, module training flags, absent forward hooks, executable/tokenizer identity, effective EOS IDs, source signatures, overlay, revision and history. Unedited model values are not cloned."}


def _partial(result, status, phase, exc):
    result.update(status=status, phase=phase, aggregate=None,
                  error={"type": type(exc).__name__, "message": str(exc)[:2048]})
    if "generation_diagnostics" in result:
        result["generation_diagnostics"] = None
    try:
        if _report_fits(result):
            return copy.deepcopy(result)
    except (ValueError, TypeError, OverflowError, RecursionError):
        pass
    # Retain completed task statistics even when full prompts/completions exceed
    # the evidence budget. This is explicitly incomplete, never a new aggregate.
    tasks = []
    for task in result["tasks"]:
        record = {key: task.get(key) for key in ("id", "name", "status", "phase", "selected_examples")}
        comparison = task.get("comparison") or {}
        retained = {}
        for condition in ("baseline", "current", "difference"):
            value = comparison.get(condition)
            if not isinstance(value, dict):
                continue
            summary = {key: value.get(key) for key in ("aggregate", "groups", "cost", "generation_diagnostics") if key in value}
            try:
                _canonical(summary)
                retained[condition] = summary
            except (ValueError, TypeError, OverflowError, RecursionError):
                retained[condition] = {"omitted_invalid_statistics": True}
        record["comparison"] = retained
        tasks.append(record)
    partial = {"schema": result["schema"], "name": result["name"], "suite_sha256": result["suite_sha256"],
            "status": status, "phase": phase, "aggregate": None, "error": result["error"],
            "tasks": tasks, "restoration": result.get("restoration"), "partial_report_truncated": True,
            "applied": False, "winner_selected": False,
            "warning": "Detailed evidence exceeded its budget or contained invalid values. Available task statistics are retained; no suite aggregate was produced."}
    if "sampling" in result:
        partial.update(sampling=copy.deepcopy(result["sampling"]), sampling_sha256=result["sampling_sha256"],
                       protocol=copy.deepcopy(result["protocol"]))
    return partial


def _suite_generation_diagnostics(tasks, *, sampling=None):
    """Keep descriptive answer counts outside the unchanged weighted scores."""
    if not tasks or any(task.get("status") != "completed" for task in tasks):
        raise ValueError("Every task must complete before suite generation diagnostics")
    before, after = [], []
    for task in tasks:
        for condition, rows in (("baseline", before), ("current", after)):
            for row in task["comparison"][condition]["examples"]:
                rows.append({**row, "id": json.dumps([task["id"], row["id"]], ensure_ascii=False)})
    result = paired_generation_diagnostics(before, after)
    result.update(task_count=len(tasks), case_count=len(sampling["cases"]) if sampling else None,
                  counting="Raw answer-observation counts across the fixed tasks, not the equal-task score or an independent sample count. Linked task answers remain members of their declared cases.")
    return result


def _compare_suite(runtime, suite, bootstrap_samples, seed, check_cancel, progress):
    started = time.perf_counter()
    linked = suite["schema"] == LINKED_SUITE_SCHEMA
    result = {"schema": LINKED_SUITE_REPORT_SCHEMA if linked else SUITE_REPORT_SCHEMA,
              "name": suite["name"], "suite": suite,
              "suite_sha256": suite["suite_sha256"], "status": "running", "phase": "preflight",
              "aggregate": None, "applied": False, "winner_selected": False,
              "tasks": [{"id": task["id"], "name": task["name"], "status": "pending", "phase": "pending",
                         "selected_examples": task["dataset"]["split_counts"][task["split"]],
                         "prompt_manifest": None, "comparison": None} for task in suite["tasks"]],
              "protocol": {"primary_metric": PRIMARY_METRIC, "task_weighting": "equal",
                           "bootstrap_samples": bootstrap_samples, "bootstrap_seed": seed,
                           "bootstrap_confidence": 0.95, "all_tasks_prepared_before_scores": False,
                           "comparison": "Original checkpoint versus the same initial current workspace overlay in every task"},
              "leakage_checks": copy.deepcopy(suite["leakage_checks"]), "restoration": None,
              "warnings": ["Task labels do not identify independent abilities or establish a representative task sample.",
                           "Known text/token checks cover this invocation only; earlier observations outside it and model pretraining overlap remain unknown.",
                           "Reusing evaluated inputs to choose later edits can introduce adaptive selection bias; no reusable-holdout guarantee is implemented."]}
    if linked:
        result.update(sampling=copy.deepcopy(suite["sampling"]), sampling_sha256=suite["sampling_sha256"])
        result["protocol"].update(sampling_unit="linked_case", case_count=suite["counts"]["linked_cases"],
                                   answer_observations=suite["counts"]["selected_examples"], joint_case_resampling=True)
        result["warnings"].append("Linked cases are declared sampling units; distinct case IDs do not establish statistical independence or validate semantic relatedness.")
    state, active = None, None

    def notify(phase, task_id=None):
        result["phase"] = phase
        if progress is not None:
            progress({"phase": phase, "task_id": task_id,
                      "completed_tasks": sum(task["status"] == "completed" for task in result["tasks"]),
                      "total_tasks": len(result["tasks"])})

    try:
        runtime._cancel(check_cancel)
        state = _SuiteState(runtime)
        runtime._ensure_model(cancel_check=check_cancel)
        state.capture()
        result.update(revision=state.revision, initial_patch_sha256=_digest(state.patch),
                      initial_active_edit_count=len(state.patch["edits"]), base_fingerprint=state.patch["base"],
                      runtime=runtime.provenance())
        prepared, original_tokens, rendered_tokens, rendered_text = [], {}, {}, {}
        for task, record in zip(suite["tasks"], result["tasks"]):
            active = record
            runtime._cancel(check_cancel)
            state.check()
            notify("preflight", task["id"])
            state.check()
            effective, manifest = prepare_prompt_dataset(runtime, task["dataset"], task["prompt_format"],
                                                        check_cancel=check_cancel)
            record["prompt_manifest"] = manifest
            if len(task["dataset"]["examples"]) != len(effective["examples"]):
                raise ValueError("Prompt formatting changed the declared suite example count")
            for original, rendered in zip(task["dataset"]["examples"], effective["examples"]):
                label = f"{task['id']}/{original['id']}"
                if any(original[key] != rendered[key] for key in ("id", "target", "answers", "group", "split")):
                    raise ValueError("Prompt formatting changed a suite example identity, answer, group or split")
                raw_ids = tuple(runtime._encode(original["prompt"]) or [runtime._bos()])
                actual_ids = tuple(runtime._encode(rendered["prompt"]) or [runtime._bos()])
                key = normalized_text(rendered["prompt"])
                for seen, value, description in ((original_tokens, raw_ids, "original token"),
                                                  (rendered_tokens, actual_ids, "rendered token"),
                                                  (rendered_text, key, "rendered normalized text")):
                    if value in seen:
                        raise ValueError(f"Suite {description} prompt overlap: {seen[value]} and {label}")
                    seen[value] = label
                target_ids = runtime._encode(rendered["target"])
                if not target_ids or len(actual_ids) + len(target_ids) > runtime._context_limit():
                    raise ValueError(f"Declared suite example {label} exceeds the target token budget or has empty target encoding")
            examples, protocol, patch, comparison = _prepare(runtime, effective, task["split"],
                                                            task["max_new_tokens"], task["stop"], check_cancel)
            comparison["protocol"].update(bootstrap_samples=bootstrap_samples, bootstrap_seed=seed,
                                         bootstrap_confidence=0.95)
            record["comparison"] = comparison
            record["phase"] = "prepared"
            prepared.append((examples, protocol, patch, comparison))
        active = None
        state.check()
        result["protocol"]["all_tasks_prepared_before_scores"] = True
        result["leakage_checks"].update(token_check_requires_model=False, original_token_collisions=0,
                                         rendered_token_collisions=0, rendered_normalized_prompt_collisions=0,
                                         declared_prompt_count=len(rendered_tokens),
                                         prompt_fingerprint_scheme="sha256-canonical-json-integer-list-v1",
                                         original_prompt_token_sha256=[_digest(list(key)) for key in original_tokens],
                                         rendered_prompt_token_sha256=[_digest(list(key)) for key in rendered_tokens])
        if not _report_fits(result):
            raise ValueError("Prepared evaluation suite report exceeds the 8 MiB evidence budget before scoring")
        for record, (examples, protocol, patch, comparison) in zip(result["tasks"], prepared):
            active = record
            runtime._cancel(check_cancel)
            state.check()
            record.update(status="running", phase="baseline")
            notify("baseline", record["id"])
            state.check()
            with _checkpoint_baseline(runtime, patch):
                comparison["baseline"] = _run(runtime, examples, protocol, check_cancel, state.revision)
            state.check()
            runtime._cancel(check_cancel)
            record["phase"] = "current"
            notify("current", record["id"])
            state.check()
            comparison["current"] = _run(runtime, examples, protocol, check_cancel, state.revision)
            state.check()
            comparison["difference"] = _difference(comparison["baseline"], comparison["current"],
                                                    samples=bootstrap_samples, seed=seed)
            comparison["comparison"] = "Original checkpoint versus the fixed initial workspace overlay"
            record.update(status="completed", phase="completed")
            if not _report_fits(result):
                raise ValueError("Evaluation suite report exceeds the 8 MiB evidence budget")
        active = None
        # Every scientific outcome is complete. A late cancellation must not
        # erase observed evidence or invite an unnecessary holdout rerun.
        state.check()
        result["aggregate"] = summarize_suite(result["tasks"], bootstrap_samples=bootstrap_samples, seed=seed,
                                             sampling=suite.get("sampling"))
        result["generation_diagnostics"] = _suite_generation_diagnostics(result["tasks"], sampling=suite.get("sampling"))
        result["restoration"] = state.restore()
        if result["restoration"]["restored"] is not True:
            raise ValueError("Evaluation suite state restoration could not be verified")
        result.update(status="completed", phase="completed", elapsed_seconds=time.perf_counter() - started)
        if not _report_fits(result):
            raise ValueError("Evaluation suite report exceeds the 8 MiB evidence budget")
        notify("completed")
        state.check()
        return result
    except BaseException as exc:
        cancelled = isinstance(exc, (JobCancelled, KeyboardInterrupt, InterruptedError))
        status = "cancelled" if cancelled else "failed"
        if active is not None and active["status"] != "completed":
            active["status"] = status
            observed = getattr(exc, "partial_result", None)
            condition = active["phase"]
            if (condition in {"baseline", "current"} and isinstance(observed, dict)
                    and observed.get("schema") == "nwl-evaluation-pass-partial-v1"):
                active["comparison"][condition] = observed
        result["restoration"] = state.restore() if state is not None else {"initialized": False, "restored": True}
        result["elapsed_seconds"] = time.perf_counter() - started
        partial = _partial(result, status, result["phase"], exc)
        error = SuiteCancelled if cancelled else SuiteError
        raise error(f"Evaluation suite {status} during {result['phase']}: {str(exc)[:2048]}", partial) from exc


def compare_suite(runtime, suite: str | dict, *, bootstrap_samples=1000, seed=1729,
                  check_cancel=None, progress=None) -> dict:
    """Compare every frozen task, restoring initial edits and observed state.

    Callers must serialize runtime/workspace access. Ordinary runtime failures
    and cancellation carry partial_result; schema failures precede execution.
    """
    suite = parse_suite(suite)
    paired_bootstrap([0.0], samples=bootstrap_samples, seed=seed)
    if progress is not None and not callable(progress):
        raise ValueError("Suite progress must be callable")
    torch = _torch()
    python_before, numpy_before = random.getstate(), np.random.get_state()
    torch_before = torch.random.get_rng_state().clone()
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    result, captured_error = None, None
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            result = _compare_suite(runtime, suite, bootstrap_samples, seed, check_cancel, progress)
    except (SuiteError, SuiteCancelled) as exc:
        captured_error = exc
    finally:
        random.setstate(python_before)
        np.random.set_state(numpy_before)
    report = captured_error.partial_result if captured_error is not None else result
    if report is not None:
        report.setdefault("restoration", {})["rng"] = {
            "python": random.getstate() == python_before,
            "numpy": all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), numpy_before)),
            "torch_cpu": bool(torch.equal(torch.random.get_rng_state(), torch_before)),
            "initialized_cuda_devices": cuda_devices,
            "scope": "Python, NumPy, Torch CPU and already initialized CUDA RNG scopes; no new-device global-state claim.",
        }
    if captured_error is not None:
        raise captured_error
    if not _report_fits(result):
        error = ValueError("Evaluation suite report exceeds the 8 MiB evidence budget after RNG verification")
        raise SuiteError(str(error), _partial(result, "failed", "report", error)) from error
    return result
