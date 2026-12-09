#!/usr/bin/env python3
"""Verify and publish lossless, bounded linked-reference evidence without inference.

Only completed observations can produce a completed bundle. Preserve failed or
partial attempts as their original raw workflow artifacts, with no fabricated
aggregate. Python 3.11+; the publication path uses standard-library operations.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
import tomllib
import unicodedata

import publish_reference_evidence as core
import validate_linked_reference as reference


ROOT = Path(__file__).resolve().parents[1]
ATTEMPT = "linked-reference-attempt01"
BRANCH = "refs/heads/research/v07-linked-reference-attempt01"
MANIFEST_SCHEMA = "nwl-linked-reference-evidence-bundle-v1"
PAYLOAD_SCHEMA = "nwl-linked-reference-evidence-v1"
MODEL_KEYS = reference.MODEL_KEYS
TASK_IDS = set(reference.TASK_IDS.values())
SCOPE = ("Two model-specific measurements of the same 20 BoolQ source cases under two fixed authored instruction forms, "
         "40 answers per model and condition. Policies are imported unchanged from completed recovery-attempt03. "
         "No model pooling, new fitting, winner selection, semantic paraphrase validation, universal preservation, "
         "or general capability claim. The prior recovery cohort is not fresh independent evidence.")


def _hash(value):
    return core.digest(core.canonical_bytes(value))


def _read(path, maximum=core.MAX_PAYLOAD_BYTES):
    return core._json(core.read_regular(path, maximum))


def _mean(values):
    return math.fsum(float(value) / len(values) for value in values)


def _normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _context(attempt, root):
    """Read a source-bound shared/worker freeze and its archived prior evidence."""
    attempt, root = Path(attempt), Path(root)
    if (not stat.S_ISDIR(attempt.stat(follow_symlinks=False).st_mode)
            or attempt.resolve().is_relative_to(root.resolve())):
        raise ValueError("Raw linked evidence must be a real directory outside the repository")
    identities = {}

    def record(name):
        content = core.read_regular(core.safe_child(attempt, name))
        identities[name] = core.digest(content)
        return core._json(content)

    plan = record("frozen-plan.json")
    freeze = record("freeze-observation.json")
    hosted = record("hosted-freeze-observation.json")
    plan_hash = _hash(plan)
    contract = reference.source_contract()
    sources = plan.get("source_code_sha256")
    if (plan.get("schema") != "nwl-linked-reference-plan-v1"
            or plan.get("scientific_predeclaration_sha256") != reference.PREDECLARATION_SHA256
            or plan.get("source_recovery_amendment_sha256") != reference.SOURCE_AMENDMENT_SHA256
            or plan.get("source_recovery_amendment") != contract["amendment"]
            or sources != reference.code_identity()
            or record("executed-source-manifest.json") != sources):
        raise ValueError("Linked frozen source, declarations or amendment changed")
    for name, expected in sources.items():
        content = core.read_regular(core.safe_child(attempt / "executed-source", name))
        if core.digest(content) != expected or core.digest(core.read_regular(core.safe_child(root, name))) != expected:
            raise ValueError("Current or archived linked source differs from the frozen plan")
        identities["executed-source/" + name] = expected
    prior = reference.import_prior(attempt / "imported-prior", plan["assets"])
    if (prior["identity"] != plan.get("prior_reference")
            or any(plan["protocol"]["models"][key]["policy"] != prior["models"][key] for key in MODEL_KEYS)):
        raise ValueError("Imported frozen policy or prior provenance changed")
    identities.update({"imported-prior/" + name: value for name, value in prior["identity"]["artifact_files_sha256"].items()})
    if (freeze.get("schema") != "nwl-linked-reference-freeze-observation-v1"
            or freeze.get("protocol_sha256") != plan_hash
            or freeze.get("scientific_predeclaration_sha256") != reference.PREDECLARATION_SHA256
            or freeze.get("source_recovery_amendment_sha256") != reference.SOURCE_AMENDMENT_SHA256
            or type(freeze.get("public_linked_model_forward_passes")) is not int
            or freeze["public_linked_model_forward_passes"] != 0
            or freeze.get("selection") != plan["protocol"]["selection"]):
        raise ValueError("Linked driver freeze did not preserve the declared zero-forward plan")
    stdout = core.read_regular(core.safe_child(attempt.parent, "operational/freeze.stdout.log"), core.MAX_PART_BYTES)
    if (hosted.get("schema") != "nwl-linked-hosted-freeze-observation-v1"
            or hosted.get("attempt") != ATTEMPT or hosted.get("ref") != BRANCH
            or hosted.get("run_attempt") != "1"
            or not isinstance(hosted.get("run_id"), str) or not hosted["run_id"].isdigit()
            or not isinstance(hosted.get("source_commit"), str)
            or re.fullmatch(r"[0-9a-f]{40}", hosted["source_commit"]) is None
            or any(not isinstance(hosted.get(field), str) or not hosted[field]
                   for field in ("repository", "job", "recorded_at_utc"))
            or hosted.get("protocol_sha256") != plan_hash
            or hosted.get("scientific_predeclaration_sha256") != reference.PREDECLARATION_SHA256
            or hosted.get("source_recovery_amendment_sha256") != reference.SOURCE_AMENDMENT_SHA256
            or hosted.get("driver_freeze_observation_sha256") != identities["freeze-observation.json"]
            or hosted.get("driver_freeze_stdout_sha256") != core.digest(stdout)
            or type(hosted.get("public_linked_model_forward_passes_before_freeze")) is not int
            or hosted["public_linked_model_forward_passes_before_freeze"] != 0
            or core._json(stdout) != {"status": "frozen", **freeze}):
        raise ValueError("Hosted linked provenance differs from the actual zero-forward freeze")
    return {"attempt": attempt, "plan": plan, "plan_hash": plan_hash, "freeze": freeze, "hosted": hosted,
            "files_sha256": identities, "driver_freeze_stdout_sha256": core.digest(stdout)}


def _manifest_inputs(manifest, expected):
    rows = manifest.get("examples") if isinstance(manifest, dict) else None
    if (not isinstance(rows, list) or len(rows) != len(expected)
            or {row.get("id") for row in rows} != set(expected)
            or any(row.get("input_ids") != expected[row["id"]]["input_ids"] for row in rows)):
        raise ValueError("Observed native token manifest differs from the frozen inputs")


def _case_totals(aggregate):
    """Verify public descriptive totals directly from every retained case row."""
    cases = aggregate["case_results"]
    for field in ("baseline", "current", "mean_delta"):
        if aggregate.get(field) != _mean([case[field] for case in cases]):
            raise ValueError("Linked primary estimate differs from its equally weighted cases")
    expected = {f"{condition}_all_correct_cases": sum(case[f"{condition}_all_correct"] for case in cases)
                for condition in ("baseline", "current")}
    expected.update({f"{condition}_any_incorrect_cases": len(cases) - expected[f"{condition}_all_correct_cases"]
                     for condition in ("baseline", "current")})
    expected.update({f"{condition}_correctness_consistent_cases": sum(case[f"{condition}_correctness_consistent"] for case in cases)
                     for condition in ("baseline", "current")})
    expected.update(cases_with_any_regression=sum(case["any_regression"] for case in cases),
                    cases_with_any_improvement=sum(case["any_improvement"] for case in cases),
                    cases_with_normalized_completion_changes=sum(case["normalized_completion_changes"] > 0 for case in cases),
                    normalized_completion_changes=sum(case["normalized_completion_changes"] for case in cases))
    if (aggregate.get("case_outcomes") != expected
            or aggregate.get("worst_case_delta") != min(case["mean_delta"] for case in cases)
            or aggregate.get("regressed_examples") != sum(case["regressed_examples"] for case in cases)
            or aggregate.get("improved_examples") != sum(case["improved_examples"] for case in cases)):
        raise ValueError("Linked descriptive totals contradict the retained case outcomes")


def _case_evidence(report, protocol):
    """Check the observed paired answers and complete case table without scoring."""
    suite, native = protocol["suite"], protocol["native_inputs"]
    sampling = suite["sampling"]
    cases = sampling["cases"]
    if (suite.get("schema") != "nwl-evaluation-suite-v2" or sampling.get("unit") != "linked_case"
            or len(cases) != 20 or len({case["id"] for case in cases}) != 20
            or len(native) != 40 or {task["id"] for task in suite["tasks"]} != TASK_IDS
            or report.get("schema") != "nwl-evaluation-suite-report-v2" or report.get("status") != "completed"
            or report.get("suite") != suite or report.get("suite_sha256") != suite["suite_sha256"]
            or report.get("sampling") != sampling or report.get("sampling_sha256") != _hash(sampling)
            or report.get("applied") is not False or report.get("winner_selected") is not False):
        raise ValueError("Completed linked report does not retain the fixed balanced case design")
    settings = report.get("protocol") or {}
    if any(settings.get(key) != value for key, value in {
            "bootstrap_samples": 1000, "bootstrap_seed": 1729, "bootstrap_confidence": 0.95,
            "sampling_unit": "linked_case", "case_count": 20, "answer_observations": 40,
            "joint_case_resampling": True, "all_tasks_prepared_before_scores": True}.items()):
        raise ValueError("Linked report used different statistical settings")
    task_records = report.get("tasks") or []
    if len(task_records) != 2 or {task.get("id") for task in task_records} != TASK_IDS:
        raise ValueError("Both fixed instruction tasks must have complete observations")
    measured = {}
    for task in task_records:
        declared = next(value for value in suite["tasks"] if value["id"] == task["id"])
        examples = {row["id"]: row for row in declared["dataset"]["examples"] if row["split"] == declared["split"]}
        if task.get("status") != "completed" or len(examples) != 20:
            raise ValueError("A partial task cannot become completed linked evidence")
        _manifest_inputs(task.get("prompt_manifest"), {name: native[name] for name in examples})
        pair = {}
        for condition in ("baseline", "current"):
            rows = task["comparison"][condition]["examples"]
            if len(rows) != 20 or {row["id"] for row in rows} != set(examples):
                raise ValueError("Observed answers differ from the frozen selected rows")
            for row in rows:
                original = examples[row["id"]]
                if (row.get("prompt") != native[row["id"]]["rendered_prompt"]
                        or any(row.get(key) != original[key] for key in ("target", "answers", "group", "split"))
                        or not isinstance(row.get("completion"), str)):
                    raise ValueError("Observed answer identity differs from its frozen native input")
                observed = row["metrics"]["normalized_exact_match"]
                expected = float(_normalized(row["completion"]) in {_normalized(value) for value in original["answers"]})
                if type(observed) not in (int, float) or observed != expected:
                    raise ValueError("Recorded full-answer exact-match score contradicts the observed answer")
            pair[condition] = {row["id"]: row for row in rows}
        measured[task["id"]] = pair
    aggregate = report.get("aggregate")
    if (not isinstance(aggregate, dict) or aggregate.get("status") != "complete"
            or aggregate.get("sampling_unit") != "linked_case" or aggregate.get("case_count") != 20
            or aggregate.get("answer_observations") != 40 or aggregate.get("examples") != 40
            or aggregate.get("tasks") != 2 or aggregate.get("sampling_sha256") != _hash(sampling)
            or aggregate.get("primary_metric") != "normalized_exact_match"
            or aggregate.get("applied") is not False or aggregate.get("winner_selected") is not False):
        raise ValueError("Incomplete or mismatched linked aggregate")
    recorded_cases = aggregate.get("case_results") or []
    if len(recorded_cases) != 20 or [case.get("id") for case in recorded_cases] != [case["id"] for case in cases]:
        raise ValueError("Linked case results are missing or reordered")
    coverage = {task: set() for task in TASK_IDS}
    for case, result in zip(cases, recorded_cases):
        if set(case["members"]) != TASK_IDS or result.get("members") != case["members"]:
            raise ValueError("Linked case members differ from the frozen mapping")
        members = []
        for task_id, example_id in sorted(case["members"].items()):
            if example_id in coverage[task_id] or example_id not in measured[task_id]["baseline"]:
                raise ValueError("Repeated or missing linked case member")
            coverage[task_id].add(example_id)
            before, after = (measured[task_id][condition][example_id] for condition in ("baseline", "current"))
            old, new = (row["metrics"]["normalized_exact_match"] for row in (before, after))
            members.append({"task_id": task_id, "example_id": example_id, "baseline": old, "current": new,
                            "delta": new - old,
                            "normalized_completion_changed": _normalized(before["completion"]) != _normalized(after["completion"])})
        old, new, delta = ([member[field] for member in members] for field in ("baseline", "current", "delta"))
        expected = {"baseline": _mean(old), "current": _mean(new), "mean_delta": _mean(delta),
            "baseline_all_correct": all(value == 1 for value in old), "current_all_correct": all(value == 1 for value in new),
            "baseline_correctness_consistent": len(set(old)) == 1, "current_correctness_consistent": len(set(new)) == 1,
            "any_regression": any(value < 0 for value in delta), "any_improvement": any(value > 0 for value in delta),
            "regressed_examples": sum(value < 0 for value in delta), "improved_examples": sum(value > 0 for value in delta),
            "normalized_completion_changes": sum(member["normalized_completion_changed"] for member in members),
            "task_results": members}
        if any(result.get(key) != value for key, value in expected.items()):
            raise ValueError("Linked case numerical outcomes contradict the paired observed answers")
    _case_totals(aggregate)
    interval = aggregate.get("primary_confidence_interval") or {}
    if any(interval.get(key) != value for key, value in {"samples": 1000, "seed": 1729, "confidence": 0.95,
            "sampling_unit": "linked_case", "case_count": 20, "task_count": 2, "example_count": 40,
            "mean_delta": aggregate["mean_delta"], "joint_case_resampling": True,
            "task_resampling": False, "status": "estimated"}.items()):
        raise ValueError("Linked interval metadata differs from the frozen case-resampling protocol")
    bounds = interval.get("interval")
    if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(value) not in (int, float)
            or not math.isfinite(value) for value in bounds) or not -1 <= bounds[0] <= bounds[1] <= 1):
        raise ValueError("Linked confidence interval is absent or invalid")


def _completed_model(context, key):
    attempt, plan, plan_hash = context["attempt"], context["plan"], context["plan_hash"]
    directory = core.safe_child(attempt, key)
    files = {}

    def record(name):
        content = core.read_regular(core.safe_child(directory, name))
        files[name] = core.digest(content)
        return core._json(content)

    summary = record("summary.json")
    raw = record("raw-result.json")
    started = record("execution-started.json")
    protocol = plan["protocol"]["models"][key]
    if (summary.get("schema") != "nwl-linked-reference-summary-v1" or summary.get("status") != "completed"
            or summary.get("error") is not None or summary.get("protocol_sha256") != plan_hash
            or started.get("protocol_sha256") != plan_hash or summary.get("model") != protocol["model"]
            or summary.get("scientific_predeclaration_sha256") != reference.PREDECLARATION_SHA256
            or summary.get("source_recovery_amendment_sha256") != reference.SOURCE_AMENDMENT_SHA256
            or any(summary.get(field) != plan[field] for field in
                   ("source_code_sha256", "prior_reference", "assets", "packages", "python", "environment"))
            or summary.get("selection") != plan["protocol"]["selection"]
            or any(summary.get(field) is not True for field in ("source_files_unchanged", "implementation_files_unchanged",
                                                              "prior_artifacts_unchanged", "archived_sources_unchanged"))
            or summary.get("raw_result_sha256") != files["raw-result.json"]
            or summary.get("partial_result_sha256") is not None
            or core._redacted_result(raw) != summary.get("result")):
        raise ValueError("Linked completed summary differs from its original raw/frozen evidence")
    if (raw.get("comparison") != record("comparison.json") or raw.get("restoration") != record("restoration.json")
            or raw.get("winner_selected") is not False or raw.get("final_edit_applied") is not False
            or raw.get("imported_policy") != {name: value for name, value in protocol["policy"].items() if name != "changes"}):
        raise ValueError("Linked raw comparison, restoration or imported policy identity changed")
    _manifest_inputs(record("prompt-manifest.json"), protocol["native_inputs"])
    restored = raw["restoration"]
    state = raw["comparison"].get("restoration") or {}
    if (any(restored.get(field) is not True for field in ("all_loaded_weights_flags_gradients_hooks_restored",
                "workspace_overlay_restored", "explicit_apply_undo_history_verified"))
            or restored.get("error") is not None
            or not isinstance(restored.get("loaded_state_before_sha256"), str)
            or core.SHA256.fullmatch(restored["loaded_state_before_sha256"]) is None
            or restored.get("loaded_state_after_sha256") != restored["loaded_state_before_sha256"]
            or restored.get("final_workspace_revision") != (2 if protocol["policy"]["changes"] else 0)
            or state.get("restored") is not True or state.get("workspace_unchanged") is not True
            or any(state.get("rng", {}).get(name) is not True for name in ("python", "numpy", "torch_cpu"))):
        raise ValueError("Linked complete state, overlay/history or RNG restoration was not verified")
    _case_evidence(raw["comparison"], protocol)
    core.assert_redacted(summary)
    return summary, files


def build_linked_payload(attempt, root=ROOT, *, model_attempts):
    """Assemble only the shared freeze and both completed independent workers."""
    if set(model_attempts) != set(MODEL_KEYS):
        raise ValueError("Both independent linked model workers are required")
    context = _context(attempt, root)
    shared, plan = context["hosted"], context["plan"]
    if shared.get("shared_freeze") is not None or shared.get("job") != "shared-freeze":
        raise ValueError("Linked publication requires the original shared pre-inference freeze")
    models, workers, files = {}, {}, {"shared": context["files_sha256"]}
    for key in MODEL_KEYS:
        worker = _context(model_attempts[key], root)
        host = worker["hosted"]
        if (worker["plan"] != plan or worker["plan_hash"] != context["plan_hash"]
                or worker["files_sha256"]["frozen-plan.json"] != context["files_sha256"]["frozen-plan.json"]
                or worker["files_sha256"]["freeze-observation.json"] != context["files_sha256"]["freeze-observation.json"]
                or host.get("job") != "generation"
                or any(host.get(field) != shared.get(field)
                       for field in ("source_commit", "run_id", "run_attempt", "ref", "repository"))
                or host.get("shared_freeze") != {"protocol_sha256": context["plan_hash"],
                    "hosted_observation_sha256": context["files_sha256"]["hosted-freeze-observation.json"],
                    "freeze_observation_sha256": context["files_sha256"]["freeze-observation.json"]}):
            raise ValueError("Linked workers do not bind the same shared plan and hosted run")
        models[key], model_files = _completed_model(worker, key)
        workers[key] = host
        files[key] = {**worker["files_sha256"], **{key + "/" + name: value for name, value in model_files.items()}}
    dependencies = {name.removeprefix("docs/evidence/"): value for name, value in plan["source_code_sha256"].items()
                    if name.startswith("docs/evidence/")}
    payload = {"schema": PAYLOAD_SCHEMA, "status": "completed", "attempt_id": ATTEMPT,
        "app_version": tomllib.loads(core.read_regular(Path(root) / "pyproject.toml").decode())["project"]["version"],
        "protocol_sha256": context["plan_hash"], "scientific_predeclaration_sha256": reference.PREDECLARATION_SHA256,
        "source_recovery_amendment_sha256": reference.SOURCE_AMENDMENT_SHA256,
        "source_code_sha256": plan["source_code_sha256"], "prior_reference": plan["prior_reference"],
        "freeze_observation": context["freeze"], "hosted_freeze_observation": shared,
        "worker_freeze_observations": workers, "raw_artifacts_sha256": files,
        "required_evidence_files_sha256": dependencies, "models": models, "scope": SCOPE}
    overview(payload)
    core.assert_redacted(payload)
    return payload


def overview(payload):
    if (payload.get("schema") != PAYLOAD_SCHEMA or payload.get("status") != "completed"
            or payload.get("attempt_id") != ATTEMPT or set(payload.get("models", {})) != set(MODEL_KEYS)):
        raise ValueError("Only a completed two-model linked reference can be published")
    result = {"attempt_id": ATTEMPT, "protocol_sha256": payload["protocol_sha256"], "sampling_unit": "linked_case",
              "case_count_per_model": 20, "answers_per_condition_per_model": 40,
              "instruction_forms": list(reference.FORMS), "models_pooled": False, "scope": payload["scope"], "models": {}}
    fields = ("primary_metric", "baseline", "current", "mean_delta", "primary_confidence_interval", "case_outcomes",
              "worst_case_delta", "worst_task_delta", "worst_example_delta", "regressed_examples", "improved_examples")
    for key, summary in payload["models"].items():
        report = summary["result"]["comparison"]
        aggregate = report.get("aggregate")
        if (summary.get("status") != "completed" or report.get("status") != "completed"
                or not isinstance(aggregate, dict) or aggregate.get("status") != "complete"
                or aggregate.get("sampling_unit") != "linked_case" or aggregate.get("case_count") != 20
                or aggregate.get("answer_observations") != 40 or len(aggregate.get("case_results", [])) != 20):
            raise ValueError("Incomplete linked observations cannot become a completed overview")
        result_record = summary["result"]
        restored, state = result_record.get("restoration") or {}, report.get("restoration") or {}
        policy = result_record.get("imported_policy") or {}
        if (summary.get("error") is not None or summary.get("protocol_sha256") != payload["protocol_sha256"]
                or summary.get("scientific_predeclaration_sha256") != reference.PREDECLARATION_SHA256
                or summary.get("source_recovery_amendment_sha256") != reference.SOURCE_AMENDMENT_SHA256
                or summary.get("source_code_sha256") != payload["source_code_sha256"]
                or summary.get("prior_reference") != payload["prior_reference"]
                or any(summary.get(field) is not True for field in ("source_files_unchanged", "implementation_files_unchanged",
                                                                  "prior_artifacts_unchanged", "archived_sources_unchanged"))
                or result_record.get("winner_selected") is not False or result_record.get("final_edit_applied") is not False
                or any(restored.get(field) is not True for field in ("all_loaded_weights_flags_gradients_hooks_restored",
                        "workspace_overlay_restored", "explicit_apply_undo_history_verified"))
                or restored.get("error") is not None
                or not isinstance(restored.get("loaded_state_before_sha256"), str)
                or core.SHA256.fullmatch(restored["loaded_state_before_sha256"]) is None
                or restored.get("loaded_state_after_sha256") != restored["loaded_state_before_sha256"]
                or type(policy.get("coordinates")) is not int or not 0 <= policy["coordinates"] <= 128
                or type(policy.get("accepted")) is not bool
                or (policy["accepted"] is False and policy["coordinates"] != 0)
                or restored.get("final_workspace_revision") != (2 if policy["coordinates"] else 0)
                or state.get("restored") is not True or state.get("workspace_unchanged") is not True
                or any(state.get("rng", {}).get(name) is not True for name in ("python", "numpy", "torch_cpu"))):
            raise ValueError("Published linked provenance, policy or state restoration is inconsistent")
        _case_totals(aggregate)
        result["models"][key] = {"model": summary["model"], "cost": summary["cost"],
            "imported_policy": summary["result"]["imported_policy"], "primary": {field: aggregate[field] for field in fields}}
    return result


def _dependencies(base, payload):
    declared = payload.get("required_evidence_files_sha256")
    expected = {name.removeprefix("docs/evidence/"): value for name, value in payload["source_code_sha256"].items()
                if name.startswith("docs/evidence/")}
    if not isinstance(declared, dict) or declared != expected:
        raise ValueError("Linked evidence dependencies differ from their frozen source identities")
    pins = {reference.PREDECLARATION: reference.PREDECLARATION_SHA256,
            reference.SOURCE_AMENDMENT: reference.SOURCE_AMENDMENT_SHA256,
            reference.ORIGINAL_RECOVERY_DECLARATION: reference.ORIGINAL_RECOVERY_DECLARATION_SHA256,
            reference.RECOVERY_DECLARATION: reference.RECOVERY_DECLARATION_SHA256}
    if any(declared.get(Path(name).name) != value for name, value in pins.items()):
        raise ValueError("Linked publication omits an immutable scientific or source recovery declaration")
    entries = []
    for name, expected_hash in sorted(declared.items()):
        content = core.read_regular(core.safe_child(base, name), core.MAX_PART_BYTES)
        if core.digest(content) != expected_hash:
            raise ValueError("Required linked evidence declaration or retained sidecar changed")
        entries.append({"path": name, "bytes": len(content), "sha256": expected_hash})
    amendment = _read(core.safe_child(base, Path(reference.SOURCE_AMENDMENT).name))
    retained_name = Path(amendment["retained_prior_attempt"]["path"]).name
    if declared.get(retained_name) != amendment["retained_prior_attempt"]["sha256"]:
        raise ValueError("The incomplete prior recovery record is missing from linked publication")
    _, retained_files = core.verify_bundle(core.safe_child(base, retained_name))
    if not set(retained_files).issubset(declared):
        raise ValueError("Linked publication must retain every incomplete recovery sidecar")
    return entries


def write_bundle(payload, destination):
    destination = Path(destination)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.json", destination.name):
        raise ValueError("Linked manifest must have a simple JSON filename")
    if not stat.S_ISDIR(destination.parent.stat(follow_symlinks=False).st_mode):
        raise ValueError("Linked evidence destination must be a real directory")
    summary, dependencies = overview(payload), _dependencies(destination.parent, payload)
    content, parts = core.split_payload(payload)
    directory = destination.parent / (destination.stem + ".parts")
    if destination.exists() or destination.is_symlink() or directory.exists() or directory.is_symlink():
        raise FileExistsError("Existing linked evidence is immutable; disclose a new attempt/output")
    entries = [{"path": f"{directory.name}/part-{index:04d}.json", "bytes": len(part), "sha256": core.digest(part),
                "records": len(core._json(part)["records"])} for index, part in enumerate(parts, 1)]
    manifest = {"schema": MANIFEST_SCHEMA, "status": "completed", "part_size_limit": core.MAX_PART_BYTES,
        "payload": {"schema": PAYLOAD_SCHEMA, "canonical_json_bytes": len(content), "canonical_json_sha256": core.digest(content)},
        "overview": summary, "required_evidence_files": dependencies, "parts": entries,
        "encoding": "UTF-8 finite JSON; ordered JSON-path records reconstruct every redacted numerical and provenance value."}
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2).encode() + b"\n"
    if len(manifest_bytes) > core.MAX_PART_BYTES:
        raise ValueError("Linked manifest exceeds the bounded publication budget")
    directory.mkdir()
    for entry, part in zip(entries, parts):
        with (destination.parent / entry["path"]).open("xb") as stream:
            stream.write(part)
    with tempfile.TemporaryDirectory(prefix="nwl-linked-evidence-", dir=destination.parent) as temporary:
        ready = Path(temporary) / "manifest.json"
        ready.write_bytes(manifest_bytes)
        os.link(ready, destination)
    verify_bundle(destination)
    return manifest


def verify_bundle(path):
    """Return the exact reconstructed payload and all mandatory release paths."""
    path = Path(path)
    manifest = _read(path, core.MAX_PART_BYTES)
    if (manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("status") != "completed"
            or manifest.get("part_size_limit") != core.MAX_PART_BYTES
            or not isinstance(manifest.get("parts"), list) or not 1 <= len(manifest["parts"]) <= core.MAX_PARTS):
        raise ValueError("Invalid linked evidence manifest")
    parts, names = [], []
    for index, entry in enumerate(manifest["parts"], 1):
        name = f"{path.stem}.parts/part-{index:04d}.json"
        if (not isinstance(entry, dict) or set(entry) != {"path", "bytes", "sha256", "records"}
                or entry.get("path") != name or type(entry.get("bytes")) is not int
                or not 1 <= entry["bytes"] <= core.MAX_PART_BYTES
                or type(entry.get("records")) is not int or not 1 <= entry["records"] <= core.MAX_RECORDS):
            raise ValueError("Unsafe or unordered linked evidence part")
        content = core.read_regular(core.safe_child(path.parent, name), core.MAX_PART_BYTES)
        if len(content) != entry["bytes"] or core.digest(content) != entry["sha256"]:
            raise ValueError("Linked evidence part size or hash mismatch")
        part = core._json(content)
        if len(part.get("records", [])) != entry["records"]:
            raise ValueError("Linked evidence part record count mismatch")
        parts.append(part)
        names.append(name)
    directory = path.parent / (path.stem + ".parts")
    if {item.name for item in directory.iterdir()} != {PurePosixPath(name).name for name in names}:
        raise ValueError("Unexpected linked evidence sidecar")
    payload = core.reconstruct(parts)
    content = core.canonical_bytes(payload)
    if len(content) > core.MAX_PAYLOAD_BYTES or manifest.get("payload") != {
            "schema": PAYLOAD_SCHEMA, "canonical_json_bytes": len(content), "canonical_json_sha256": core.digest(content)}:
        raise ValueError("Reconstructed linked evidence identity mismatch")
    dependencies = _dependencies(path.parent, payload)
    if manifest.get("required_evidence_files") != dependencies or manifest.get("overview") != overview(payload):
        raise ValueError("Linked evidence overview or dependencies differ from the complete record")
    return payload, list(dict.fromkeys([path.name, *names, *(entry["path"] for entry in dependencies)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    publish = modes.add_parser("publish")
    publish.add_argument("--attempt", type=Path, required=True)
    publish.add_argument("--model-attempt", action="append", required=True, metavar="MODEL=PATH")
    publish.add_argument("--output", type=Path, required=True)
    for name in ("verify", "reconstruct"):
        mode = modes.add_parser(name)
        mode.add_argument("manifest", type=Path)
        if name == "reconstruct":
            mode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "publish":
        models = {}
        for value in args.model_attempt:
            key, separator, path = value.partition("=")
            if not separator or key not in MODEL_KEYS or key in models or not path:
                raise ValueError("Model attempts must name each fixed model exactly once")
            models[key] = Path(path)
        payload = build_linked_payload(args.attempt, model_attempts=models)
        manifest = write_bundle(payload, args.output)
        print(json.dumps({"status": "published", "manifest": str(args.output), "parts": len(manifest["parts"]),
                          "payload": manifest["payload"]}))
    else:
        payload, files = verify_bundle(args.manifest)
        if args.command == "reconstruct":
            with args.output.open("xb") as stream:
                stream.write(core.canonical_bytes(payload) + b"\n")
        print(json.dumps({"status": "verified", "required_files": files, "canonical_payload_sha256": _hash(payload)}))


if __name__ == "__main__":
    main()
