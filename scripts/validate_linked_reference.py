#!/usr/bin/env python3
"""Freeze and measure two fixed instruction forms with linked-case uncertainty.

Reuse only the supplied completed recovery policy. There is no fitting or
candidate search. Raw benchmark inputs, completions and edits remain outside
the repository; summaries retain numerical evidence and exact source identities.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import sys
import time

import validate_generation_suite_reference as generation


ROOT = Path(__file__).resolve().parents[1]
arc, reference = generation.arc, generation.reference
PREDECLARATION = "docs/evidence/v0.7.0-scientific-predeclaration.json"
PREDECLARATION_SHA256 = "47679a129cd9c22edeb9bf52d76d1e309f89601d7f40f34795346147c12dc114"
ORIGINAL_RECOVERY_DECLARATION = "docs/evidence/v0.6.0-recovery-declaration.json"
ORIGINAL_RECOVERY_DECLARATION_SHA256 = "f9f5e26be643969d5c86a79173c0ea28b28ae0551896a10a68efabff61644a76"
RECOVERY_DECLARATION = "docs/evidence/v0.6.0-recovery-attempt03-declaration.json"
RECOVERY_DECLARATION_SHA256 = "c723f177a8984ad95fe129dffdb6e7551a6eb698a83fd3ac25f8f55c741078f9"
PRIOR_ATTEMPT_ID = "recovery-attempt03"
SOURCE_AMENDMENT = "docs/evidence/v0.7.0-source-recovery-amendment.json"
SOURCE_AMENDMENT_SHA256 = "95339f0a3c7c95c040db0b8227c2bb76e1916f86374e471ea6ba145dba53edac"
MODEL_KEYS = generation.MODEL_KEYS
FORMS = ("original", "alternative")
TASK_IDS = {form: form + "_instruction" for form in FORMS}
POLICY = "accepted_policy_or_baseline"
MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
CODE_FILES = tuple(sorted(set((*generation.CODE_FILES,
    "scripts/validate_linked_reference.py", PREDECLARATION, generation.PREDECLARATION,
    reference.PREDECLARATION, ORIGINAL_RECOVERY_DECLARATION, RECOVERY_DECLARATION, SOURCE_AMENDMENT))))


def _signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def read_bytes(path):
    path = Path(path)
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_ARTIFACT_BYTES:
        raise ValueError("Reference input must be a bounded regular file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if _signature(os.fstat(stream.fileno())) != _signature(info):
            raise ValueError("Reference input changed before reading")
        value = stream.read(MAX_ARTIFACT_BYTES + 1)
        after = os.fstat(stream.fileno())
    if (len(value) != info.st_size or len(value) > MAX_ARTIFACT_BYTES
            or _signature(after) != _signature(info)
            or _signature(path.stat(follow_symlinks=False)) != _signature(info)):
        raise ValueError("Reference input changed while reading")
    return value


def parse_json(content):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate reference JSON key")
            result[key] = value
        return result

    value = json.loads(content, object_pairs_hook=pairs)
    json.dumps(value, allow_nan=False)
    return value


def read_json(path):
    return parse_json(read_bytes(path))


def relative_file(root, name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("Unsafe archived source path")
    relative = PurePosixPath(name)
    if relative.is_absolute() or relative.as_posix() != name or any(part in {".", ".."} for part in relative.parts):
        raise ValueError("Unsafe archived source path")
    current = Path(root)
    if not stat.S_ISDIR(current.stat(follow_symlinks=False).st_mode):
        raise ValueError("Archived source root must be a regular directory")
    for part in relative.parts[:-1]:
        current /= part
        if not stat.S_ISDIR(current.stat(follow_symlinks=False).st_mode):
            raise ValueError("Archived source parents must be regular directories")
    return current / relative.name


def source_contract():
    """Honor the exact pre-scoring infrastructure amendment, not a caller choice."""
    pinned = {PREDECLARATION: PREDECLARATION_SHA256, SOURCE_AMENDMENT: SOURCE_AMENDMENT_SHA256,
              ORIGINAL_RECOVERY_DECLARATION: ORIGINAL_RECOVERY_DECLARATION_SHA256,
              RECOVERY_DECLARATION: RECOVERY_DECLARATION_SHA256}
    for name, expected in pinned.items():
        if hashlib.sha256(read_bytes(ROOT / name)).hexdigest() != expected:
            raise ValueError("An immutable linked source declaration or amendment changed")
    amendment, declaration = read_json(ROOT / SOURCE_AMENDMENT), read_json(ROOT / RECOVERY_DECLARATION)
    if (amendment.get("schema") != "nwl-linked-reference-source-recovery-amendment-v1"
            or amendment.get("original_predeclaration_sha256") != PREDECLARATION_SHA256
            or amendment.get("original_predeclaration_unchanged") is not True
            or amendment.get("declared_before_new_linked_reference_model_scoring") is not True
            or amendment.get("selected_prior_attempt_id") != PRIOR_ATTEMPT_ID
            or amendment.get("unchanged_scientific_choices") is not True
            or amendment.get("selected_prior_declaration") != {"path": RECOVERY_DECLARATION, "sha256": RECOVERY_DECLARATION_SHA256}
            or declaration.get("recovery_attempt_id") != PRIOR_ATTEMPT_ID):
        raise ValueError("The linked source amendment does not authorize this prior reference")
    retained = amendment["retained_prior_attempt"]
    manifest_path = relative_file(ROOT, retained["path"])
    if hashlib.sha256(read_bytes(manifest_path)).hexdigest() != retained["sha256"]:
        raise ValueError("Preserved incomplete attempt02 evidence changed")
    pinned[retained["path"]] = retained["sha256"]
    manifest = read_json(manifest_path)
    for entry in manifest["parts"]:
        part = relative_file(manifest_path.parent, entry["path"])
        content = read_bytes(part)
        if len(content) != entry["bytes"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError("Preserved incomplete attempt02 sidecar changed")
        pinned[part.relative_to(ROOT).as_posix()] = entry["sha256"]
    return {"amendment": amendment, "declaration": declaration, "declaration_sha256": RECOVERY_DECLARATION_SHA256,
            "record_files_sha256": pinned}


def code_identity():
    names = set(CODE_FILES) | set(source_contract()["record_files_sha256"])
    return {name: arc.digest(ROOT / name) for name in sorted(names)}


def archive_sources(output, identities):
    for name, expected in identities.items():
        content = read_bytes(ROOT / name)
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("Implementation changed before source archival")
        destination = output / "executed-source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(content)
    arc.write_json(output / "executed-source-manifest.json", identities)


def validate_policy(changes):
    if not isinstance(changes, list) or len(changes) > 128:
        raise ValueError("Imported policy must be a bounded sparse proposal")
    seen = set()
    for change in changes:
        if (not isinstance(change, dict) or change.get("tensor") != "model.norm.weight"
                or not isinstance(change.get("indices"), list) or len(change["indices"]) != 1
                or type(change["indices"][0]) is not int or change["indices"][0] < 0
                or any(type(change.get(key)) not in (int, float) or not math.isfinite(change[key])
                       for key in ("old_value", "new_value"))):
            raise ValueError("Imported policy differs from the declared final-norm sparse intervention")
        identity = change["tensor"], tuple(change["indices"])
        if identity in seen:
            raise ValueError("Imported policy contains duplicate coordinates")
        seen.add(identity)
    return copy.deepcopy(changes)


def _restored_prior(raw):
    restoration = raw.get("restoration") or {}
    if (restoration.get("all_loaded_weights_flags_gradients_hooks_restored") is not True
            or restoration.get("workspace_overlay_restored") is not True
            or raw.get("loaded_state_before_sha256") != raw.get("loaded_state_after_sha256")
            or not isinstance(raw.get("loaded_state_before_sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", raw["loaded_state_before_sha256"]) is None
            or raw.get("winner_selected") is not False or raw.get("final_edit_applied") is not False):
        raise ValueError("Prior reference did not verify complete state restoration")
    conditions = raw.get("conditions") or {}
    if set(conditions) != set(generation.CONDITIONS):
        raise ValueError("Every prior fixed comparison must have completed")
    baseline = None
    for report in conditions.values():
        state = report.get("restoration") or {}
        rng = state.get("rng") or {}
        if (report.get("status") != "completed" or not isinstance(report.get("aggregate"), dict)
                or report["aggregate"].get("status") != "complete"
                or state.get("restored") is not True
                or any(rng.get(name) is not True for name in ("python", "numpy", "torch_cpu"))):
            raise ValueError("Prior condition restoration or RNG checks did not pass")
        identity = arc.json_digest([task["comparison"]["baseline"]["examples"] for task in report["tasks"]])
        if baseline is not None and identity != baseline:
            raise ValueError("Prior repeated source outcomes differ")
        baseline = identity
    if baseline != raw.get("baseline_examples_sha256"):
        raise ValueError("Prior repeated-baseline identity differs from its recorded hash")


def _prior_provenance(attempt, plan_hash, source, freeze, record, files):
    """Bind the shared zero-forward freeze to both original hosted workers."""
    def observation(value, stdout_name):
        stdout = record(stdout_name)
        if (value.get("schema") != "nwl-recovery-freeze-observation-v1"
                or value.get("attempt") != PRIOR_ATTEMPT_ID
                or value.get("frozen_plan_sha256") != plan_hash
                or value.get("recovery_declaration_sha256") != files["recovery-declaration.json"]
                or type(value.get("public_model_forward_passes_in_recovery_before_freeze")) is not int
                or value["public_model_forward_passes_in_recovery_before_freeze"] != 0
                or value.get("original_full_manifest_available") is not False
                or value.get("fresh_independent_holdout") is not False
                or not isinstance(value.get("source_commit"), str)
                or re.fullmatch(r"[0-9a-f]{40}", value["source_commit"]) is None
                or value.get("ref") != "refs/heads/research/v06-recovery-attempt03"
                or value.get("run_attempt") != "1"
                or not isinstance(value.get("run_id"), str) or not value["run_id"].isdigit()
                or any(not isinstance(value.get(field), str) or not value[field]
                       for field in ("repository", "job", "recorded_at_utc"))
                or value.get("driver_freeze_stdout_sha256") != files[stdout_name]
                or value.get("driver_freeze_output") != stdout
                or stdout.get("status") != "frozen" or stdout.get("protocol_sha256") != plan_hash
                or type(stdout.get("public_model_forward_passes")) is not int
                or stdout["public_model_forward_passes"] != 0):
            raise ValueError("Prior hosted provenance does not bind the original zero-forward freeze")

    observation(freeze, "worker-provenance/shared-freeze.stdout.log")
    if freeze.get("shared_freeze") is not None:
        raise ValueError("Prior assembly must retain the original shared freeze observation")

    def job_observation(value, name, job):
        recorded = record(name)
        outcomes = recorded.get("step_outcomes")
        required = {"python", "dependencies", "scientific"} | ({"shared"} if job == "generation" else set())
        if (recorded.get("schema") != "nwl-hosted-job-observation-v1"
                or recorded.get("job_status") != "success" or value.get("job") != job
                or any(recorded.get(field) != value.get(field) for field in
                       ("attempt", "source_commit", "repository", "ref", "run_id", "run_attempt", "job"))
                or not isinstance(outcomes, dict) or not required.issubset(outcomes)
                or any(status != "success" for status in outcomes.values())):
            raise ValueError("Prior hosted job did not preserve successful preparation and scientific gates")
        return recorded

    shared_job = job_observation(freeze, "workflow-job-observation.json", "shared-freeze")
    workers, jobs = {}, {}
    for key in MODEL_KEYS:
        prefix = f"worker-provenance/{key}/"
        # Equal canonical plans alone cannot establish the original file identity.
        # Preserve and compare each worker's exact archived common bytes as well.
        for name in ("frozen-plan.json", "executed-source-manifest.json", "recovery-declaration.json"):
            record(prefix + name)
            if files[prefix + name] != files[name]:
                raise ValueError("Prior worker common files differ from the shared freeze bytes")
        for name, expected in source.items():
            archived = prefix + "executed-source/" + name
            content = read_bytes(relative_file(attempt, archived))
            files[archived] = hashlib.sha256(content).hexdigest()
            if files[archived] != expected:
                raise ValueError("Prior worker archived source differs from the shared source")
        worker = record(prefix + "recovery-freeze-observation.json")
        observation(worker, prefix + "freeze.stdout.log")
        if (worker.get("shared_freeze") != {"frozen_plan_sha256": plan_hash,
                "freeze_observation_sha256": files["recovery-freeze-observation.json"]}
                or any(worker.get(field) != freeze.get(field)
                       for field in ("source_commit", "run_id", "run_attempt", "ref", "repository"))):
            raise ValueError("Prior worker belongs to a different shared freeze or workflow run")
        workers[key] = worker
        jobs[key] = job_observation(worker, prefix + "workflow-job-observation.json", "generation")
    return {"shared_freeze_observation": freeze, "worker_freeze_observations": workers,
            "shared_job_observation": shared_job, "worker_job_observations": jobs}


def import_prior(attempt, assets):
    """Validate completed existing observations; never score or refit a policy."""
    attempt = Path(attempt)
    if not stat.S_ISDIR(attempt.stat(follow_symlinks=False).st_mode):
        raise ValueError("Prior attempt must be a regular directory")
    files = {}
    contract = source_contract()

    def record(name):
        path = relative_file(attempt, name)
        content = read_bytes(path)
        files[name] = hashlib.sha256(content).hexdigest()
        return parse_json(content)

    plan = record("frozen-plan.json")
    plan_hash = arc.json_digest(plan)
    source = plan["source_code_sha256"]
    if set(source) != set(generation.CODE_FILES) or record("executed-source-manifest.json") != source:
        raise ValueError("Prior frozen source manifest is incomplete or changed")
    for name, expected in source.items():
        if hashlib.sha256(read_bytes(relative_file(attempt / "executed-source", name))).hexdigest() != expected:
            raise ValueError("Prior archived source bytes changed")
        files["executed-source/" + name] = expected
    declaration = record("recovery-declaration.json")
    freeze = record("recovery-freeze-observation.json")
    if (files["recovery-declaration.json"] != contract["declaration_sha256"]
            or declaration != contract["declaration"]
            or declaration.get("recovery_attempt_id") != PRIOR_ATTEMPT_ID
            or freeze.get("attempt") != PRIOR_ATTEMPT_ID
            or freeze.get("recovery_declaration_sha256") != contract["declaration_sha256"]
            or freeze.get("frozen_plan_sha256") != plan_hash
            or declaration.get("expected_frozen_plan_sha256") != plan_hash
            or declaration.get("source_code_sha256") != source
            or type(freeze.get("public_model_forward_passes_in_recovery_before_freeze")) is not int
            or freeze["public_model_forward_passes_in_recovery_before_freeze"] != 0
            or plan.get("scientific_predeclaration_sha256") != generation.PREDECLARATION_SHA256
            or plan.get("assets") != assets):
        raise ValueError("Prior frozen plan, recovery declaration or pinned assets changed")
    provenance = _prior_provenance(attempt, plan_hash, source, freeze, record, files)
    models = {}
    for key in MODEL_KEYS:
        summary = record(f"{key}/summary.json")
        raw = record(f"{key}/raw-result.json")
        candidates = record(f"{key}/fixed-candidates.json")
        campaign = record(f"{key}/campaign-result.json")
        started = record(f"{key}/execution-started.json")
        expected_model = {field: reference.MODELS[key][field] for field in ("repository", "revision", "license")}
        if (summary.get("schema") != "nwl-generation-suite-reference-summary-v1"
                or summary.get("status") != "completed" or summary.get("error") is not None
                or summary.get("protocol_sha256") != plan_hash or started.get("protocol_sha256") != plan_hash
                or summary.get("source_code_sha256") != source
                or summary.get("scientific_predeclaration_sha256") != generation.PREDECLARATION_SHA256
                or summary.get("raw_result_sha256") != files[f"{key}/raw-result.json"]
                or summary.get("result") != generation.redact(raw)
                or summary.get("model") != expected_model or plan["protocol"]["models"][key]["model"] != expected_model
                or summary.get("selection") != plan["protocol"]["selection"]
                or any(summary.get(field) != plan[field] for field in ("assets", "packages", "python", "environment"))
                or summary.get("source_files_unchanged") is not True
                or summary.get("implementation_files_unchanged") is not True
                or campaign != raw.get("campaign_result")):
            raise ValueError("Prior model summary does not match its completed raw/frozen reference")
        _restored_prior(raw)
        if type(campaign.get("accepted")) is not bool or set(candidates.get("changes", {})) != set(generation.CONDITIONS):
            raise ValueError("Prior fixed policy declaration is incomplete")
        policy = campaign["changes"] if campaign["accepted"] else []
        if candidates["changes"][POLICY] != policy:
            raise ValueError("Fixed accepted policy differs from the original campaign")
        policy = validate_policy(policy)
        models[key] = {"changes": policy, "accepted": campaign["accepted"], "coordinates": len(policy),
            "candidate_sha256": arc.json_digest(policy),
            "candidate_hash_scheme": "sha256-canonical-json-v1",
            "effective_l2": math.sqrt(math.fsum((row["new_value"] - row["old_value"]) ** 2 for row in policy))}
    return {"identity": {"protocol_sha256": plan_hash, "artifact_files_sha256": files,
                         "source_code_sha256": source, "recovery_attempt": PRIOR_ATTEMPT_ID,
                         "selected_prior_declaration_sha256": contract["declaration_sha256"],
                         "source_recovery_amendment_sha256": SOURCE_AMENDMENT_SHA256,
                         "hosted_provenance": provenance},
            "plan": plan, "models": models}


def prior_passages(prior, rows_by_split):
    from neural_weight_lab.evaluation import normalized_text

    populations = prior["plan"]["protocol"]["selection"]["populations"]
    identifiers, passages = set(), set()
    for split, expected_count in (("train", 8), ("validation", 16)):
        selected = populations[f"boolq:{split}"]["selected_ids"]
        if len(selected) != expected_count or len(set(selected)) != expected_count:
            raise ValueError("Prior BoolQ role counts differ from the original declaration")
        for identifier in selected:
            match = re.fullmatch(r"boolq:(train|validation):([0-9]{5})", identifier)
            if match is None or match[1] != split or int(match[2]) >= len(rows_by_split[split]):
                raise ValueError("Prior BoolQ source identity cannot be resolved")
            row = rows_by_split[split][int(match[2])]
            expected = generation.convert_boolq(row, split, int(match[2]))
            for key in MODEL_KEYS:
                examples = prior["plan"]["protocol"]["models"][key]["all_inputs"]["examples"]
                matches = [item for item in examples if item["id"] == identifier]
                if len(matches) != 1 or any(matches[0][field] != expected[field] for field in ("prompt", "target", "answers")):
                    raise ValueError("Prior BoolQ inputs differ from their pinned source rows")
            identifiers.add(identifier)
            passages.add(normalized_text(row["passage"]))
    for key in MODEL_KEYS:
        declared_ids = {item["id"] for item in prior["plan"]["protocol"]["models"][key]["all_inputs"]["examples"]
                        if item["id"].startswith("boolq:")}
        if declared_ids != identifiers:
            raise ValueError("Prior declared BoolQ inputs are not fully covered by the exclusion record")
    return identifiers, passages


def make_rows(row, index, instructions):
    if type(row.get("answer")) is not bool or any(not isinstance(row.get(key), str) for key in ("passage", "question")):
        raise ValueError("Invalid pinned BoolQ row")
    source_id = f"boolq:validation:{index:05d}"
    case_id = f"boolq-validation-{index:05d}"
    target = "yes" if row["answer"] else "no"
    rows = {form: {"id": case_id + "-" + form,
                  "prompt": instructions[form].format(passage=row["passage"], question=row["question"]),
                  "target": target, "answers": [target, target + "."], "split": "holdout", "group": "BoolQ"}
            for form in FORMS}
    return source_id, case_id, rows


def select_cases(rows, tokenizers, excluded_ids, excluded_passages, instructions, count=20):
    from neural_weight_lab.evaluation import normalized_text

    eligible, skipped_ids, skipped_passages, skipped_length = [], 0, 0, 0
    failures = {key: {form: 0 for form in FORMS} for key in MODEL_KEYS}
    for index, row in enumerate(rows):
        source_id, case_id, examples = make_rows(row, index, instructions)
        passage = normalized_text(row["passage"])
        if source_id in excluded_ids:
            skipped_ids += 1
            continue
        if passage in excluded_passages:
            skipped_passages += 1
            continue
        native = {key: {form: generation.native_input(tokenizers[key], examples[form]["prompt"])
                        for form in FORMS} for key in MODEL_KEYS}
        too_long = False
        for key, forms in native.items():
            for form, value in forms.items():
                if len(value["rendered_prompt"]) > 8192 or len(value["input_ids"]) + 8 > 512:
                    failures[key][form] += 1
                    too_long = True
        if too_long:
            skipped_length += 1
            continue
        eligible.append({"source_id": source_id, "case_id": case_id, "examples": examples,
                         "normalized_passage": passage, "native_inputs": native})
    eligible.sort(key=lambda item: (hashlib.sha256(f"7029:boolq:validation:{item['source_id']}".encode()).hexdigest(),
                                    item["source_id"]))
    distinct, seen = [], set()
    for item in eligible:
        if item["normalized_passage"] not in seen:
            distinct.append(item)
            seen.add(item["normalized_passage"])
    if len(distinct) < count:
        raise ValueError("Too few distinct eligible passages for the frozen case count; no replacement allowed")
    selected = distinct[:count]
    return selected, {"source_rows": len(rows), "excluded_prior_ids": skipped_ids,
        "excluded_prior_passages_after_id_filter": skipped_passages, "excluded_context_length": skipped_length,
        "context_failures_by_model_and_form": failures, "eligible_rows": len(eligible),
        "eligible_distinct_passages": len(distinct), "eligible_duplicate_passages": len(eligible) - len(distinct),
        "selected_cases": len(selected), "selected_source_ids": [item["source_id"] for item in selected],
        "selected_case_ids_in_rank_order": [item["case_id"] for item in selected],
        "normalized_passage_sha256": {item["case_id"]: hashlib.sha256(item["normalized_passage"].encode()).hexdigest()
                                      for item in selected}}


def build_protocol(cache, prior, declaration):
    import pyarrow.parquet as parquet
    from transformers import AutoTokenizer
    from neural_weight_lab.evaluation import normalized_text, parse_dataset
    from neural_weight_lab.evaluation_suites import parse_suite

    rows = {split: parquet.read_table(cache / "boolq" / f"{split}-00000-of-00001.parquet").to_pylist()
            for split in generation.BOOLQ_FILES}
    identifiers, passages = prior_passages(prior, rows)
    tokenizers = {key: AutoTokenizer.from_pretrained(cache / reference.MODELS[key]["directory"],
                  local_files_only=True, trust_remote_code=False) for key in MODEL_KEYS}
    selected, population = select_cases(rows["validation"], tokenizers, identifiers, passages, declaration["instructions"])
    examples = [item["examples"][form] for item in selected for form in FORMS]
    if len({normalized_text(row["prompt"]) for row in examples}) != len(examples):
        raise ValueError("Selected instruction forms have duplicate normalized prompts")
    models = {}
    for key in MODEL_KEYS:
        native = {item["examples"][form]["id"]: item["native_inputs"][key][form] for item in selected for form in FORMS}
        contexts = [tuple(item["input_ids"]) for item in native.values()]
        old_contexts = {tuple(item["input_ids"]) for item in prior["plan"]["protocol"]["models"][key]["native_inputs"].values()}
        if len(set(contexts)) != len(contexts) or set(contexts).intersection(old_contexts):
            raise ValueError("Selected native token contexts repeat current or prior inputs; no replacement allowed")
        tasks = [{"id": TASK_IDS[form], "name": "BoolQ " + form + " instruction",
                  "dataset": {"name": "Fixed BoolQ instruction form", "examples": [item["examples"][form] for item in selected]},
                  "prompt_format": generation.PROMPT_FORMAT, "split": "holdout", "max_new_tokens": 8, "stop": []}
                 for form in FORMS]
        sampling = {"unit": "linked_case", "cases": [{"id": item["case_id"],
            "members": {TASK_IDS[form]: item["examples"][form]["id"] for form in FORMS}} for item in selected]}
        models[key] = {"model": {field: reference.MODELS[key][field] for field in ("repository", "revision", "license")},
                      "policy": prior["models"][key],
                      "suite": parse_suite({"schema": "nwl-evaluation-suite-v2", "name": "Two fixed BoolQ instruction forms",
                                            "tasks": tasks, "sampling": sampling}),
                      "all_inputs": parse_dataset({"name": "All fixed linked-reference inputs", "examples": examples}),
                      "native_inputs": native}
    return {"models": models, "selection": {"seed": 7029, "population": population,
            "excluded_prior_source_ids": sorted(identifiers), "excluded_normalized_passage_count": len(passages),
            "excluded_normalized_passage_sha256": sorted(hashlib.sha256(value.encode()).hexdigest() for value in passages),
            "source_id_overlap": 0, "normalized_passage_overlap": 0,
            "rendered_token_overlap": {key: 0 for key in MODEL_KEYS}},
            "case_definition": declaration["selection"]["case"], "instruction_forms": list(FORMS),
            "retuning_allowed": False, "winner_selection_allowed": False}


def archive_prior(output, prior_attempt, identity):
    for name, expected in identity["artifact_files_sha256"].items():
        content = read_bytes(relative_file(prior_attempt, name))
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("Prior artifact changed during pre-inference archival")
        destination = output / "imported-prior" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(content)


def verify_archives(output, plan):
    if read_json(output / "executed-source-manifest.json") != plan["source_code_sha256"]:
        raise ValueError("Archived linked source manifest changed")
    for name, expected in plan["source_code_sha256"].items():
        if hashlib.sha256(read_bytes(relative_file(output / "executed-source", name))).hexdigest() != expected:
            raise ValueError("Archived linked implementation changed")
    for name, expected in plan["prior_reference"]["artifact_files_sha256"].items():
        if hashlib.sha256(read_bytes(relative_file(output / "imported-prior", name))).hexdigest() != expected:
            raise ValueError("Archived imported prior evidence changed")


def retained_attempt(output):
    result = {"status": "failed", "aggregate": None, "comparison": None, "restoration": None,
              "artifact_errors": {}, "winner_selected": False, "final_edit_applied": None,
              "scope": "Incomplete linked-reference attempt; retained observations are not a successful study aggregate."}
    for key, name in (("comparison", "comparison.json"), ("comparison", "comparison-partial.json"),
                      ("restoration", "restoration.json")):
        path = output / name
        if not path.exists():
            continue
        try:
            value = read_json(path)
            if key == "comparison":
                value = copy.deepcopy(value)
                value["aggregate"] = None
            result[key] = value
        except (OSError, ValueError, RecursionError) as exc:
            result["artifact_errors"][name] = str(exc)[:1024]
    return result


def execute(runtime, protocol, output):
    from neural_weight_lab.evaluation_suites import compare_suite
    from neural_weight_lab.prompting import prepare_prompt_dataset

    runtime._ensure_model()
    initial, initial_workspace = reference.loaded_state(runtime), reference.workspace_state(runtime)
    if initial_workspace["patch"]["edits"] or initial_workspace["history"] or initial_workspace["revision"] != 0:
        raise ValueError("Linked reference requires a fresh source workspace")
    report, transaction, applied_workspace, captured = None, None, None, None
    restoration = {"all_loaded_weights_flags_gradients_hooks_restored": False, "workspace_overlay_restored": False,
                   "explicit_apply_undo_history_verified": False, "error": None}
    try:
        effective, manifest = prepare_prompt_dataset(runtime, protocol["all_inputs"], generation.PROMPT_FORMAT)
        if ({row["id"] for row in effective["examples"]} != set(protocol["native_inputs"])
                or len(effective["examples"]) != len(protocol["native_inputs"])
                or len(manifest["examples"]) != len(effective["examples"])):
            raise AssertionError("Product formatting changed the fixed input set")
        for row, actual in zip(effective["examples"], manifest["examples"]):
            frozen = protocol["native_inputs"][row["id"]]
            if (actual["id"] != row["id"] or row["prompt"] != frozen["rendered_prompt"]
                    or actual["input_ids"] != frozen["input_ids"]):
                raise AssertionError("Product formatting differs from pre-inference native strings/tokens")
        arc.write_json(output / "prompt-manifest.json", manifest)
        if reference.loaded_state(runtime) != initial or reference.workspace_state(runtime) != initial_workspace:
            raise AssertionError("Preparing linked inputs changed the source state")
        transaction = runtime.workspace.apply_changes(protocol["policy"]["changes"], runtime.revision,
                                                      "Apply frozen prior policy for linked reference")
        applied_workspace = reference.workspace_state(runtime)
        runtime._ensure_model()
        for change in protocol["policy"]["changes"]:
            if float(runtime._executable_parameter(change["tensor"])[tuple(change["indices"])].detach()) != change["new_value"]:
                raise AssertionError("Imported sparse edit did not reach the executable parameter")
        applied = reference.loaded_state(runtime)
        report = compare_suite(runtime, protocol["suite"], bootstrap_samples=1000, seed=1729)
        arc.write_json(output / "comparison.json", report)
        if reference.loaded_state(runtime) != applied or reference.workspace_state(runtime) != applied_workspace:
            raise AssertionError("Linked suite changed its initial edited state or history")
        rng = report["restoration"].get("rng", {})
        if any(rng.get(name) is not True for name in ("python", "numpy", "torch_cpu")):
            raise AssertionError("Linked suite RNG restoration failed")
    except BaseException as exc:
        captured = exc
        partial = getattr(exc, "partial_result", None)
        if partial is not None:
            arc.write_json(output / "comparison-partial.json", partial)
    finally:
        try:
            if transaction is not None and transaction["changes"]:
                runtime.workspace.undo()
            runtime._ensure_model()
            final, final_workspace = reference.loaded_state(runtime), reference.workspace_state(runtime)
            changed = transaction is not None and transaction["changes"] > 0
            expected_history = copy.deepcopy(applied_workspace["history"] if changed and applied_workspace else [])
            if changed and expected_history:
                expected_history[-1]["active"] = False
            restoration.update(all_loaded_weights_flags_gradients_hooks_restored=initial == final,
                workspace_overlay_restored=final_workspace["patch"]["edits"] == [],
                explicit_apply_undo_history_verified=final_workspace["history"] == expected_history
                    and final_workspace["revision"] == (2 if changed else 0),
                loaded_state_before_sha256=initial["weights_sha256"], loaded_state_after_sha256=final["weights_sha256"],
                final_workspace_revision=final_workspace["revision"],
                history_scope="One explicit policy application and undo may advance history; the suite separately preserves its initial edited overlay/history.")
        except BaseException as exc:
            restoration["error"] = {"type": type(exc).__name__, "message": str(exc)}
        arc.write_json(output / "restoration.json", restoration)
    if captured is not None:
        raise captured
    if restoration["error"] or not all(restoration[key] for key in (
            "all_loaded_weights_flags_gradients_hooks_restored", "workspace_overlay_restored", "explicit_apply_undo_history_verified")):
        raise AssertionError("Linked reference did not restore the original execution state")
    return {"comparison": report, "restoration": restoration,
            "imported_policy": {key: value for key, value in protocol["policy"].items() if key != "changes"},
            "winner_selected": False, "final_edit_applied": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prior-attempt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--execute-model", choices=MODEL_KEYS)
    args = parser.parse_args()
    cache, prior_attempt, output = args.cache.resolve(), args.prior_attempt.resolve(), args.output.resolve()
    paths = (cache, prior_attempt, output)
    if any(path.is_relative_to(ROOT) for path in paths) or any(
            left.is_relative_to(right) or right.is_relative_to(left) for index, left in enumerate(paths) for right in paths[index + 1:]):
        raise ValueError("Cache, prior attempt and new evidence must be separate directories outside the repository")
    if arc.digest(ROOT / PREDECLARATION) != PREDECLARATION_SHA256:
        raise ValueError("The linked scientific predeclaration changed")
    declaration = read_json(ROOT / PREDECLARATION)
    contract = source_contract()
    assets = generation.source_assets(cache, args.download)
    prior = import_prior(prior_attempt, assets)
    os.environ.update(NWL_DEVICE="cpu", NWL_MAX_RUNTIME_PARAMETERS="600000000", NWL_MEMORY_BUDGET_MB="4096",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    packages = {name: metadata.version(name) for name in ("torch", "transformers", "tokenizers", "safetensors", "numpy", "pyarrow")}
    if args.freeze_only:
        output.mkdir(parents=True, exist_ok=False)
        identities = code_identity()
        archive_sources(output, identities)
        archive_prior(output, prior_attempt, prior["identity"])
        plan = {"schema": "nwl-linked-reference-plan-v1", "scientific_predeclaration_sha256": PREDECLARATION_SHA256,
                "source_recovery_amendment_sha256": SOURCE_AMENDMENT_SHA256,
                "source_recovery_amendment": contract["amendment"],
                "source_code_sha256": identities, "prior_reference": prior["identity"], "assets": assets,
                "packages": packages, "python": platform.python_version(), "environment": reference.ENVIRONMENT,
                "protocol": build_protocol(cache, prior, declaration)}
        if code_identity() != identities or import_prior(prior_attempt, assets)["identity"] != prior["identity"]:
            raise ValueError("Source or imported policy changed during freezing; no inference allowed")
        arc.write_json(output / "frozen-plan.json", plan)
        observation = {"schema": "nwl-linked-reference-freeze-observation-v1", "protocol_sha256": arc.json_digest(plan),
                       "scientific_predeclaration_sha256": PREDECLARATION_SHA256, "public_linked_model_forward_passes": 0,
                       "source_recovery_amendment_sha256": SOURCE_AMENDMENT_SHA256,
                       "selection": plan["protocol"]["selection"]}
        arc.write_json(output / "freeze-observation.json", observation)
        print(json.dumps({"status": "frozen", **observation}), flush=True)
        return
    plan = read_json(output / "frozen-plan.json")
    plan_hash = arc.json_digest(plan)
    observation = read_json(output / "freeze-observation.json")
    if (plan.get("schema") != "nwl-linked-reference-plan-v1"
            or plan.get("source_code_sha256") != code_identity() or plan.get("assets") != assets
            or plan.get("prior_reference") != prior["identity"] or plan.get("packages") != packages
            or plan.get("python") != platform.python_version() or plan.get("environment") != reference.ENVIRONMENT
            or plan.get("scientific_predeclaration_sha256") != PREDECLARATION_SHA256
            or plan.get("source_recovery_amendment_sha256") != SOURCE_AMENDMENT_SHA256
            or plan.get("source_recovery_amendment") != contract["amendment"]
            or observation.get("schema") != "nwl-linked-reference-freeze-observation-v1"
            or observation.get("protocol_sha256") != plan_hash
            or observation.get("scientific_predeclaration_sha256") != PREDECLARATION_SHA256
            or observation.get("source_recovery_amendment_sha256") != SOURCE_AMENDMENT_SHA256
            or type(observation.get("public_linked_model_forward_passes")) is not int
            or observation["public_linked_model_forward_passes"] != 0
            or observation.get("selection") != plan["protocol"]["selection"]
            or any(plan["protocol"]["models"][key]["policy"] != prior["models"][key] for key in MODEL_KEYS)):
        raise ValueError("Frozen source, policy, inputs or environment changed; disclose a new attempt")
    verify_archives(output, plan)
    destination = output / args.execute_model
    destination.mkdir(exist_ok=False)
    arc.write_json(destination / "execution-started.json", {"protocol_sha256": plan_hash})
    import torch
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1729)
    raw, error, workspace = None, None, None
    started = time.perf_counter()
    try:
        workspace = TensorWorkspace(cache / reference.MODELS[args.execute_model]["directory"])
        raw = execute(ResearchRuntime(workspace), plan["protocol"]["models"][args.execute_model], destination)
        arc.write_json(destination / "raw-result.json", raw)
    except BaseException as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        arc.write_json(destination / "failure.json", error)
        raw = retained_attempt(destination)
        arc.write_json(destination / "partial-result.json", raw)
        raise
    finally:
        try:
            source_unchanged = generation.source_assets(cache) == assets
            code_unchanged = code_identity() == plan["source_code_sha256"]
            prior_unchanged = import_prior(prior_attempt, assets)["identity"] == plan["prior_reference"]
            verify_archives(output, plan)
            archive_unchanged = arc.json_digest(read_json(output / "frozen-plan.json")) == plan_hash
            archive_unchanged = archive_unchanged and read_json(output / "freeze-observation.json") == observation
        except BaseException as exc:
            source_unchanged = code_unchanged = prior_unchanged = archive_unchanged = False
            error = error or {"type": type(exc).__name__, "message": str(exc)}
        complete = error is None and source_unchanged and code_unchanged and prior_unchanged and archive_unchanged
        public_result = generation.redact(raw)
        if not complete and isinstance(public_result, dict):
            public_result.update(status="failed", aggregate=None)
            if isinstance(public_result.get("comparison"), dict):
                public_result["comparison"]["aggregate"] = None
        summary = {"schema": "nwl-linked-reference-summary-v1", "status": "completed" if complete else "failed",
            "model": plan["protocol"]["models"][args.execute_model]["model"], "protocol_sha256": plan_hash,
            "scientific_predeclaration_sha256": PREDECLARATION_SHA256, "source_code_sha256": plan["source_code_sha256"],
            "source_recovery_amendment_sha256": SOURCE_AMENDMENT_SHA256,
            "prior_reference": plan["prior_reference"], "assets": assets, "packages": packages,
            "python": platform.python_version(), "environment": reference.ENVIRONMENT,
            "selection": plan["protocol"]["selection"], "result": public_result, "error": error,
            "source_files_unchanged": source_unchanged, "implementation_files_unchanged": code_unchanged,
            "prior_artifacts_unchanged": prior_unchanged, "archived_sources_unchanged": archive_unchanged,
            "cost": {"elapsed_seconds": time.perf_counter() - started, "process_peak_rss_bytes": arc.peak_rss_bytes()},
            "raw_result_sha256": arc.digest(destination / "raw-result.json") if (destination / "raw-result.json").is_file() else None,
            "partial_result_sha256": arc.digest(destination / "partial-result.json") if (destination / "partial-result.json").is_file() else None,
            "scope": "20 source cases unused in the inspected prior recovery record and 40 selected answers per condition/model, under two fixed authored instruction forms. Linked-case uncertainty; no new fitting, winner, model pooling, semantic paraphrase validation or universal preservation claim.",
            "external_pretraining_overlap": None,
            "attribution": {"BoolQ": "Clark et al. (2019), CC-BY-SA-3.0", "raw_data_redistributed": False,
                            "public_evidence": "Source IDs, hashes, complete numerical task/case outcomes and frozen-policy provenance"}}
        arc.write_json(destination / "summary.json", summary)
        if workspace is not None:
            workspace.close()
    if summary["status"] != "completed":
        raise AssertionError("Linked reference did not complete with unchanged source and prior identities")
    print(json.dumps({"status": "completed", "model": args.execute_model, "cost": summary["cost"],
                      "accuracy": raw["comparison"]["aggregate"]}), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
