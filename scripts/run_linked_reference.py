#!/usr/bin/env python3
"""Run the declared hosted linked reference and retain operational evidence.

The scientific driver is unchanged. A shared zero-forward freeze precedes both
workers; every worker repeats that freeze and requires identical plan bytes
before its one model execution. All inputs and artifacts stay outside Git.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import publish_linked_evidence as publication
import publish_reference_evidence as evidence
from run_reference_recovery import NOTICE as RECOVERY_NOTICE, host_observation, write_new


ROOT = Path(__file__).resolve().parents[1]
ATTEMPT = "linked-reference-attempt01"
BRANCH = "refs/heads/research/v07-linked-reference-attempt01"
PRIOR_RUN_ID = "48209898104"
PRIOR_SOURCE_COMMIT = "901d7f7fbca4fcd449569fba24307d5eac7af77a"
PYTHON_VERSION = "3.12.16"
PACKAGES = {"torch": "2.15.0+cpu", "transformers": "4.57.6", "tokenizers": "0.22.2",
            "numpy": "2.5.5", "safetensors": "0.8.0", "pyarrow": "26.0.1"}
OPERATIONAL_FILES = ("scripts/run_linked_reference.py", "scripts/run_reference_recovery.py",
                     "scripts/assemble_linked_prior.py", "scripts/publish_linked_evidence.py",
                     "scripts/publish_reference_evidence.py", ".github/workflows/linked-reference.yml")
NOTICE = RECOVERY_NOTICE.partition("\nThe original attempt01 detailed record")[0] + """
## Linked-reference attempt01 scope

This artifact belongs to the v0.7 linked-reference-attempt01. It contains the
linked study and archived prior recovery-attempt03 evidence. The ARC license
above applies to archived prior material; the new linked cases use BoolQ.
Twenty selected BoolQ source cases are unused in the inspected prior source-ID
and normalized-passage records. Each is evaluated under two fixed authored
instruction forms. External pretraining overlap and dependence beyond these
explicit checks remain unknown. No new fitting or outcome-based policy choice
is performed, and models and recovery attempts are not pooled as independent
observations. Generated results are measurements, not guarantees of semantic
invariance or preservation of every capability.

The original v0.6 attempt01 detailed record remains unavailable, and local
recovery-attempt02 remains incomplete. Their disclosures and the exact selected
attempt03 policy provenance are preserved. None of those earlier attempts is
replaced or relabeled by this linked study. The source benchmark text remains
unchanged; the two added instruction forms are disclosed in the frozen source.
"""


def identity():
    return {"attempt": ATTEMPT, "source_commit": os.environ.get("GITHUB_SHA"),
            "repository": os.environ.get("GITHUB_REPOSITORY"), "ref": os.environ.get("GITHUB_REF"),
            "run_id": os.environ.get("GITHUB_RUN_ID"), "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
            "job": os.environ.get("GITHUB_JOB"), "recorded_at_utc": datetime.now(timezone.utc).isoformat()}


def validate_host(command):
    value = identity()
    expected_job = "shared-freeze" if command == "freeze" else "generation"
    if (value["ref"] != BRANCH or value["run_attempt"] != "1" or value["job"] != expected_job
            or not isinstance(value["source_commit"], str)
            or re.fullmatch(r"[0-9a-f]{40}", value["source_commit"]) is None
            or not isinstance(value["run_id"], str) or not value["run_id"].isdigit()
            or not isinstance(value["repository"], str) or not value["repository"]):
        raise ValueError("Only the declared branch, initial workflow attempt and expected job may execute")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if head != value["source_commit"]:
        raise ValueError("Checkout does not match the exact triggering source commit")


def validate_locations(cache, prior, output, shared=None):
    paths = [Path(value).resolve() for value in (cache, prior, output)]
    if shared is not None:
        paths.append(Path(shared).resolve())
    if any(path.is_relative_to(ROOT) for path in paths) or any(
            left.is_relative_to(right) or right.is_relative_to(left)
            for index, left in enumerate(paths) for right in paths[index + 1:]):
        raise ValueError("Cache, prior, shared freeze and worker output must be distinct outside-checkout directories")
    # The output's parent is the public upload root, so caches and the live
    # prior input must not become accidental siblings inside that upload.
    if any(path.is_relative_to(paths[2].parent) for path in (paths[0], paths[1])):
        raise ValueError("Cache and prior input must remain outside the artifact upload root")
    return paths


def run_process(command, directory, label):
    directory.mkdir(parents=True, exist_ok=True)
    observation = {"schema": "nwl-linked-hosted-process-observation-v1", **identity(),
                   "host": host_observation(), "label": label, "command": command,
                   "confirmed_termination_cause": None}
    started = time.monotonic()
    stdout, stderr = directory / (label + ".stdout.log"), directory / (label + ".stderr.log")
    error = None
    try:
        with stdout.open("xb") as out, stderr.open("xb") as err:
            completed = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, check=False)
        code = completed.returncode
    except OSError as exc:
        code, error = None, {"type": type(exc).__name__, "message": str(exc)[:2000]}
    observation.update({"subprocess_returncode": code, "launch_error": error,
                        "elapsed_seconds": time.monotonic() - started,
                        "status": "completed" if code == 0 else "failed",
                        "logs": {path.name: {"bytes": path.stat().st_size,
                                             "sha256": evidence.digest(evidence.read_regular(path))}
                                 for path in (stdout, stderr) if path.exists()}})
    write_new(directory / (label + ".process-observation.json"), observation)
    if code != 0:
        raise RuntimeError(f"Linked subprocess {label} failed; return code {code}; see retained process observation")
    return stdout


def _frozen_identity(output, stdout):
    plan_content = evidence.read_regular(output / "frozen-plan.json")
    freeze_content = evidence.read_regular(output / "freeze-observation.json")
    stdout_content = evidence.read_regular(stdout, evidence.MAX_PART_BYTES)
    plan, freeze, reported = (evidence._json(content) for content in (plan_content, freeze_content, stdout_content))
    fingerprint = evidence.digest(evidence.canonical_bytes(plan))
    reference = publication.reference
    prior_host = plan.get("prior_reference", {}).get("hosted_provenance", {}).get("shared_freeze_observation", {})
    if (plan.get("schema") != "nwl-linked-reference-plan-v1"
            or plan.get("scientific_predeclaration_sha256") != reference.PREDECLARATION_SHA256
            or plan.get("source_recovery_amendment_sha256") != reference.SOURCE_AMENDMENT_SHA256
            or plan.get("packages") != PACKAGES or plan.get("python") != PYTHON_VERSION
            or prior_host.get("run_id") != PRIOR_RUN_ID or prior_host.get("source_commit") != PRIOR_SOURCE_COMMIT
            or prior_host.get("repository") != os.environ.get("GITHUB_REPOSITORY")
            or freeze.get("schema") != "nwl-linked-reference-freeze-observation-v1"
            or freeze.get("protocol_sha256") != fingerprint
            or freeze.get("scientific_predeclaration_sha256") != reference.PREDECLARATION_SHA256
            or freeze.get("source_recovery_amendment_sha256") != reference.SOURCE_AMENDMENT_SHA256
            or type(freeze.get("public_linked_model_forward_passes")) is not int
            or freeze["public_linked_model_forward_passes"] != 0
            or freeze.get("selection") != plan["protocol"]["selection"]
            or evidence.canonical_bytes(reported) != evidence.canonical_bytes({"status": "frozen", **freeze})):
        raise ValueError("Linked freeze differs from the fixed prior run, environment or actual zero-forward stdout")
    return {"plan": plan, "plan_bytes": plan_content, "freeze_bytes": freeze_content,
            "protocol_sha256": fingerprint, "driver_freeze_observation_sha256": evidence.digest(freeze_content),
            "driver_freeze_stdout_sha256": evidence.digest(stdout_content)}


def _shared_binding(shared_context):
    return {"protocol_sha256": shared_context["plan_hash"],
            "hosted_observation_sha256": shared_context["files_sha256"]["hosted-freeze-observation.json"],
            "freeze_observation_sha256": shared_context["files_sha256"]["freeze-observation.json"]}


def _same_hosted_run(shared):
    current = identity()
    if (shared.get("attempt") != ATTEMPT or shared.get("job") != "shared-freeze"
            or shared.get("shared_freeze") is not None
            or any(shared.get(field) != current[field]
                   for field in ("source_commit", "run_id", "run_attempt", "ref", "repository"))):
        raise ValueError("Shared linked freeze belongs to a different source, workflow run or job")


def freeze(cache, prior, output, shared=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError("An existing linked attempt cannot be overwritten or retried")
    command = [sys.executable, "-u", "scripts/validate_linked_reference.py", "--cache", str(cache),
               "--prior-attempt", str(prior), "--output", str(output), "--download", "--freeze-only"]
    stdout = run_process(command, output.parent / "operational", "freeze")
    frozen = _frozen_identity(output, stdout)
    binding = None
    if shared is not None:
        shared_context = publication._context(shared, ROOT)
        _same_hosted_run(shared_context["hosted"])
        if (frozen["plan_bytes"] != evidence.read_regular(shared / "frozen-plan.json")
                or frozen["freeze_bytes"] != evidence.read_regular(shared / "freeze-observation.json")):
            raise ValueError("Worker plan or driver freeze bytes differ from the original shared freeze")
        binding = _shared_binding(shared_context)
    observation = {"schema": "nwl-linked-hosted-freeze-observation-v1", **identity(),
                   "protocol_sha256": frozen["protocol_sha256"],
                   "scientific_predeclaration_sha256": publication.reference.PREDECLARATION_SHA256,
                   "source_recovery_amendment_sha256": publication.reference.SOURCE_AMENDMENT_SHA256,
                   "driver_freeze_observation_sha256": frozen["driver_freeze_observation_sha256"],
                   "driver_freeze_stdout_sha256": frozen["driver_freeze_stdout_sha256"],
                   "public_linked_model_forward_passes_before_freeze": 0, "shared_freeze": binding}
    write_new(output / "hosted-freeze-observation.json", observation)
    publication._context(output, ROOT)


def execute(cache, prior, output, model, shared):
    if shared is None or model not in publication.MODEL_KEYS:
        raise ValueError("Linked scoring requires a declared model and the original shared freeze")
    worker, original = publication._context(output, ROOT), publication._context(shared, ROOT)
    _same_hosted_run(original["hosted"])
    if (worker["hosted"].get("shared_freeze") != _shared_binding(original)
            or worker["hosted"].get("job") != "generation"
            or any(worker["hosted"].get(field) != original["hosted"].get(field)
                   for field in ("source_commit", "run_id", "run_attempt", "ref", "repository"))
            or evidence.read_regular(output / "frozen-plan.json") != evidence.read_regular(shared / "frozen-plan.json")
            or evidence.read_regular(output / "freeze-observation.json") != evidence.read_regular(shared / "freeze-observation.json")):
        raise ValueError("Worker does not bind the exact shared plan, freeze bytes and hosted run")
    if (output / model).exists() or (output / model).is_symlink():
        raise FileExistsError("An existing linked model execution cannot be overwritten or retried")
    command = [sys.executable, "-u", "scripts/validate_linked_reference.py", "--cache", str(cache),
               "--prior-attempt", str(prior), "--output", str(output), "--execute-model", model]
    run_process(command, output.parent / "operational", model)
    final_context = publication._context(output, ROOT)
    if final_context["files_sha256"] != worker["files_sha256"] or final_context["hosted"] != worker["hosted"]:
        raise ValueError("Frozen linked inputs or hosted observations changed during model execution")
    publication._completed_model(final_context, model)


def retain_notice(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "NOTICE.md").open("x", encoding="utf-8") as stream:
        stream.write(NOTICE)
    archive = output / "operational-source"
    archive.mkdir()
    identities = {}
    for name in OPERATIONAL_FILES:
        content = evidence.read_regular(ROOT / name)
        destination = archive / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(content)
        identities[name] = evidence.digest(content)
    write_new(output / "operational-source-manifest.json", identities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "generation", "record-job"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--prior-attempt", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shared-freeze", type=Path)
    parser.add_argument("--model", choices=("smollm2", "qwen2.5"))
    args = parser.parse_args()
    if args.command == "record-job":
        if args.output.resolve().is_relative_to(ROOT):
            parser.error("Raw operational observations must remain outside the checkout")
        if not (args.output / "NOTICE.md").exists():
            retain_notice(args.output)
        if args.prior_attempt is not None:
            if args.prior_attempt.resolve().is_relative_to(ROOT):
                parser.error("Prior assembly observations must remain outside the checkout")
            for name in ("assembly-started.json", "assembly-failure.json", "assembly.json"):
                source = args.prior_attempt / name
                if source.exists():
                    content = evidence.read_regular(source)
                    destination = args.output / "prior-assembly" / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("xb") as stream:
                        stream.write(content)
        write_new(args.output / "workflow-job-observation.json", {
            "schema": "nwl-linked-hosted-job-observation-v1", **identity(), "host": host_observation(),
            "job_status": os.environ.get("NWL_JOB_STATUS"),
            "step_outcomes": {key.removeprefix("NWL_STEP_").lower(): value for key, value in os.environ.items()
                              if key.startswith("NWL_STEP_")},
            "interpretation": "Infrastructure status only; missing results are not completed measurements.",
            "artifact_visibility": "Public download; 30-day retention; see NOTICE.md."})
        return
    if args.cache is None or args.prior_attempt is None:
        parser.error("--cache and --prior-attempt are required")
    if args.command == "generation" and (args.model is None or args.shared_freeze is None):
        parser.error("generation requires --model and --shared-freeze")
    paths = validate_locations(args.cache, args.prior_attempt, args.output, args.shared_freeze)
    cache, prior, output = paths[:3]
    shared = paths[3] if len(paths) == 4 else None
    # Each artifact root is exclusive to one job and one initial attempt.
    retain_notice(output.parent)
    try:
        validate_host(args.command)
        freeze(cache, prior, output, shared)
        if args.command == "generation":
            execute(cache, prior, output, args.model, shared)
    except Exception as exc:
        write_new(output.parent / "wrapper-failure.json", {
            "schema": "nwl-linked-hosted-wrapper-failure-v1", **identity(), "stage": args.command,
            "error": {"type": type(exc).__name__, "message": str(exc)[:2000]},
            "scope": "Infrastructure or execution failure; not a completed linked result."})
        raise


if __name__ == "__main__":
    main()
