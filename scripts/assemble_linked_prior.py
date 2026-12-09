#!/usr/bin/env python3
"""Assemble verified hosted prior evidence without loading or evaluating a model.

Inputs are separately extracted attempt03 artifacts. Raw evidence stays outside
the checkout. Every output directory is exclusive, including failed assemblies.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat

import validate_linked_reference as driver


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "DAWNCR0W/neural-weight-lab"
REF = "refs/heads/research/v06-recovery-attempt03"
COMMON_FILES = ("frozen-plan.json", "executed-source-manifest.json", "recovery-declaration.json",
                "recovery-freeze-observation.json")
WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".h5", ".pkl"}
MAX_FILES = 1024
MAX_TOTAL_BYTES = 128 * 1024 * 1024


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def write_new(path, value):
    with path.open("xb") as stream:
        stream.write(canonical(value) + b"\n")


def absolute(path):
    return Path(os.path.abspath(path))


def regular_parents(path):
    for parent in reversed((path, *path.parents)):
        if not stat.S_ISDIR(parent.stat(follow_symlinks=False).st_mode):
            raise ValueError("Artifact paths require real directories without symbolic links")


def relative_name(name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("Unsafe artifact path")
    relative = PurePosixPath(name)
    if relative.is_absolute() or relative.as_posix() != name or any(part in {".", ".."} for part in relative.parts):
        raise ValueError("Unsafe artifact path")
    return relative


def inventory(root):
    """Inspect every extracted entry without following links or reading weights."""
    regular_parents(root)
    files, pending, entries, total = {}, [root], 0, 0
    while pending:
        directory = pending.pop()
        for path in sorted(directory.iterdir()):
            entries += 1
            if entries > MAX_FILES:
                raise ValueError("Artifact entry count exceeds the assembly budget")
            name = path.relative_to(root).as_posix()
            relative_name(name)
            info = path.stat(follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif stat.S_ISREG(info.st_mode):
                if path.suffix.lower() in WEIGHT_SUFFIXES:
                    raise ValueError("Model weights or serialized model objects cannot enter prior assembly")
                total += info.st_size
                if info.st_size > driver.MAX_ARTIFACT_BYTES or total > MAX_TOTAL_BYTES:
                    raise ValueError("Artifact bytes exceed the bounded assembly budget")
                files[name] = driver._signature(info)
            else:
                raise ValueError("Artifact entries must be regular files or real directories")
    return files


def identity(value, expected, job, schema):
    if (not isinstance(value, dict) or value.get("schema") != schema
            or any(value.get(key) != item for key, item in {**expected, "job": job}.items())
            or not isinstance(value.get("recorded_at_utc"), str) or not value["recorded_at_utc"]):
        raise ValueError("Artifact observation differs from the requested run, source or job identity")


def inspect_artifact(root, files, expected, job):
    def read(name):
        relative_name(name)
        if name not in files:
            raise ValueError("Required artifact file is missing: " + name)
        return driver.read_bytes(root / name)

    common = {name: read("attempt/" + name) for name in COMMON_FILES}
    plan, source, freeze = (driver.parse_json(common[name]) for name in
                            ("frozen-plan.json", "executed-source-manifest.json", "recovery-freeze-observation.json"))
    if (not isinstance(plan, dict) or not isinstance(source, dict) or not source
            or plan.get("source_code_sha256") != source or not isinstance(plan.get("assets"), list)):
        raise ValueError("Artifact frozen plan and source manifest disagree")
    source_names = {"attempt/executed-source/" + str(name) for name in source}
    if {name for name in files if name.startswith("attempt/executed-source/")} != source_names:
        raise ValueError("Archived scientific sources are missing or unexpected")
    for name, expected_hash in source.items():
        relative_name(name)
        if (not isinstance(expected_hash, str) or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None
                or digest(read("attempt/executed-source/" + name)) != expected_hash):
            raise ValueError("Archived scientific source differs from its manifest")
    identity(freeze, expected, job, "nwl-recovery-freeze-observation-v1")
    stdout_bytes = read("operational/freeze.stdout.log")
    stdout = driver.parse_json(stdout_bytes)
    plan_hash = digest(canonical(plan))
    if (freeze.get("frozen_plan_sha256") != plan_hash
            or freeze.get("recovery_declaration_sha256") != digest(common["recovery-declaration.json"])
            or type(freeze.get("public_model_forward_passes_in_recovery_before_freeze")) is not int
            or freeze["public_model_forward_passes_in_recovery_before_freeze"] != 0
            or freeze.get("original_full_manifest_available") is not False
            or freeze.get("fresh_independent_holdout") is not False
            or freeze.get("driver_freeze_stdout_sha256") != digest(stdout_bytes)
            or freeze.get("driver_freeze_output") != stdout
            or not isinstance(stdout, dict) or stdout.get("status") != "frozen"
            or stdout.get("protocol_sha256") != plan_hash
            or type(stdout.get("public_model_forward_passes")) is not int or stdout["public_model_forward_passes"] != 0):
        raise ValueError("Artifact freeze does not bind the original zero-forward driver output")
    observed_job = driver.parse_json(read("workflow-job-observation.json"))
    identity(observed_job, expected, job, "nwl-hosted-job-observation-v1")
    outcomes = observed_job.get("step_outcomes")
    required = {"python", "dependencies", "scientific"} | ({"shared"} if job == "generation" else set())
    if (observed_job.get("job_status") != "success" or not isinstance(outcomes, dict)
            or not required.issubset(outcomes) or any(value != "success" for value in outcomes.values())):
        raise ValueError("Artifact workflow and all required scientific steps must have succeeded")
    return {"plan": plan, "source": source, "freeze": freeze, "common": common, "plan_hash": plan_hash}


def assemble(shared_artifact, smollm2_artifact, qwen_artifact, *, run_id, source_commit, output):
    if (not isinstance(run_id, str) or re.fullmatch(r"[1-9][0-9]*", run_id) is None
            or not isinstance(source_commit, str) or re.fullmatch(r"[0-9a-f]{40}", source_commit) is None):
        raise ValueError("An explicit numeric run ID and lowercase 40-character source commit are required")
    roots = {"shared": absolute(shared_artifact), "smollm2": absolute(smollm2_artifact), "qwen2.5": absolute(qwen_artifact)}
    output = absolute(output)
    paths = [*roots.values(), output]
    if any(path.is_relative_to(ROOT) for path in paths) or any(
            left.is_relative_to(right) or right.is_relative_to(left)
            for index, left in enumerate(paths) for right in paths[index + 1:]):
        raise ValueError("Artifacts and output must be disjoint directories outside the repository")
    # Check existing ancestors before creating a new, never reusable attempt.
    parent = output.parent
    while not parent.exists() and not parent.is_symlink():
        parent = parent.parent
    regular_parents(parent)
    output.parent.mkdir(parents=True, exist_ok=True)
    regular_parents(output.parent)
    output.mkdir(exist_ok=False)
    expected = {"attempt": driver.PRIOR_ATTEMPT_ID, "source_commit": source_commit, "repository": REPOSITORY,
                "ref": REF, "run_id": run_id, "run_attempt": "1"}
    copied = {}
    write_new(output / "assembly-started.json", {"schema": "nwl-linked-prior-assembly-start-v1", **expected,
              "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
              "artifacts": {key: str(path) for key, path in roots.items()}, "model_execution_performed": False})
    try:
        inventories = {key: inventory(path) for key, path in roots.items()}
        for key, files in inventories.items():
            if any(name.startswith("attempt/" + model + "/") for name in files
                   for model in driver.MODEL_KEYS if model != key):
                raise ValueError("Artifact contains model results outside its declared worker")
        inspected = {key: inspect_artifact(path, inventories[key], expected,
                     "shared-freeze" if key == "shared" else "generation") for key, path in roots.items()}
        shared = inspected["shared"]
        if shared["freeze"].get("shared_freeze") is not None:
            raise ValueError("The shared artifact must contain the original shared freeze")
        binding = {"frozen_plan_sha256": shared["plan_hash"],
                   "freeze_observation_sha256": digest(shared["common"]["recovery-freeze-observation.json"])}
        for key in driver.MODEL_KEYS:
            worker = inspected[key]
            if (any(worker["common"][name] != shared["common"][name] for name in COMMON_FILES[:-1])
                    or worker["source"] != shared["source"] or worker["freeze"].get("shared_freeze") != binding):
                raise ValueError("Worker common bytes or original shared-freeze binding differ")
        selected = {}

        def select(key, source, destination):
            relative_name(source)
            relative_name(destination)
            if source not in inventories[key] or destination in selected:
                raise ValueError("Missing or overlapping prior assembly file: " + destination)
            selected[destination] = roots[key] / source

        common = (*COMMON_FILES, *("executed-source/" + name for name in shared["source"]))
        for name in common:
            select("shared", "attempt/" + name, name)
        select("shared", "workflow-job-observation.json", "workflow-job-observation.json")
        select("shared", "operational/freeze.stdout.log", "worker-provenance/shared-freeze.stdout.log")
        for key in driver.MODEL_KEYS:
            prefix = "worker-provenance/" + key + "/"
            for name in common:
                select(key, "attempt/" + name, prefix + name)
            select(key, "operational/freeze.stdout.log", prefix + "freeze.stdout.log")
            select(key, "workflow-job-observation.json", prefix + "workflow-job-observation.json")
            result_files = [name for name in inventories[key] if name.startswith("attempt/" + key + "/")]
            if not result_files or any(PurePosixPath(name).suffix != ".json" for name in result_files):
                raise ValueError("Worker model result directory must contain regular JSON evidence")
            for name in result_files:
                select(key, name, name.removeprefix("attempt/"))
        for name, source_path in sorted(selected.items()):
            content = driver.read_bytes(source_path)
            destination = output / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            regular_parents(destination.parent)
            with destination.open("xb") as stream:
                stream.write(content)
            copied[name] = digest(content)
        imported = driver.import_prior(output, shared["plan"]["assets"])
        if any(inventory(path) != inventories[key] for key, path in roots.items()):
            raise ValueError("A source artifact changed during prior assembly")
        if any(digest(driver.read_bytes(output / name)) != expected_hash for name, expected_hash in copied.items()):
            raise ValueError("An assembled file changed before acceptance")
        record = {"schema": "nwl-linked-prior-assembly-v1", "status": "completed", **expected,
                  "files_sha256": copied, "prior_identity": imported["identity"], "model_execution_performed": False,
                  "scope": "Exact prior03 artifact assembly and validation; no new inference, fitting or outcome selection."}
        # Local paths and timestamps stay in the operational start record. This
        # accepted manifest is deterministic across independent hosted workers.
        write_new(output / "assembly.json", record)
        return record
    except BaseException as exc:
        write_new(output / "assembly-failure.json", {"schema": "nwl-linked-prior-assembly-failure-v1",
                  "status": "failed", **expected, "files_sha256": copied,
                  "error": {"type": type(exc).__name__, "message": str(exc)[:2048]},
                  "model_execution_performed": False,
                  "scope": "Incomplete assembly is retained and cannot be retried in the same directory."})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shared-artifact", "smollm2-artifact", "qwen-artifact", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args(argv)
    assemble(args.shared_artifact, args.smollm2_artifact, args.qwen_artifact,
             run_id=args.run_id, source_commit=args.source_commit, output=args.output)
    print(json.dumps({"status": "completed", "output": str(absolute(args.output)),
                      "assembly_sha256": digest(driver.read_bytes(args.output / "assembly.json"))}), flush=True)


if __name__ == "__main__":
    main()
