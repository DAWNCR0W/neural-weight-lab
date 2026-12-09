#!/usr/bin/env python3
"""Record the declared hosted recovery without changing the scientific drivers.

This standard-library wrapper never edits a model or a repository file itself.
All raw artifacts and downloaded assets must be outside the checkout. Every
scientific subprocess has an exclusive process observation, including failure.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

import publish_reference_evidence as evidence


ROOT = Path(__file__).resolve().parents[1]
ATTEMPT = "recovery-attempt03"
BRANCH = "refs/heads/research/v06-recovery-attempt03"
NOTICE = """# Public raw reference artifact notice

These are public GitHub Actions download artifacts, retained for 30 days.
They can contain original benchmark excerpts, rendered inputs, reference
answers, generated completions, and sparse numeric edit records. They are
not the redacted repository publication. Driver fields describing raw data
as not redistributed refer to that redacted publication; this notice records
the additional public distribution of these workflow artifacts.

## Dataset attribution and licenses

ARC-Easy: Peter Clark and the Allen Institute for Artificial Intelligence,
Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge
(2018). Source: https://huggingface.co/datasets/allenai/ai2_arc
Revision: 210d026faf9955653af8916fad021475a3f00453.
License: Creative Commons Attribution-ShareAlike 4.0 International,
https://creativecommons.org/licenses/by-sa/4.0/ .

BoolQ: Christopher Clark and the Google Research contributors, BoolQ:
Exploring the Surprising Difficulty of Natural Yes/No Questions (2019).
Source: https://huggingface.co/datasets/google/boolq
Revision: 35b264d03638db9f4ce671b711558bf7ff0f80d5.
License: Creative Commons Attribution-ShareAlike 3.0 Unported,
https://creativecommons.org/licenses/by-sa/3.0/ .

Selected source question/passage/choice text is preserved. The frozen driver
adds English instructions and chat formatting and converts source answer
fields to declared labels; these transformations are visible in the source
archive. The licensed source material and its adaptations retain their
applicable attribution/share-alike terms. No endorsement is implied.

## Models and project-generated records

SmolLM2-135M-Instruct: Hugging Face,
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
revision 12fd25f77366fa6b3b4b768ec3050bf629380bac; Apache-2.0.
Qwen2.5-0.5B-Instruct: Qwen,
https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
revision 7ae557604adf67be50417f59c2c2f167def9a775; Apache-2.0.
Apache license: https://www.apache.org/licenses/LICENSE-2.0 .
GPT-2 (authored integration only): OpenAI,
https://huggingface.co/openai-community/gpt2
revision 607a30d783dfa663caf39e06633721c8d4cfcd7e; MIT.
Model weights and download caches are excluded from these artifacts.

Neural Weight Lab created the execution observations, numerical measurements,
and generated outputs in this experiment. Repository code and authored
fixtures use the repository license. Model-generated text is not an assertion
of correctness or an override of any third-party rights in reproduced text.
Sparse numeric records are experimental interventions, not endorsed models.

The original attempt01 detailed record is unavailable; attempt02 is incomplete
and retained separately. Attempt03 repeats the fixed protocol. No fresh
independent holdout, pooling of attempts, or outcome-based selection is claimed.
"""


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(evidence.canonical_bytes(value) + b"\n")


def identity():
    return {"attempt": ATTEMPT, "source_commit": os.environ.get("GITHUB_SHA"),
            "repository": os.environ.get("GITHUB_REPOSITORY"), "ref": os.environ.get("GITHUB_REF"),
            "run_id": os.environ.get("GITHUB_RUN_ID"), "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
            "job": os.environ.get("GITHUB_JOB"), "recorded_at_utc": datetime.now(timezone.utc).isoformat()}


def host_observation(meminfo_path=Path("/proc/meminfo")):
    """Capture only named capacity fields, never a process environment dump."""
    memory = {"MemTotal": None, "MemAvailable": None}
    try:
        with Path(meminfo_path).open("r", encoding="ascii") as stream:
            content = stream.read(8193)
        if len(content) > 8192:
            raise ValueError("Host memory observation exceeds its bound")
        for line in content.splitlines():
            match = re.fullmatch(r"(MemTotal|MemAvailable):\s+([0-9]{1,16})\s+kB", line)
            if match:
                memory[match[1]] = int(match[2]) * 1024
    except (OSError, UnicodeError, ValueError):
        pass
    return {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count(), "memory_total_bytes": memory["MemTotal"],
            "memory_available_bytes": memory["MemAvailable"],
            "memory_source": "/proc/meminfo named fields; null means unavailable or invalid"}


def validate_declaration(root=ROOT):
    content = evidence.read_regular(root / evidence.HOSTED_DECLARATION, evidence.MAX_PART_BYTES)
    if evidence.digest(content) != evidence.HOSTED_DECLARATION_SHA256:
        raise ValueError("The immutable attempt03 declaration changed")
    declaration = evidence._json(content)
    if declaration["recovery_attempt_id"] != ATTEMPT:
        raise ValueError("Unexpected recovery attempt identity")
    for name, expected in declaration["source_code_sha256"].items():
        if evidence.digest(evidence.read_regular(evidence.safe_child(root, name))) != expected:
            raise ValueError("The predeclared scientific source changed: " + name)
    prior = declaration["retained_attempt02_evidence"]
    path = root / "docs/evidence" / prior["path"]
    if evidence.digest(evidence.read_regular(path, evidence.MAX_PART_BYTES)) != prior["sha256"]:
        raise ValueError("The preserved incomplete attempt02 bundle changed")
    payload, _ = evidence.verify_bundle(path)
    if evidence.digest(evidence.canonical_bytes(payload)) != prior["canonical_payload_sha256"]:
        raise ValueError("The preserved attempt02 payload changed")
    return declaration, content


def validate_host():
    if os.environ.get("GITHUB_REF") != BRANCH or os.environ.get("GITHUB_RUN_ATTEMPT") != "1":
        raise ValueError("Only the explicitly declared branch and initial workflow attempt may execute")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if head != os.environ.get("GITHUB_SHA"):
        raise ValueError("Checkout does not match the exact triggering source commit")


def validate_locations(cache, output):
    cache, output = Path(cache).resolve(), Path(output).resolve()
    if cache.is_relative_to(ROOT) or output.is_relative_to(ROOT):
        raise ValueError("Assets and raw evidence must remain outside the repository")
    if cache.is_relative_to(output) or output.is_relative_to(cache):
        raise ValueError("Assets and raw evidence must be separate")
    return cache, output


def run_process(command, directory, label):
    directory.mkdir(parents=True, exist_ok=True)
    observation = {"schema": "nwl-hosted-process-observation-v1", **identity(), "host": host_observation(), "label": label,
                   "command": command, "confirmed_termination_cause": None}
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
                                             "sha256": evidence.digest(path.read_bytes())}
                                 for path in (stdout, stderr) if path.exists()}})
    write_new(directory / (label + ".process-observation.json"), observation)
    if code != 0:
        raise RuntimeError(f"Scientific subprocess {label} failed; return code {code}; see retained process observation")
    return stdout


def check_frozen_plan(plan, declaration):
    fingerprint = evidence.digest(evidence.canonical_bytes(plan))
    if (fingerprint != declaration["expected_frozen_plan_sha256"]
            or plan.get("source_code_sha256") != declaration["source_code_sha256"]
            or plan.get("packages") != declaration["execution_environment"]["packages"]
            or plan.get("python") != declaration["execution_environment"]["python"]):
        raise ValueError("Frozen scientific plan differs from the immutable attempt03 declaration")
    return fingerprint


def freeze(cache, output, shared=None):
    declaration, content = validate_declaration()
    if output.exists() or output.is_symlink():
        raise FileExistsError("An existing model attempt cannot be overwritten or retried")
    command = [sys.executable, "-u", "scripts/validate_generation_suite_reference.py",
               "--cache", str(cache), "--output", str(output), "--download", "--freeze-only"]
    stdout = run_process(command, output.parent / "operational", "freeze")
    plan = evidence._json(evidence.read_regular(output / "frozen-plan.json"))
    fingerprint = check_frozen_plan(plan, declaration)
    reported = evidence._json(evidence.read_regular(stdout))
    if (reported.get("status") != "frozen" or reported.get("protocol_sha256") != fingerprint
            or type(reported.get("public_model_forward_passes")) is not int
            or reported["public_model_forward_passes"] != 0):
        raise ValueError("The driver's actual freeze output does not establish zero forwards and the same plan")
    shared_identity = None
    if shared is not None:
        context = evidence._recovery_context(shared, ROOT, evidence.HOSTED_DECLARATION)
        if context[3] != plan or context[4] != fingerprint:
            raise ValueError("Worker frozen plan differs from the shared pre-inference plan")
        shared_identity = {"frozen_plan_sha256": context[4],
                           "freeze_observation_sha256": evidence.digest(evidence.read_regular(
                               shared / "recovery-freeze-observation.json"))}
    with (output / "recovery-declaration.json").open("xb") as stream:
        stream.write(content)
    observation = {"schema": "nwl-recovery-freeze-observation-v1", **identity(),
                   "recovery_declaration_sha256": evidence.HOSTED_DECLARATION_SHA256,
                   "frozen_plan_sha256": fingerprint,
                   "public_model_forward_passes_in_recovery_before_freeze": 0,
                   "original_full_manifest_available": False, "fresh_independent_holdout": False,
                   "driver_freeze_stdout_sha256": evidence.digest(evidence.read_regular(stdout)),
                   "driver_freeze_output": reported, "shared_freeze": shared_identity}
    write_new(output / "recovery-freeze-observation.json", observation)
    evidence._recovery_context(output, ROOT, evidence.HOSTED_DECLARATION)


def execute(cache, output, model, shared):
    if shared is None:
        raise ValueError("Model scoring requires the independently retained shared freeze")
    context = evidence._recovery_context(output, ROOT, evidence.HOSTED_DECLARATION)
    shared_context = evidence._recovery_context(shared, ROOT, evidence.HOSTED_DECLARATION)
    if context[3] != shared_context[3] or context[4] != shared_context[4]:
        raise ValueError("Shared and worker plans differ; model scoring refused")
    if (output / model).exists() or (output / model).is_symlink():
        raise FileExistsError("An existing model execution cannot be overwritten or retried")
    command = [sys.executable, "-u", "scripts/validate_generation_suite_reference.py",
               "--cache", str(cache), "--output", str(output), "--execute-model", model]
    run_process(command, output.parent / "operational", model)
    evidence._completed_model(output, model, context[3], context[4], context[6])


def integration(cache, output, model):
    validate_declaration()
    if output.exists() or output.is_symlink():
        raise FileExistsError("An existing integration attempt cannot be overwritten or retried")
    common = [sys.executable, "-u", "scripts/validate_multimodel_reference.py", "--cache", str(cache),
              "--output", str(output), "--model", model, "--task", "integration"]
    operational = output.parent / "operational"
    run_process([*common, "--download", "--freeze-only"], operational, "integration-freeze")
    plan_bytes = evidence.read_regular(output / "frozen-plan.json")
    write_new(output / "recovery-freeze-observation.json", {
        "schema": "nwl-integration-recovery-freeze-observation-v1", **identity(), "model": model,
        "recovery_declaration_sha256": evidence.HOSTED_DECLARATION_SHA256,
        "frozen_plan_sha256": evidence.digest(evidence.canonical_bytes(evidence._json(plan_bytes))),
        "public_model_forward_passes_in_job_before_freeze": 0,
        "scope": "Authored integration after successful generation jobs; not a benchmark or new holdout."})
    run_process([*common, "--execute-frozen"], operational, "integration-execute")
    if evidence.read_regular(output / "frozen-plan.json") != plan_bytes:
        raise ValueError("The integration plan changed during execution")
    summary = evidence._json(evidence.read_regular(output / "summary.json"))
    if summary.get("status") != "completed" or summary.get("error") is not None:
        raise ValueError("Integration did not produce a completed result")


def retain_notice(output):
    output.mkdir(parents=True, exist_ok=True)
    notice = output / "NOTICE.md"
    if not notice.exists():
        with notice.open("x", encoding="utf-8") as stream:
            stream.write(NOTICE)
    # Archive the operational implementation separately from the unchanged
    # scientific source archive. None of these files load a model.
    archive = output / "operational-source"
    archive.mkdir(exist_ok=True)
    for name in ("scripts/run_reference_recovery.py", "scripts/publish_reference_evidence.py",
                 ".github/workflows/reference-recovery.yml", evidence.HOSTED_DECLARATION):
        source = ROOT / name
        destination = archive / Path(name).name
        if source.is_file() and not destination.exists():
            shutil.copyfile(source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "generation", "integration", "record-job"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shared-freeze", type=Path)
    parser.add_argument("--model", choices=("gpt2", "smollm2", "qwen2.5"))
    args = parser.parse_args()
    if args.command == "record-job":
        if args.output.resolve().is_relative_to(ROOT):
            parser.error("Raw infrastructure observations must remain outside the checkout")
        retain_notice(args.output)
        write_new(args.output / "workflow-job-observation.json", {
            "schema": "nwl-hosted-job-observation-v1", **identity(), "host": host_observation(),
            "job_status": os.environ.get("NWL_JOB_STATUS"),
            "step_outcomes": {key.removeprefix("NWL_STEP_").lower(): value for key, value in os.environ.items()
                              if key.startswith("NWL_STEP_")},
            "interpretation": "Infrastructure status only. A missing result is not a completed scientific measurement.",
            "artifact_visibility": "Public download; 30-day retention; see NOTICE.md."})
        return
    if args.cache is None:
        parser.error("--cache is required for a scientific stage")
    cache, output = validate_locations(args.cache, args.output)
    retain_notice(output.parent)
    try:
        validate_host()
        if args.command == "freeze":
            freeze(cache, output)
        elif args.command == "generation":
            if args.model not in evidence.MODEL_KEYS or args.shared_freeze is None:
                parser.error("generation requires a declared model and --shared-freeze")
            freeze(cache, output, args.shared_freeze)
            execute(cache, output, args.model, args.shared_freeze)
        else:
            if args.model is None:
                parser.error("integration requires --model")
            integration(cache, output, args.model)
    except Exception as exc:
        write_new(output.parent / "wrapper-failure.json", {
            "schema": "nwl-hosted-wrapper-failure-v1", **identity(), "stage": args.command,
            "error": {"type": type(exc).__name__, "message": str(exc)[:2000]},
            "scope": "Infrastructure or execution failure; not a completed model result."})
        raise


if __name__ == "__main__":
    main()
