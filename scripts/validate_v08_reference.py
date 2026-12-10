#!/usr/bin/env python3
"""Freeze and execute one current-source pretrained engineering reference.

Inputs and interventions are fixed authored software fixtures, not a capability
benchmark. Raw records and the complete executed source archive are retained.
"""
from __future__ import annotations

import argparse
import copy
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

import validate_multimodel_reference as legacy
import v08_reference_contract as contract

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    legacy.arc.write_json(path, value)


def rng_state():
    import numpy as np
    import torch
    numpy_state = np.random.get_state()
    return (random.getstate(), (numpy_state[0], numpy_state[1].tobytes(), *numpy_state[2:]),
            torch.random.get_rng_state().numpy().tobytes())


def make_plan(cache, model, download=False):
    assets = legacy.source_assets(cache, model, download)
    return {"schema": "nwl-v08-runtime-plan-v1", "version": contract.VERSION,
            "model_key": model, "model": {k: legacy.MODELS[model][k] for k in ("repository", "revision", "license", "tensor")},
            "assets": [{k: v for k, v in asset.items() if k != "origin"} for asset in assets],
            "source_code_sha256": contract.source_identity(ROOT),
            "environment": copy.deepcopy(legacy.ENVIRONMENT), "python": platform.python_version(),
            "packages": {name: metadata.version(name) for name in ("torch", "transformers", "tokenizers", "safetensors", "numpy")},
            "integration": copy.deepcopy(legacy.INTEGRATION), "dataset": contract.dataset(),
            "suite": contract.suite(model), "generation": {"max_new_tokens": 8, "stop": [], "bootstrap_samples": 100, "seed": 1729},
            "declaration": json.loads((ROOT / contract.DECLARATION).read_text(encoding="utf-8"))}


def execute(cache, output, plan):
    import torch
    from neural_weight_lab.evaluation import compare_evaluation
    from neural_weight_lab.evaluation_suites import compare_suite
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1729)
    started = time.perf_counter()
    key = plan["model_key"]
    record = {"schema": contract.SCHEMA, "version": contract.VERSION, "attempt": contract.ATTEMPT,
              "status": "running", "model_key": key, "plan": plan,
              "plan_sha256": contract.digest(contract.canonical(plan)), "checks": {},
              "scope": "Repeated authored integration observations; no capability improvement or independent holdout claim."}
    write(output / "execution-started.json", {"plan_sha256": record["plan_sha256"]})
    workspace = runtime = source_state = None
    edit_active = False
    try:
        workspace = TensorWorkspace(cache / legacy.MODELS[key]["directory"])
        runtime = ResearchRuntime(workspace)
        record["execution_check"] = runtime.verify()
        record["integration"] = legacy.integration(runtime, {"protocol": plan["integration"], "model": plan["model"]})
        write(output / "integration.json", record["integration"])
        source_state = legacy.loaded_state(runtime)
        name = plan["model"]["tensor"]
        original = float(runtime._executable_parameter(name)[0].detach())
        record["diagnostic_edit"] = workspace.edit(name, [0], original + 0.02, expected_revision=workspace.revision)
        edit_active = True
        runtime._ensure_model()
        loaded_before, workspace_before, rng_before = legacy.loaded_state(runtime), legacy.workspace_state(runtime), rng_state()
        record["single_dataset"] = compare_evaluation(runtime, plan["dataset"], **plan["generation"])
        write(output / "single-dataset.json", record["single_dataset"])
        record["linked_suite"] = compare_suite(runtime, plan["suite"], bootstrap_samples=100, seed=1729)
        write(output / "linked-suite.json", record["linked_suite"])
        record["checks"].update(comparisons_restore_loaded_state=legacy.loaded_state(runtime) == loaded_before,
                                comparisons_preserve_workspace=legacy.workspace_state(runtime) == workspace_before,
                                comparisons_preserve_rng=rng_state() == rng_before)
        workspace.undo()
        edit_active = False
        runtime._ensure_model()
        record["checks"].update(undo_restores_loaded_state=legacy.loaded_state(runtime) == source_state,
                                overlay_empty_after_undo=not workspace.patch()["edits"])
        record["status"] = "completed"
    except BaseException as exc:
        record.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)[:2048]})
        if getattr(exc, "partial_result", None) is not None:
            record["partial_result"] = exc.partial_result
        cleanup = {"edit_cleanup_required": edit_active, "restoration_verified": None}
        try:
            if edit_active:
                workspace.undo()
                runtime._ensure_model()
                cleanup["restoration_verified"] = (legacy.loaded_state(runtime) == source_state
                                                    and not workspace.patch()["edits"])
        except BaseException as cleanup_error:
            cleanup["error"] = {"type": type(cleanup_error).__name__, "message": str(cleanup_error)[:2048]}
        record["failure_cleanup"] = cleanup
        raise
    finally:
        try:
            observed = legacy.source_assets(cache, key)
            record["checks"]["source_files_unchanged"] = [{k: v for k, v in asset.items() if k != "origin"} for asset in observed] == plan["assets"]
            record["checks"]["implementation_files_unchanged"] = contract.source_identity(ROOT) == plan["source_code_sha256"]
            if record["status"] == "completed":
                contract.verify_record(record, ROOT)
        except BaseException as exc:
            record.update(status="failed", verification_error={"type": type(exc).__name__, "message": str(exc)})
        record["cost"] = {"elapsed_seconds": time.perf_counter() - started,
                          "process_peak_rss_bytes": legacy.arc.peak_rss_bytes()}
        try:
            write(output / "summary.json", record)
        finally:
            if workspace is not None:
                workspace.close()
    if record["status"] != "completed":
        raise RuntimeError("Current-source verification failed; inspect the retained summary")
    print(json.dumps({"status": record["status"], "model": key, "seconds": record["cost"]["elapsed_seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=contract.MODELS, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    cache, output = args.cache.resolve(), args.output.resolve()
    if (cache.is_relative_to(ROOT) or output.is_relative_to(ROOT)
            or cache.is_relative_to(output) or output.is_relative_to(cache)):
        raise ValueError("Source, cache and new evidence directories must be separate")
    output.mkdir(parents=True, exist_ok=False)
    try:
        plan = make_plan(cache, args.model, args.download)
        write(output / "frozen-plan.json", plan)
        for name, expected in plan["source_code_sha256"].items():
            content = (ROOT / name).read_bytes()
            if contract.digest(content) != expected:
                raise ValueError("Source changed during pre-forward archive")
            destination = output / "sources" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write(content)
    except BaseException as exc:
        write(output / "preflight-failure.json", {"phase": "before_model_forward", "model_key": args.model,
              "type": type(exc).__name__, "message": str(exc)[:2048], "restoration": "No model execution started"})
        raise
    print("Frozen current implementation and protocol before the first model forward.", flush=True)
    if args.freeze_only:
        return
    os.environ.update(NWL_DEVICE="cpu", NWL_MAX_RUNTIME_PARAMETERS="600000000", NWL_MEMORY_BUDGET_MB="4096",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        execute(cache, output, plan)
    except BaseException as exc:
        published = False
        try:
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            published = (isinstance(summary, dict) and summary.get("schema") == contract.SCHEMA
                         and summary.get("status") in {"completed", "failed"}
                         and summary.get("plan_sha256") == contract.digest(contract.canonical(plan)))
        except (OSError, ValueError):
            pass
        if not published:
            write(output / "execution-failure.json", {"model_key": args.model, "type": type(exc).__name__,
                  "message": str(exc)[:2048], "restoration": "No completed summary; inspect retained state and logs"})
        raise


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
