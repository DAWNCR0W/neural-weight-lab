"""Shared lifecycle for version-declared, source-frozen engineering references.

Use a release-specific validate_vNN_reference.py entry point. Inputs remain
fixed authored fixtures, not independent capability measurements.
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
import time

import validate_multimodel_reference as legacy


class RuntimeReferenceRunner:
    """Freeze, execute and durably retain one model's declared observations."""

    def __init__(self, root, contract):
        self.ROOT = Path(root).resolve()
        self.contract = contract
        self.legacy = legacy
        self.os = os

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.legacy.arc.write_json(path, value)

    def rng_state(self):
        import numpy as np
        import torch
        numpy_state = np.random.get_state()
        return (random.getstate(), (numpy_state[0], numpy_state[1].tobytes(), *numpy_state[2:]),
                torch.random.get_rng_state().numpy().tobytes())

    def make_plan(self, cache, model, download=False):
        assets = self.legacy.source_assets(cache, model, download)
        return {"schema": self.contract.PLAN_SCHEMA, "version": self.contract.VERSION,
                "model_key": model, "model": {k: self.legacy.MODELS[model][k] for k in ("repository", "revision", "license", "tensor")},
                "assets": [{k: v for k, v in asset.items() if k != "origin"} for asset in assets],
                "source_code_sha256": self.contract.source_identity(self.ROOT),
                "environment": copy.deepcopy(self.legacy.ENVIRONMENT), "python": platform.python_version(),
                "packages": {name: metadata.version(name) for name in ("torch", "transformers", "tokenizers", "safetensors", "numpy")},
                "integration": copy.deepcopy(self.legacy.INTEGRATION), "dataset": self.contract.dataset(),
                "suite": self.contract.suite(model), "generation": {"max_new_tokens": 8, "stop": [], "bootstrap_samples": 100, "seed": 1729},
                "declaration": json.loads((self.ROOT / self.contract.DECLARATION).read_text(encoding="utf-8"))}

    def execute(self, cache, output, plan):
        import torch
        from neural_weight_lab.evaluation import _partial_json, _partial_result, compare_evaluation
        from neural_weight_lab.evaluation_suites import compare_suite
        from neural_weight_lab.runtime import ResearchRuntime
        from neural_weight_lab.tensors import TensorWorkspace

        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(1729)
        started = time.perf_counter()
        key = plan["model_key"]
        record = {"schema": self.contract.SCHEMA, "version": self.contract.VERSION, "attempt": self.contract.ATTEMPT,
                  "status": "running", "model_key": key, "plan": plan,
                  "plan_sha256": self.contract.digest(self.contract.canonical(plan)), "checks": {},
                  "scope": "Repeated authored integration observations; no capability improvement or independent holdout claim."}
        self.write(output / "execution-started.json", {"plan_sha256": record["plan_sha256"]})
        workspace = runtime = source_state = None
        edit_active = False
        phase = "initialization"
        try:
            workspace = TensorWorkspace(cache / self.legacy.MODELS[key]["directory"])
            runtime = ResearchRuntime(workspace)
            phase = "execution_check"
            record["execution_check"] = runtime.verify()
            phase = "integration"
            record["integration"] = self.legacy.integration(runtime, {"protocol": plan["integration"], "model": plan["model"]})
            self.write(output / "integration.json", record["integration"])
            phase = "diagnostic_edit"
            source_state = self.legacy.loaded_state(runtime)
            name = plan["model"]["tensor"]
            original = float(runtime._executable_parameter(name)[0].detach())
            record["diagnostic_edit"] = workspace.edit(name, [0], original + 0.02, expected_revision=workspace.revision)
            edit_active = True
            runtime._ensure_model()
            loaded_before, workspace_before, rng_before = self.legacy.loaded_state(runtime), self.legacy.workspace_state(runtime), self.rng_state()
            phase = "single_dataset"
            record["single_dataset"] = compare_evaluation(runtime, plan["dataset"], **plan["generation"])
            self.write(output / "single-dataset.json", record["single_dataset"])
            phase = "linked_suite"
            record["linked_suite"] = compare_suite(runtime, plan["suite"], bootstrap_samples=100, seed=1729)
            self.write(output / "linked-suite.json", record["linked_suite"])
            phase = "restoration"
            record["checks"].update(comparisons_restore_loaded_state=self.legacy.loaded_state(runtime) == loaded_before,
                                    comparisons_preserve_workspace=self.legacy.workspace_state(runtime) == workspace_before,
                                    comparisons_preserve_rng=self.rng_state() == rng_before)
            workspace.undo()
            edit_active = False
            runtime._ensure_model()
            record["checks"].update(undo_restores_loaded_state=self.legacy.loaded_state(runtime) == source_state,
                                    overlay_empty_after_undo=not workspace.patch()["edits"])
            record["status"] = "completed"
        except BaseException as exc:
            record.update(status="failed", failure_phase=phase,
                          error={"type": type(exc).__name__, "message": str(exc)[:2048]})
            if getattr(exc, "partial_result", None) is not None:
                try:
                    record["partial_result"] = _partial_json(exc.partial_result)
                except (ValueError, TypeError, OverflowError, RecursionError):
                    record["partial_result"] = _partial_result({"schema": "nwl-runtime-partial-v1",
                        "observations": exc.partial_result}, phase, exc)
            cleanup = {"edit_cleanup_required": edit_active, "restoration_verified": None}
            try:
                if edit_active:
                    workspace.undo()
                    runtime._ensure_model()
                    cleanup["restoration_verified"] = (self.legacy.loaded_state(runtime) == source_state
                                                        and not workspace.patch()["edits"])
            except BaseException as cleanup_error:
                cleanup["error"] = {"type": type(cleanup_error).__name__, "message": str(cleanup_error)[:2048]}
            record["failure_cleanup"] = cleanup
            if "partial_result" in record:
                try:
                    self.write(output / "partial-result.json", record["partial_result"])
                except BaseException as publication_error:
                    record["partial_publication_error"] = {"type": type(publication_error).__name__,
                                                          "message": str(publication_error)[:2048]}
            raise
        finally:
            try:
                observed = self.legacy.source_assets(cache, key)
                record["checks"]["source_files_unchanged"] = [{k: v for k, v in asset.items() if k != "origin"} for asset in observed] == plan["assets"]
                record["checks"]["implementation_files_unchanged"] = self.contract.source_identity(self.ROOT) == plan["source_code_sha256"]
                if record["status"] == "completed":
                    self.contract.verify_record(record, self.ROOT)
            except BaseException as exc:
                record.update(status="failed", verification_error={"type": type(exc).__name__, "message": str(exc)})
            record["cost"] = {"elapsed_seconds": time.perf_counter() - started,
                              "process_peak_rss_bytes": self.legacy.arc.peak_rss_bytes()}
            try:
                self.write(output / "summary.json", record)
            finally:
                if workspace is not None:
                    workspace.close()
        if record["status"] != "completed":
            raise RuntimeError("Current-source verification failed; inspect the retained summary")
        print(json.dumps({"status": record["status"], "model": key, "seconds": record["cost"]["elapsed_seconds"]}), flush=True)

    def main(self):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--cache", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--model", choices=self.contract.MODELS, required=True)
        parser.add_argument("--download", action="store_true")
        parser.add_argument("--freeze-only", action="store_true")
        args = parser.parse_args()
        cache, output = args.cache.resolve(), args.output.resolve()
        if (cache.is_relative_to(self.ROOT) or output.is_relative_to(self.ROOT)
                or cache.is_relative_to(output) or output.is_relative_to(cache)):
            raise ValueError("Source, cache and new evidence directories must be separate")
        output.mkdir(parents=True, exist_ok=False)
        try:
            plan = self.make_plan(cache, args.model, args.download)
            self.write(output / "frozen-plan.json", plan)
            for name, expected in plan["source_code_sha256"].items():
                content = (self.ROOT / name).read_bytes()
                if self.contract.digest(content) != expected:
                    raise ValueError("Source changed during pre-forward archive")
                destination = output / "sources" / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as stream:
                    stream.write(content)
        except BaseException as exc:
            self.write(output / "preflight-failure.json", {"phase": "before_model_forward", "model_key": args.model,
                  "type": type(exc).__name__, "message": str(exc)[:2048], "restoration": "No model execution started"})
            raise
        print("Frozen current implementation and protocol before the first model forward.", flush=True)
        if args.freeze_only:
            return
        self.os.environ.update(NWL_DEVICE="cpu", NWL_MAX_RUNTIME_PARAMETERS="600000000", NWL_MEMORY_BUDGET_MB="4096",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        try:
            self.execute(cache, output, plan)
        except BaseException as exc:
            published = False
            try:
                summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                published = (isinstance(summary, dict) and summary.get("schema") == self.contract.SCHEMA
                             and summary.get("status") in {"completed", "failed"}
                             and summary.get("plan_sha256") == self.contract.digest(self.contract.canonical(plan)))
            except (OSError, ValueError):
                pass
            if not published:
                self.write(output / "execution-failure.json", {"model_key": args.model, "type": type(exc).__name__,
                      "message": str(exc)[:2048], "restoration": "No completed summary; inspect retained state and logs"})
            raise
