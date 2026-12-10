"""Version-configured engineering evidence validation with fixed shared metrics.

The v0.8 contract remains unchanged as the archived protocol implementation.
Later releases reuse its authored inputs and independent diagnostic helpers;
version, complete source inventory and release declaration stay explicit.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from v08_reference_contract import (
    INTEGRATION_CHECKS, MODELS, RESTORATION_CHECKS, _finite, canonical, dataset,
    dataset_payload, digest, legacy_contract, require, suite, verify_comparison,
    verify_paired_diagnostics, verify_prompt_manifest,
)


class RuntimeReferenceContract:
    """Bind one declared release to the same fixed engineering protocol."""

    def __init__(self, version, slug, declaration, script_files, *, attempt="runtime-reference-attempt01"):
        self.version = version
        self.schema = f"nwl-{slug}-runtime-reference-v1"
        self.plan_schema = f"nwl-{slug}-runtime-plan-v1"
        self.attempt = attempt
        self.declaration = declaration
        self.script_files = tuple(script_files)

    def source_identity(self, root):
        """Include every shipped implementation file and every executed driver."""
        root = Path(root)
        paths = {path.relative_to(root).as_posix() for path in (root / "neural_weight_lab").rglob("*")
                 if path.is_file() and path.suffix in {".py", ".js", ".css", ".html", ".svg"}}
        paths.update((*self.script_files, self.declaration, "pyproject.toml"))
        return {name: digest((root / name).read_bytes()) for name in sorted(paths)}

    def _verify_record(self, record, root):
        legacy = legacy_contract()
        require(record.get("schema") == self.schema and record.get("version") == self.version
                and record.get("status") == "completed" and record.get("attempt") == self.attempt
                and record.get("model_key") in MODELS, f"A completed v{self.version} model reference is required")
        model = record["model_key"]
        plan = record["plan"]
        require(record.get("plan_sha256") == digest(canonical(plan)), "Reference plan fingerprint differs")
        require(plan.get("schema") == self.plan_schema and plan.get("version") == self.version
                and plan.get("model_key") == model and plan.get("dataset") == dataset()
                and plan.get("suite") == suite(model)
                and plan.get("generation") == {"max_new_tokens": 8, "stop": [], "bootstrap_samples": 100, "seed": 1729},
                "Reference conditions differ from the fixed engineering protocol")
        expected_model = {key: legacy.MODELS[model][key] for key in ("repository", "revision", "license", "tensor")}
        expected_assets = [{"kind": "model", "name": name, "bytes": size, "sha256": value,
                            "url": f"https://huggingface.co/{expected_model['repository']}/resolve/{expected_model['revision']}/{name}"}
                           for name, (size, value) in legacy.MODELS[model]["files"].items()]
        require(plan.get("model") == expected_model and plan.get("assets") == expected_assets
                and plan.get("integration") == legacy.INTEGRATION and plan.get("environment") == legacy.ENVIRONMENT,
                "Frozen model assets, integration protocol or environment changed")
        declaration_root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
        require(plan.get("declaration") == json.loads((declaration_root / self.declaration).read_text(encoding="utf-8")),
                "Frozen declaration differs from its preserved source")
        if root is not None:
            require(plan.get("source_code_sha256") == self.source_identity(root), f"The v{self.version} reference predates the current implementation")
        require(set(record.get("checks", {})) == RESTORATION_CHECKS
                and all(value is True for value in record["checks"].values()), "Current reference restoration or source checks failed")
        check = record["execution_check"].get("execution_check") or {}
        require(check.get("status") == "passed" and check.get("revision") == 0 and check.get("finite_logits") is True
                and check.get("device") == "cpu" and check.get("compute_dtype") == "float32", "The finite execution check did not pass")
        integration = record["integration"]
        require(set(integration.get("checks", {})) == INTEGRATION_CHECKS
                and all(value is True for value in integration["checks"].values()), "The native pretrained integration checks failed")
        require(integration.get("device") == "cpu" and integration.get("dtype") == "torch.float32"
                and integration.get("loaded_state_before_sha256") == integration.get("loaded_state_after_sha256")
                and isinstance(integration.get("loaded_state_before_sha256"), str)
                and len(integration["loaded_state_before_sha256"]) == 64,
                "Integration loaded-state identity or runtime differs")
        sensitivity, edit, diagnostic_edit = integration["sensitivity"], integration["edit"], record["diagnostic_edit"]
        require(sensitivity.get("tensor") == expected_model["tensor"] and sensitivity.get("indices") == [0]
                and sensitivity.get("delta") == 0.02 and _finite(sensitivity.get("gradient")) and sensitivity["gradient"] != 0
                and _finite(sensitivity.get("original_value")) and _finite(sensitivity.get("new_value"))
                and sensitivity["original_value"] != sensitivity["new_value"], "The declared sensitivity/edit was not effective")
        for item, revision in ((edit, 1), (diagnostic_edit, 3)):
            require(item.get("tensor") == expected_model["tensor"] and item.get("indices") == [0]
                    and item.get("revision") == revision and item.get("changes") == 1 and item.get("edits") == 1
                    and item.get("requested_value") == sensitivity["original_value"] + 0.02
                    and item.get("effective_value") == sensitivity["new_value"], "The fixed dtype-rounded diagnostic edit changed")
        final = integration["workspace_final"]
        require(final.get("revision") == 2 and final["patch"].get("revision") == 2
                and final["patch"].get("edits") == [] and integration["undo"].get("revision") == 2,
                "Integration did not undo its initial edit")
        patch = copy.deepcopy(final["patch"])
        patch["revision"] = 3
        patch["edits"] = [{"tensor": expected_model["tensor"], "indices": [0],
                           "old": sensitivity["original_value"], "new": sensitivity["new_value"]}]
        require(patch.get("schema") == "neural-weight-lab.patch.v1", "Fixed patch schema differs")
        expected_weights = [{"name": name, "size": size, "sha256": value}
                            for name, (size, value) in legacy.MODELS[model]["files"].items() if name.endswith(".safetensors")]
        expected_weights.sort(key=lambda item: item["name"])
        require(patch.get("base") == {"files": expected_weights, "sha256": digest(canonical(expected_weights))},
                "Comparison checkpoint fingerprint differs from pinned source weights")
        verify_comparison(record["single_dataset"], plan["dataset"], model, patch)
        linked = record["linked_suite"]
        require(linked.get("schema") == "nwl-evaluation-suite-report-v2" and linked.get("status") == "completed"
                and len(linked.get("tasks", [])) == 2 and linked.get("revision") == 3
                and linked.get("initial_patch_sha256") == digest(canonical(patch))
                and linked.get("initial_active_edit_count") == 1 and linked.get("base_fingerprint") == patch["base"],
                "Both fixed linked tasks must complete with the same edit")
        require(linked.get("restoration", {}).get("restored") is True
                and linked["restoration"].get("workspace_unchanged") is True
                and all(linked["restoration"].get("rng", {}).get(key) is True for key in ("python", "numpy", "torch_cpu")),
                "Linked-suite restoration failed or is unavailable")
        frozen = linked["suite"]
        expected_tasks = {task["id"]: task for task in plan["suite"]["tasks"]}
        require(frozen.get("schema") == plan["suite"]["schema"] and frozen.get("name") == plan["suite"]["name"]
                and frozen.get("sampling") == plan["suite"]["sampling"], "Linked cases differ from the fixed protocol")
        suite_digest = digest(canonical({key: frozen[key] for key in ("schema", "name", "tasks", "sampling")}))
        require(frozen.get("suite_sha256") == suite_digest == linked.get("suite_sha256")
                and linked.get("sampling") == frozen["sampling"]
                and linked.get("sampling_sha256") == digest(canonical(frozen["sampling"])), "Linked-suite identity differs")
        require(len(frozen["tasks"]) == 2 and {task["id"] for task in frozen["tasks"]} == set(expected_tasks)
                and {task["id"] for task in linked["tasks"]} == set(expected_tasks), "Linked task identities differ")
        for task in frozen["tasks"]:
            expected = expected_tasks[task["id"]]
            require(all(task.get(key) == expected[key] for key in ("id", "name", "split", "max_new_tokens", "stop"))
                    and dataset_payload(task["dataset"]) == dataset_payload(expected["dataset"])
                    and task.get("prompt_format") == {"mode": expected["prompt_format"]["mode"], "system": "", "template_name": None, "enable_thinking": None},
                    "Frozen linked task conditions changed")
        all_before, all_after = [], []
        for task in linked["tasks"]:
            expected = expected_tasks[task["id"]]
            require(task.get("status") == "completed" and task.get("selected_examples") == 2, "A fixed task is incomplete")
            rendered = verify_prompt_manifest(task["prompt_manifest"], expected["dataset"], expected["prompt_format"]["mode"])
            verify_comparison(task["comparison"], expected["dataset"], model, patch, rendered)
            require(task["prompt_manifest"].get("effective_dataset_sha256") == task["comparison"].get("dataset_sha256"),
                    "Effective prompt and measured dataset identities differ")
            for condition, rows in (("baseline", all_before), ("current", all_after)):
                rows.extend({**row, "id": json.dumps([task["id"], row["id"]], ensure_ascii=False)}
                            for row in task["comparison"][condition]["examples"])
        verify_paired_diagnostics(linked["generation_diagnostics"], all_before, all_after)
        require(linked["generation_diagnostics"].get("task_count") == 2 and linked["generation_diagnostics"].get("case_count") == 2
                and linked["aggregate"].get("case_count") == 2 and linked["aggregate"].get("answer_observations") == 4
                and linked["aggregate"].get("sampling_unit") == "linked_case", "Linked case/answer accounting differs")
        return record

    def verify_record(self, record, root=None):
        try:
            return self._verify_record(record, root)
        except (KeyError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError("Incomplete or malformed runtime reference evidence") from exc
