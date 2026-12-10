"""Standard-library contract for v0.8 engineering evidence, not a benchmark."""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import importlib
import math
import json
from pathlib import Path
import sys
import unicodedata

VERSION = "0.8.0"
MODELS = ("gpt2", "smollm2", "qwen2.5")
SCHEMA = "nwl-v08-runtime-reference-v1"
ATTEMPT = "runtime-reference-attempt01"
DECLARATION = "docs/evidence/v0.8.0-runtime-predeclaration.json"
SCRIPT_FILES = (
    "scripts/v08_reference_contract.py", "scripts/validate_v08_reference.py",
    "scripts/validate_multimodel_reference.py", "scripts/validate_arc_reference.py",
    "scripts/validate_external_sae_reference.py",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def source_identity(root):
    """Bind all shipped implementation, including newly introduced modules."""
    root = Path(root)
    paths = {p.relative_to(root).as_posix() for p in (root / "neural_weight_lab").rglob("*")
             if p.is_file() and p.suffix in {".py", ".js", ".css", ".html", ".svg"}}
    paths.update((*SCRIPT_FILES, DECLARATION, "pyproject.toml"))
    return {name: digest((root / name).read_bytes()) for name in sorted(paths)}


def dataset():
    return {"name": "Fixed authored engineering continuations",
            "description": "Previously authored integration inputs; not independent capability data.",
            "examples": [
                {"id": "archivist", "prompt": "The archivist carefully placed the map inside the",
                 "target": " drawer.", "split": "holdout"},
                {"id": "motor", "prompt": "The electric motor stopped when the battery was",
                 "target": " empty.", "split": "holdout"},
            ]}


def suite(model):
    first = dataset()
    second = dataset()
    second["name"] = "Fixed instruction form"
    for row in second["examples"]:
        row["prompt"] = "Complete this sentence with a short phrase:\n" + row["prompt"]
    return {"schema": "nwl-evaluation-suite-v2", "name": "Authored linked engineering inputs",
            "tasks": [
                {"id": "raw", "name": "Raw continuation", "dataset": first, "split": "holdout",
                 "max_new_tokens": 8, "stop": [], "prompt_format": {"mode": "raw"}},
                {"id": "instruction", "name": "Fixed instruction", "dataset": second, "split": "holdout",
                 "max_new_tokens": 8, "stop": [],
                 "prompt_format": {"mode": "raw" if model == "gpt2" else "chat"}},
            ], "sampling": {"unit": "linked_case", "cases": [
                {"id": row["id"], "members": {"raw": row["id"], "instruction": row["id"]}}
                for row in first["examples"]]}}


INTEGRATION_CHECKS = {
    "temporary_analysis_restored", "loaded_values_and_flags_restored", "scores_exactly_restored",
    "overlay_empty_after_undo", "edit_and_undo_revision_sequence", "effective_edit_propagated",
    "finite_nonzero_gradient", "finite_generation_scores",
}
RESTORATION_CHECKS = {
    "source_files_unchanged", "implementation_files_unchanged", "comparisons_restore_loaded_state",
    "comparisons_preserve_workspace", "comparisons_preserve_rng", "undo_restores_loaded_state",
    "overlay_empty_after_undo",
}
EOS = {"gpt2": [50256], "smollm2": [2], "qwen2.5": [151643, 151645]}
METRICS = ("exact_match", "normalized_exact_match", "token_f1", "mean_target_logprob")
TOKEN_FINGERPRINT_SCHEME = "nwl-prompt-token-ids-v1"


def legacy_contract():
    """The frozen asset constants import only standard-library modules."""
    directory = str(Path(__file__).resolve().parent)
    sys.path.insert(0, directory)
    try:
        return importlib.import_module("validate_multimodel_reference")
    finally:
        sys.path.remove(directory)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _same_number(actual, expected):
    return _finite(actual) and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)


def dataset_payload(raw):
    """Canonical payload for the fixed fixtures, excluding derived metadata."""
    return {"schema": "nwl-evaluation-dataset-v1", "name": raw["name"],
            "description": raw.get("description", ""),
            "examples": [{**row, "answers": row.get("answers", [row["target"]]),
                          "group": row.get("group", "default")} for row in raw["examples"]]}


def _metric_values(row):
    text, references = row["completion"], row["answers"]
    require(isinstance(text, str) and isinstance(references, list) and references
            and all(isinstance(reference, str) for reference in references), "Raw answer strings are required")
    normalized = normalize(text)
    tokens = Counter(normalized.split())
    f1 = []
    for reference in references:
        expected = Counter(normalize(reference).split())
        total = sum(tokens.values()) + sum(expected.values())
        f1.append(2 * sum((tokens & expected).values()) / total if total else 1.0)
    return {"exact_match": float(text in references),
            "normalized_exact_match": float(any(normalized == normalize(reference) for reference in references)),
            "token_f1": max(f1)}


def diagnostic_counts(rows):
    """Recompute counters from retained strings and reasons, without app imports."""
    counts = dict.fromkeys(("eos", "stop_sequence", "length", "unknown"), 0)
    matches = {metric: dict.fromkeys(("observed_stop", "length_limit", "unknown"), 0)
               for metric in ("exact_match", "normalized_exact_match")}
    for row in rows:
        reason = row.get("stop_reason")
        reason = reason if isinstance(reason, str) and reason in counts else "unknown"
        counts[reason] += 1
        category = "observed_stop" if reason in ("eos", "stop_sequence") else "length_limit" if reason == "length" else "unknown"
        measured = _metric_values(row)
        require(all(_same_number(row["metrics"].get(key), value) for key, value in measured.items()),
                "Answer metrics disagree with the retained raw strings")
        for metric in matches:
            matches[metric][category] += int(measured[metric] == 1)
    return {"examples": len(rows), "stop_reasons": counts,
            "observed_stop_count": counts["eos"] + counts["stop_sequence"],
            "length_limit_count": counts["length"], "unknown_stop_count": counts["unknown"],
            "matching_answers": matches}


def verify_diagnostics(condition):
    expected = diagnostic_counts(condition["examples"])
    observed = condition["generation_diagnostics"]
    require(observed.get("schema") == "nwl-generation-diagnostics-v1"
            and all(observed.get(key) == value for key, value in expected.items()),
            "Generation diagnostic counters disagree with retained raw observations")
    return expected


def verify_paired_diagnostics(observed, before, after):
    require(len({row["id"] for row in before}) == len(before)
            and len({row["id"] for row in after}) == len(after), "Paired diagnostic IDs must be unique")
    old, new = ({row["id"]: row for row in rows} for rows in (before, after))
    require(set(old) == set(new), "Paired diagnostic IDs differ")
    reasons = ("eos", "stop_sequence", "length", "unknown")
    transitions = {a: dict.fromkeys(reasons, 0) for a in reasons}
    changed = normalized_changed = score_up_match_down = 0
    for identity, row in old.items():
        current = new[identity]
        a, b = (value.get("stop_reason") for value in (row, current))
        a, b = (value if isinstance(value, str) and value in reasons else "unknown" for value in (a, b))
        transitions[a][b] += 1
        changed += row["completion"] != current["completion"]
        normalized_changed += normalize(row["completion"]) != normalize(current["completion"])
        score_up_match_down += (current["metrics"]["mean_target_logprob"] > row["metrics"]["mean_target_logprob"]
                                and row["metrics"]["normalized_exact_match"] == 1
                                and current["metrics"]["normalized_exact_match"] == 0)
    expected = {"answer_pairs": len(old), "stop_reason_transitions": transitions,
                "observed_stop_to_length_limit": transitions["eos"]["length"] + transitions["stop_sequence"]["length"],
                "length_limit_to_observed_stop": transitions["length"]["eos"] + transitions["length"]["stop_sequence"],
                "unknown_stop_pairs": sum(value for a, row in transitions.items() for b, value in row.items()
                                          if a == "unknown" or b == "unknown"),
                "changed_returned_strings": changed, "changed_normalized_strings": normalized_changed,
                "unknown_completion_pairs": 0, "target_score_up_match_down": score_up_match_down}
    require(observed.get("schema") == "nwl-paired-generation-diagnostics-v1"
            and all(observed.get(key) == value for key, value in expected.items()),
            "Paired generation diagnostics disagree with raw observations")
    for side, rows in (("baseline", before), ("current", after)):
        verify_diagnostics({"examples": rows, "generation_diagnostics": observed[side]})


def verify_comparison(report, raw, model, patch, rendered=None):
    payload = dataset_payload(raw)
    if rendered is not None:
        for row in payload["examples"]:
            row["prompt"] = rendered[row["id"]]
    require(report.get("schema") == "nwl-evaluation-report-v1"
            and report.get("dataset_sha256") == digest(canonical(payload))
            and report.get("split") == "holdout", "Compared dataset differs from the fixed inputs")
    require(report.get("revision") == 3 and report.get("active_edit_count") == 1
            and report.get("active_patch_sha256") == digest(canonical(patch))
            and report.get("base_fingerprint") == patch["base"], "Comparison used a different edit or source state")
    protocol = report["protocol"]
    expected = {"decoding": "greedy", "max_new_tokens": 8, "stop": [], "eos_token_ids": EOS[model],
                "bootstrap_samples": 100, "bootstrap_seed": 1729, "bootstrap_confidence": 0.95}
    require(all(protocol.get(key) == value for key, value in expected.items()), "Compared generation protocol changed")
    require(report["runtime"].get("backend") == "transformers" and report["runtime"].get("device") == "cpu"
            and report["runtime"].get("compute_dtype") == "float32", "Comparison runtime differs from the fixed CPU protocol")
    expected_rows = {row["id"]: row for row in payload["examples"]}
    for side in ("baseline", "current"):
        condition = report[side]
        rows = condition["examples"]
        require(len(rows) == 2 and {row["id"] for row in rows} == set(expected_rows), "Fixed example IDs were changed or dropped")
        for row in rows:
            require(all(row.get(key) == value for key, value in expected_rows[row["id"]].items()),
                    "Compared prompts, references or split differ from the fixed inputs")
            require(row.get("stop_reason") in {"eos", "length"} and row.get("matched_stop") is None
                    and type(row.get("generated_tokens")) is int and 1 <= row["generated_tokens"] <= 8
                    and (row["stop_reason"] != "length" or row["generated_tokens"] == 8)
                    and type(row.get("target_tokens")) is int and row["target_tokens"] > 0,
                    "Generation termination or token accounting violates the fixed protocol")
            require(_finite(row["metrics"].get("mean_target_logprob")), "Target likelihood must remain finite")
        verify_diagnostics(condition)
        require(condition["aggregate"].get("examples") == 2, "Condition example count differs")
        for metric in METRICS:
            mean = math.fsum(row["metrics"][metric] / len(rows) for row in rows)
            require(_same_number(condition["aggregate"].get(metric), mean), "Condition metric aggregate differs from raw rows")
        cost = condition["cost"]
        require(cost.get("generated_tokens") == sum(row["generated_tokens"] for row in rows)
                and cost.get("target_tokens") == sum(row["target_tokens"] for row in rows)
                and cost.get("model_forward_calls") == sum(row["generated_tokens"] + 1 for row in rows),
                "Condition cost accounting differs from raw rows")
    before = {row["id"]: row for row in report["baseline"]["examples"]}
    after = {row["id"]: row for row in report["current"]["examples"]}
    for metric in METRICS:
        delta = math.fsum((after[key]["metrics"][metric] - row["metrics"][metric]) / 2 for key, row in before.items())
        require(_same_number(report["difference"]["aggregate"].get(metric), delta), "Paired metric difference differs from raw rows")
    verify_paired_diagnostics(report["difference"]["generation_diagnostics"],
                              report["baseline"]["examples"], report["current"]["examples"])


def verify_prompt_manifest(manifest, raw, mode):
    require(manifest.get("schema") == "nwl-prompt-manifest-v1" and manifest.get("rendered_prompts_frozen") is True
            and manifest.get("model_forward_calls") == 0 and manifest.get("revision") == 3,
            "Prompt formatting was not frozen before scoring")
    expected_format = {"mode": mode, "system": "", "template_name": None, "enable_thinking": None}
    require(manifest.get("prompt_format") == expected_format
            and manifest.get("source_dataset_sha256") == digest(canonical(dataset_payload(raw))),
            "Prompt format or original input identity changed")
    require(manifest.get("manifest_sha256") == digest(canonical({key: value for key, value in manifest.items()
                                                               if key != "manifest_sha256"})), "Prompt manifest fingerprint differs")
    require(manifest.get("tokenization", {}).get("native_tokenization_parity") is (mode == "chat"),
            "Native prompt/token parity was not recorded")
    require(manifest.get("prompt_fingerprint_scheme") == TOKEN_FINGERPRINT_SCHEME,
            "Prompt token fingerprint scheme differs")
    expected = {row["id"]: row for row in raw["examples"]}
    rows = manifest["examples"]
    require(len(rows) == 2 and {row["id"] for row in rows} == set(expected), "Prompt manifest example IDs differ")
    rendered = {}
    for row in rows:
        original = expected[row["id"]]["prompt"]
        text, ids = row["rendered_prompt"], row["input_ids"]
        require(isinstance(text, str) and isinstance(ids, list) and ids
                and all(type(value) is int and value >= 0 for value in ids), "Rendered prompt and tokens are required")
        require(row.get("original_prompt_sha256") == digest(original.encode("utf-8"))
                and row.get("rendered_prompt_sha256") == digest(text.encode("utf-8"))
                and row.get("prompt_token_sha256") == digest(canonical({"scheme": TOKEN_FINGERPRINT_SCHEME,
                                                                         "input_ids": ids}))
                and row.get("input_tokens") == len(ids), "Rendered prompt/token identity differs")
        require(text == original if mode == "raw" else original in text, "Rendered prompt lost or changed its authored input")
        rendered[row["id"]] = text
    return rendered


def _verify_record(record, root):
    legacy = legacy_contract()
    require(record.get("schema") == SCHEMA and record.get("version") == VERSION
            and record.get("status") == "completed" and record.get("attempt") == ATTEMPT
            and record.get("model_key") in MODELS, "A completed v0.8 model reference is required")
    model = record["model_key"]
    plan = record["plan"]
    require(record.get("plan_sha256") == digest(canonical(plan)), "Reference plan fingerprint differs")
    require(plan.get("schema") == "nwl-v08-runtime-plan-v1" and plan.get("version") == VERSION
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
    require(plan.get("declaration") == json.loads((declaration_root / DECLARATION).read_text(encoding="utf-8")),
            "Frozen declaration differs from its preserved source")
    if root is not None:
        require(plan.get("source_code_sha256") == source_identity(root), "The v0.8 reference predates the current implementation")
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


def verify_record(record, root=None):
    try:
        return _verify_record(record, root)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Incomplete or malformed v0.8 reference evidence") from exc
