#!/usr/bin/env python3
"""Freeze and measure two public generated-answer tasks and fixed edit controls.

Freeze both models' exact inputs before any forward pass. Execute each model in
a separate process. Licensed raw inputs and full completions remain outside the
repository; publish the redacted numerical summary and immutable source IDs.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import validate_arc_reference as arc
import validate_multimodel_reference as reference

ROOT = Path(__file__).resolve().parents[1]
PREDECLARATION = "docs/evidence/v0.6.0-scientific-predeclaration.json"
PREDECLARATION_SHA256 = "32836e29dcfebe4c3e971e01829775442cfd7e6a37d72757600ac8f8e49dd085"
BOOLQ_REPO = "google/boolq"
BOOLQ_REVISION = "35b264d03638db9f4ce671b711558bf7ff0f80d5"
BOOLQ_FILES = {
    "train": (3685146, "4f028e992c0bd4df30b9f056f4946b64f5c23028034ff0ed5ea467d8538cc623"),
    "validation": (1257630, "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8"),
}
MODEL_KEYS = ("smollm2", "qwen2.5")
PROMPT_FORMAT = {"mode": "chat", "system": "", "template_name": None, "enable_thinking": None}
CONDITIONS = ("accepted_policy_or_baseline", "norm_matched_sign_control", "half_displacement_control")
PRIOR_RECORDS = (*reference.PRIOR_RECORDS, "docs/evidence/v0.5.0-qwen-arc-summary.json")
CODE_FILES = tuple(sorted(set((*reference.CODE_FILES,
    "neural_weight_lab/__init__.py", "neural_weight_lab/prompting.py",
    "neural_weight_lab/evaluation_suites.py", "neural_weight_lab/jobs.py",
    "scripts/validate_generation_suite_reference.py", "pyproject.toml"))))


def code_identity():
    return {name: arc.digest(ROOT / name) for name in CODE_FILES}


def source_assets(cache, download=False):
    assets = {}
    for key in MODEL_KEYS:
        for asset in reference.source_assets(cache, key, download, editing=True):
            asset = {name: value for name, value in asset.items() if name != "origin"}
            assets[asset["url"]] = asset
    directory = cache / "boolq"
    if directory.is_symlink():
        raise ValueError("The BoolQ cache must not be a symbolic link")
    expected = {f"{split}-00000-of-00001.parquet" for split in BOOLQ_FILES}
    if directory.exists() and {path.name for path in directory.iterdir()} - expected:
        raise ValueError("Unexpected BoolQ cache files")
    for split, (size, digest) in BOOLQ_FILES.items():
        name = f"{split}-00000-of-00001.parquet"
        url = f"https://huggingface.co/datasets/{BOOLQ_REPO}/resolve/{BOOLQ_REVISION}/data/{name}"
        arc.obtain(directory / name, url, size, digest, download)
        assets[url] = {"kind": "dataset", "name": "boolq/" + name, "bytes": size, "sha256": digest, "url": url}
    return [assets[key] for key in sorted(assets)]


def prior_ids():
    identifiers = reference.known_prior_ids()
    previous = json.loads((ROOT / PRIOR_RECORDS[-1]).read_text(encoding="utf-8"))
    if previous["status"] != "completed":
        raise ValueError("The previous ARC observation record must be completed")
    identifiers.update(value for group in previous["protocol"]["selection"]["selected_ids"].values() for value in group)
    return identifiers


def convert_arc(row):
    labels, texts = row["choices"]["label"], row["choices"]["text"]
    answer = row["answerKey"]
    if (not isinstance(answer, str) or answer not in labels or len(set(labels)) != len(labels)
            or len(labels) != len(texts) or not 2 <= len(labels) <= 8):
        raise ValueError("Invalid original ARC labels or answer")
    prompt = ("Answer the question by choosing one option. Reply with only the option label.\n\nQuestion: "
              + row["question"] + "\n" + "\n".join(f"{label}: {text}" for label, text in zip(labels, texts))
              + "\nAnswer:")
    return {"id": row["id"], "prompt": prompt, "target": answer,
            "answers": [answer, answer + ".", "(" + answer + ")"],
            "original_input": row["question"], "group": "ARC-Easy", "split": "holdout"}


def convert_boolq(row, split, index):
    if type(row["answer"]) is not bool:
        raise ValueError("BoolQ answer must be a boolean")
    target = "yes" if row["answer"] else "no"
    return {"id": f"boolq:{split}:{index:05d}",
            "prompt": "Read the passage and answer the question with only yes or no.\n\nPassage: "
                      + row["passage"] + "\n\nQuestion: " + row["question"] + "\n\nAnswer:",
            "target": target, "answers": [target, target + "."],
            "original_input": row["passage"] + "\n" + row["question"], "group": "BoolQ", "split": "holdout"}


def native_input(tokenizer, prompt):
    messages = [{"role": "user", "content": prompt}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    native = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True)
    if ids != native:
        raise ValueError("Native rendering does not reproduce the exact executable token sequence")
    return {"rendered_prompt": rendered, "input_ids": ids,
            "input_token_sha256": arc.json_digest(ids), "rendered_prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest()}


def select_rows(task, split, rows, count, tokenizers, excluded):
    eligible, formats = [], {}
    excluded_count = length_count = 0
    for row in rows:
        if row["id"] in excluded:
            excluded_count += 1
            continue
        rendered = {key: native_input(tokenizer, row["prompt"]) for key, tokenizer in tokenizers.items()}
        if any(len(value["rendered_prompt"]) > 8192 or len(value["input_ids"]) + 8 > 512 for value in rendered.values()):
            length_count += 1
            continue
        eligible.append(row)
        formats[row["id"]] = rendered
    eligible.sort(key=lambda row: (hashlib.sha256(f"6059:{task}:{split}:{row['id']}".encode()).hexdigest(), row["id"]))
    if len(eligible) < count:
        raise ValueError("Too few eligible inputs for the frozen count")
    selected = eligible[:count]
    return selected, {row["id"]: formats[row["id"]] for row in selected}, {
        "source": len(rows), "excluded_prior_ids": excluded_count, "excluded_context_length": length_count,
        "eligible": len(eligible), "selected": count, "selected_ids": [row["id"] for row in selected]}


def public_row(row):
    return {key: value for key, value in row.items() if key != "original_input"}


def build_protocol(cache):
    import pyarrow.parquet as parquet
    from transformers import AutoTokenizer
    from neural_weight_lab.campaigns import validate_campaign
    from neural_weight_lab.evaluation import normalized_text, parse_dataset
    from neural_weight_lab.evaluation_suites import parse_suite

    tokenizers = {key: AutoTokenizer.from_pretrained(cache / reference.MODELS[key]["directory"],
                  local_files_only=True, trust_remote_code=False) for key in MODEL_KEYS}
    prior, source, selected, frozen_inputs, populations = prior_ids(), {}, {}, {}, {}
    for split in ("train", "validation", "test"):
        raw = parquet.read_table(cache / "ai2_arc" / "ARC-Easy" / f"{split}-00000-of-00001.parquet").to_pylist()
        source["arc:" + split] = [convert_arc(row) for row in raw]
    for split in BOOLQ_FILES:
        raw = parquet.read_table(cache / "boolq" / f"{split}-00000-of-00001.parquet").to_pylist()
        source["boolq:" + split] = [convert_boolq(row, split, index) for index, row in enumerate(raw)]
    for task, split, count in (("arc", "train", 12), ("arc", "validation", 4), ("arc", "test", 16),
                               ("boolq", "train", 8), ("boolq", "validation", 16)):
        label = task + ":" + split
        rows, inputs, population = select_rows(task, split, source[label], count, tokenizers, prior if task == "arc" else set())
        selected[label], populations[label] = rows, population
        frozen_inputs.update(inputs)
    all_rows = [row for rows in selected.values() for row in rows]
    normalized = [normalized_text(row["original_input"]) for row in all_rows]
    historical = {normalized_text(row["original_input"]) for key, rows in source.items()
                  if key.startswith("arc:") for row in rows if row["id"] in prior}
    if len(set(normalized)) != len(normalized) or set(normalized).intersection(historical):
        raise ValueError("Selected original input repeats a current or historical input; no replacement allowed")
    for model in MODEL_KEYS:
        contexts = [tuple(frozen_inputs[row["id"]][model]["input_ids"]) for row in all_rows]
        if len(set(contexts)) != len(contexts):
            raise ValueError("Campaign and final-test rendered token contexts are not disjoint")
    train, bool_train = selected["arc:train"], selected["boolq:train"]
    roles = {"step-1-target": train[:2], "step-1-gate": train[2:4], "step-2-target": train[4:6],
             "step-2-gate": train[6:8], "preserve": train[8:] + bool_train[:4],
             "final-audit": selected["arc:validation"] + bool_train[4:]}
    models = {}
    for key in MODEL_KEYS:
        def examples(role):
            return [{"prompt": frozen_inputs[row["id"]][key]["rendered_prompt"], "target": row["target"],
                     "group": row["group"]} for row in roles[role]]

        campaign = {"schema": "nwl-edit-campaign-v1", "name": "Frozen ARC editing with ARC and BoolQ preservation",
                    "preserve_examples": examples("preserve"), "audit_examples": examples("final-audit"),
                    "protect_previous_targets": True, "max_cumulative_preserve_drop": 0.01,
                    "max_previous_target_drop": 0.01, "max_audit_drop": 0.01, "steps": []}
        for number in (1, 2):
            campaign["steps"].append({"id": f"step-{number}", "tensor": "model.norm.weight",
                "target_examples": examples(f"step-{number}-target"), "holdout_examples": examples(f"step-{number}-gate"),
                "step_size": 0.05, "max_parameters": 64, "max_backtracks": 4, "min_target_gain": 0.0,
                "max_preserve_drop": 0.01, "max_holdout_drop": 0.01})
        tasks = [{"id": identity, "name": name, "dataset": {"name": name,
                  "examples": [public_row(row) for row in rows]}, "prompt_format": PROMPT_FORMAT,
                  "split": "holdout", "max_new_tokens": 8, "stop": []}
                 for identity, name, rows in (("arc_generated_label", "ARC-Easy generated labels", selected["arc:test"]),
                    ("boolq_generated_yes_no", "BoolQ generated yes/no", selected["boolq:validation"]))]
        models[key] = {"model": {field: reference.MODELS[key][field] for field in ("repository", "revision", "license")},
            "campaign": validate_campaign(campaign), "suite": parse_suite({"name": "Two fixed generated-answer tasks", "tasks": tasks}),
            "all_inputs": parse_dataset({"name": "All fixed campaign and test inputs", "examples": [public_row(row) for row in all_rows]}),
            "native_inputs": {row["id"]: frozen_inputs[row["id"]][key] for row in all_rows}}
    return {"models": models, "selection": {"seed": 6059, "populations": populations,
        "selected_role_ids": {role: [row["id"] for row in rows] for role, rows in roles.items()},
        "excluded_prior_ids": sorted(prior), "prior_records_sha256": {name: arc.digest(ROOT / name) for name in PRIOR_RECORDS},
        "prior_original_input_overlap": 0, "current_original_input_overlap": 0,
        "campaign_test_rendered_token_overlap": {key: 0 for key in MODEL_KEYS}},
        "condition_order": list(CONDITIONS), "retuning_allowed": False, "winner_selection_allowed": False}


def archive_sources(output, identities):
    for name, digest in identities.items():
        content = (ROOT / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Source changed while archiving pre-inference bytes")
        path = output / "executed-source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
    arc.write_json(output / "executed-source-manifest.json", identities)


def half_control(changes, quantize):
    control = []
    for change in changes:
        value = quantize(change["tensor"], change["old_value"] + 0.5 * (change["new_value"] - change["old_value"]))
        if value != change["old_value"]:
            control.append({**change, "new_value": value})
    return control, {"requested_fraction": 0.5, "coordinates": len(control),
        "identical_to_policy": control == changes, "is_zero": not control, "norm_matched": False,
        "effective_l2": math.sqrt(math.fsum((row["new_value"] - row["old_value"]) ** 2 for row in control))}


def redact(value):
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, dict):
        hidden = {"prompt", "rendered_prompt", "original_input", "target", "answers", "completion", "input_ids",
                  "changes", "candidate_changes", "plan", "native_inputs", "all_inputs", "campaign", "suite"}
        result = {key: redact(item) for key, item in value.items() if key not in hidden}
        hashes = {key: arc.json_digest(value[key]) for key in
                  ("prompt", "rendered_prompt", "target", "answers", "completion", "input_ids") if key in value}
        if hashes:
            # Existing manifest hashes have their own declared schemes. Never
            # overwrite them with a hash of a differently serialized value.
            result["redacted_values_sha256"] = {"scheme": "sha256-canonical-json-v1", "fields": hashes}
        if "completion" in value:
            result["completion_characters"] = len(value["completion"])
        return result
    return value


def retained_attempt(output):
    """Collect already observed artifacts after failure, never rerun a model."""
    result = {"status": "failed", "aggregate": None, "conditions": {}, "artifact_errors": {},
              "winner_selected": False, "final_edit_applied": None,
              "warning": "Incomplete reference attempt. Retained completed conditions are not an aggregate or fresh holdout."}
    paths = [("campaign_result", "campaign-result.json"), ("fixed_candidates", "fixed-candidates.json")]
    paths.extend((name, name + suffix) for name in CONDITIONS for suffix in (".json", "-partial.json"))
    for key, name in paths:
        path = output / name
        if not path.exists():
            continue
        try:
            # Public study artifacts are bounded; reject corrupt or growing
            # files while preserving every other available condition.
            with path.open("rb") as stream:
                content = stream.read(16 * 1024 * 1024 + 1)
            if len(content) > 16 * 1024 * 1024:
                raise ValueError("Saved artifact exceeds the retention budget")
            value = json.loads(content)
            json.dumps(value, allow_nan=False)
            if key in CONDITIONS:
                result["conditions"][key] = value
            else:
                result[key] = value
        except (OSError, ValueError, RecursionError) as exc:
            result["artifact_errors"][name] = str(exc)[:1024]
    return result


def execute(runtime, protocol, output):
    from neural_weight_lab.campaigns import run_campaign
    from neural_weight_lab.evaluation_suites import compare_suite
    from neural_weight_lab.prompting import prepare_prompt_dataset

    runtime._ensure_model()
    initial, workspace_initial = reference.loaded_state(runtime), reference.workspace_state(runtime)
    effective, manifest = prepare_prompt_dataset(runtime, protocol["all_inputs"], PROMPT_FORMAT)
    for row, actual in zip(effective["examples"], manifest["examples"]):
        frozen = protocol["native_inputs"][row["id"]]
        if row["prompt"] != frozen["rendered_prompt"] or actual["input_ids"] != frozen["input_ids"]:
            raise AssertionError("Product formatting differs from frozen pre-inference native inputs")
    arc.write_json(output / "prompt-manifest.json", manifest)
    campaign = run_campaign(runtime, protocol["campaign"])
    if reference.loaded_state(runtime) != initial or reference.workspace_state(runtime) != workspace_initial:
        raise AssertionError("Campaign did not restore complete loaded and workspace state")
    arc.write_json(output / "campaign-result.json", campaign)
    policy = campaign["changes"] if campaign["accepted"] else []
    sign, sign_info = reference.sign_control(policy, runtime._quantized, 6421)
    half, half_info = half_control(policy, runtime._quantized)
    candidates = dict(zip(CONDITIONS, (policy, sign, half)))
    arc.write_json(output / "fixed-candidates.json", {"changes": candidates, "sign": sign_info, "half": half_info})
    reports, baseline_identity = {}, None
    for name, changes in candidates.items():
        print(f"Measuring fixed condition: {name}", flush=True)
        transaction = runtime.workspace.apply_changes(changes, runtime.revision, "Apply frozen reference condition")
        try:
            report = compare_suite(runtime, protocol["suite"], bootstrap_samples=1000, seed=1729)
            arc.write_json(output / (name + ".json"), report)
            # Exclude timings; exact inputs, answers, token counts and scores
            # must match between repeated source-baseline executions.
            baseline = [task["comparison"]["baseline"]["examples"] for task in report["tasks"]]
            identity = arc.json_digest(baseline)
            if baseline_identity is not None and baseline_identity != identity:
                raise AssertionError("Repeated source baseline changed across fixed conditions")
            baseline_identity = identity
            reports[name] = report
        except BaseException as exc:
            partial = getattr(exc, "partial_result", None)
            if partial is not None:
                arc.write_json(output / (name + "-partial.json"), partial)
            raise
        finally:
            if transaction["changes"]:
                runtime.workspace.undo()
            runtime._ensure_model()
        if runtime.workspace.patch()["edits"] or reference.loaded_state(runtime) != initial:
            raise AssertionError("Reference condition did not restore original loaded weights and state")
    final = reference.loaded_state(runtime)
    return {"campaign_result": campaign, "control_diagnostics": {"sign": sign_info, "half": half_info},
        "conditions": reports, "baseline_examples_sha256": baseline_identity,
        "prompt_manifest_sha256": manifest["manifest_sha256"],
        "restoration": {"all_loaded_weights_flags_gradients_hooks_restored": initial == final,
            "workspace_overlay_restored": runtime.workspace.patch()["edits"] == [],
            "final_workspace_revision": runtime.revision,
            "history_scope": "Explicit condition application and undo advance revision/history; each suite separately verifies its initial overlay and history are preserved."},
        "loaded_state_before_sha256": initial["weights_sha256"], "loaded_state_after_sha256": final["weights_sha256"],
        "winner_selected": False, "final_edit_applied": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--execute-model", choices=MODEL_KEYS)
    args = parser.parse_args()
    cache, output = args.cache.resolve(), args.output.resolve()
    if cache.is_relative_to(ROOT) or output.is_relative_to(ROOT) or output.is_relative_to(cache) or cache.is_relative_to(output):
        raise ValueError("Cache and raw evidence must be outside the repository and separate from each other")
    if arc.digest(ROOT / PREDECLARATION) != PREDECLARATION_SHA256:
        raise ValueError("Scientific predeclaration differs from its original pinned bytes")
    assets = source_assets(cache, args.download)
    os.environ.update(NWL_DEVICE="cpu", NWL_MAX_RUNTIME_PARAMETERS="600000000", NWL_MEMORY_BUDGET_MB="4096",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    packages = {name: metadata.version(name) for name in ("torch", "transformers", "tokenizers", "safetensors", "numpy", "pyarrow")}
    if args.freeze_only:
        output.mkdir(parents=True, exist_ok=False)
        identities = code_identity()
        archive_sources(output, identities)
        plan = {"schema": "nwl-generation-suite-reference-plan-v1", "scientific_predeclaration_sha256": PREDECLARATION_SHA256,
            "source_code_sha256": identities, "assets": assets, "packages": packages, "python": platform.python_version(),
            "environment": reference.ENVIRONMENT, "protocol": build_protocol(cache)}
        if code_identity() != identities:
            raise ValueError("Implementation changed during preparation; no inference allowed")
        arc.write_json(output / "frozen-plan.json", plan)
        print(json.dumps({"status": "frozen", "protocol_sha256": arc.json_digest(plan),
            "selection": plan["protocol"]["selection"], "public_model_forward_passes": 0}), flush=True)
        return
    plan = json.loads((output / "frozen-plan.json").read_text(encoding="utf-8"))
    if (plan["source_code_sha256"] != code_identity() or plan["assets"] != assets or plan["packages"] != packages
            or plan["python"] != platform.python_version() or plan["scientific_predeclaration_sha256"] != PREDECLARATION_SHA256):
        raise ValueError("Frozen implementation, sources or environment changed; create a separately disclosed attempt")
    for name, digest in plan["source_code_sha256"].items():
        if arc.digest(output / "executed-source" / name) != digest:
            raise ValueError("Archived executed source differs from the frozen identity")
    destination = output / args.execute_model
    destination.mkdir(exist_ok=False)
    arc.write_json(destination / "execution-started.json", {"protocol_sha256": arc.json_digest(plan)})
    import torch
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1729)
    workspace = TensorWorkspace(cache / reference.MODELS[args.execute_model]["directory"])
    runtime, raw, error = ResearchRuntime(workspace), None, None
    started = time.perf_counter()
    try:
        raw = execute(runtime, plan["protocol"]["models"][args.execute_model], destination)
        arc.write_json(destination / "raw-result.json", raw)
    except BaseException as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        arc.write_json(destination / "failure.json", error)
        raw = retained_attempt(destination)
        arc.write_json(destination / "partial-result.json", raw)
        raise
    finally:
        try:
            source_unchanged = source_assets(cache) == assets
            code_unchanged = code_identity() == plan["source_code_sha256"]
        except Exception as exc:
            source_unchanged = code_unchanged = False
            error = error or {"type": type(exc).__name__, "message": str(exc)}
        summary = {"schema": "nwl-generation-suite-reference-summary-v1",
            "status": "completed" if error is None and source_unchanged and code_unchanged else "failed",
            "model": plan["protocol"]["models"][args.execute_model]["model"],
            "protocol_sha256": arc.json_digest(plan), "scientific_predeclaration_sha256": PREDECLARATION_SHA256,
            "source_code_sha256": plan["source_code_sha256"], "assets": assets, "packages": packages,
            "python": platform.python_version(), "environment": plan["environment"],
            "selection": plan["protocol"]["selection"], "result": redact(raw), "error": error,
            "source_files_unchanged": source_unchanged, "implementation_files_unchanged": code_unchanged,
            "cost": {"elapsed_seconds": time.perf_counter() - started, "process_peak_rss_bytes": arc.peak_rss_bytes()},
            "external_pretraining_overlap": None,
            "raw_result_sha256": arc.digest(destination / "raw-result.json") if (destination / "raw-result.json").is_file() else None,
            "partial_result_sha256": arc.digest(destination / "partial-result.json") if (destination / "partial-result.json").is_file() else None,
            "scope": "Two fixed short-output tasks, one fixed campaign and two related controls per model. Small conditional paired-question intervals; no task/model population or general ability guarantee.",
            "attribution": {"ARC": "Clark et al. (2018), CC-BY-SA-4.0", "BoolQ": "Clark et al. (2019), CC-BY-SA-3.0",
                            "raw_data_redistributed": False, "public_evidence": "Source IDs, hashes, metrics and control diagnostics"}}
        arc.write_json(destination / "summary.json", summary)
        workspace.close()
    if summary["status"] != "completed":
        raise AssertionError("Reference measurement did not complete with unchanged source identities")
    print(json.dumps({"status": "completed", "model": args.execute_model, "cost": summary["cost"],
        "accuracy": {name: report["aggregate"] for name, report in raw["conditions"].items()}}), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
