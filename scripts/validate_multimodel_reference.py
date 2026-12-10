#!/usr/bin/env python3
"""Run frozen, offline pretrained-model integration and Qwen editing protocols.

Each invocation loads one model. Use separate invocations to release all model
memory between conditions. Raw plans/results containing ARC text remain outside
the repository; only the redacted summary is intended for publication.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import copy
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

import validate_arc_reference as arc
import validate_external_sae_reference as gpt2

ROOT = Path(__file__).resolve().parents[1]
QWEN_REPOSITORY = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
QWEN_FILES = {
    "LICENSE": (11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
    "config.json": (659, "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"),
    "generation_config.json": (242, "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6"),
    "merges.txt": (1671839, "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
    "model.safetensors": (988097824, "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"),
    "tokenizer.json": (7031645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
    "tokenizer_config.json": (7305, "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"),
    "vocab.json": (2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
}
MODELS = {
    "gpt2": {"directory": "gpt2", "repository": gpt2.MODEL_REPOSITORY, "revision": gpt2.MODEL_REVISION,
             "license": "MIT", "files": gpt2.MODEL_FILES, "tensor": "ln_f.weight"},
    "smollm2": {"directory": "SmolLM2-135M-Instruct", "repository": arc.MODEL_REPO,
                "revision": arc.MODEL_REVISION, "license": "Apache-2.0", "files": arc.MODEL_FILES,
                "tensor": "model.norm.weight"},
    "qwen2.5": {"directory": "Qwen2.5-0.5B-Instruct", "repository": QWEN_REPOSITORY,
                "revision": QWEN_REVISION, "license": "Apache-2.0", "files": QWEN_FILES,
                "tensor": "model.norm.weight"},
}
EXAMPLES = [
    {"prompt": "The archivist carefully placed the map inside the", "target": " drawer."},
    {"prompt": "The electric motor stopped when the battery was", "target": " empty."},
]
INTEGRATION = {
    "examples": EXAMPLES, "coordinate": [0], "requested_delta": 0.02,
    "completion_prompt": "The small observatory opened its doors at", "max_new_tokens": 16,
    "chat_user_prompt": "Name one material that can be recycled. Answer with one word.",
    "chat_system_prompt": "You are a helpful assistant.",
    "scope": "Authored engineering fixtures; not an ability benchmark or verified pretraining holdout",
}
ENVIRONMENT = {"device": "cpu", "compute_dtype": "float32", "intra_op_threads": 2, "inter_op_threads": 2,
               "runtime_parameter_limit": 600000000, "known_buffer_budget_mib": 4096,
               "torch_seed": 1729, "deterministic_algorithms": True}
PRIOR_RECORDS = ("docs/evidence/v0.3.0-arc-summary.json", "docs/evidence/v0.4.0-replication-summary.json")
PREDECLARATION = "docs/evidence/v0.5.0-scientific-predeclaration.json"
PREDECLARATION_SHA256 = "c1f4655687be409243af7325046b8c6c9cba10670e08055671c048d7f85ec47d"
CODE_FILES = (
    "neural_weight_lab/runtime.py", "neural_weight_lab/tensors.py", "neural_weight_lab/compatibility.py",
    "neural_weight_lab/evaluation.py", "neural_weight_lab/campaigns.py", "neural_weight_lab/benchmarks.py",
    "neural_weight_lab/multiple_choice.py", "neural_weight_lab/lm_eval_adapter.py",
    "scripts/validate_arc_reference.py", "scripts/validate_external_sae_reference.py",
    "scripts/validate_multimodel_reference.py",
)


def code_identity():
    return {name: arc.digest(ROOT / name) for name in CODE_FILES}


def source_assets(cache, model_key, download=False, editing=False):
    """Validate the exact loading directory, not only its expected files."""
    model = MODELS[model_key]
    directory = cache / model["directory"]
    if cache.is_symlink() or directory.is_symlink():
        raise ValueError("Caches and model directories must not be symbolic links")
    if directory.exists():
        extra = {p.name for p in directory.iterdir()} - set(model["files"])
        if extra:
            raise ValueError(f"Unexpected files can change source loading: {sorted(extra)}")
    assets = []
    for name, (size, digest) in model["files"].items():
        url = f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{name}"
        origin = arc.obtain(directory / name, url, size, digest, download)
        assets.append({"kind": "model", "name": name, "bytes": size, "sha256": digest, "url": url,
                       "origin": origin})
    if editing:
        for split, (size, digest) in arc.DATA_FILES.items():
            name = f"ARC-Easy/{split}-00000-of-00001.parquet"
            url = f"https://huggingface.co/datasets/{arc.DATA_REPO}/resolve/{arc.DATA_REVISION}/{name}"
            origin = arc.obtain(cache / "ai2_arc" / name, url, size, digest, download)
            assets.append({"kind": "dataset", "name": name, "bytes": size, "sha256": digest,
                           "url": url, "origin": origin})
    return assets


def known_prior_ids():
    before, later = [json.loads((ROOT / name).read_text(encoding="utf-8")) for name in PRIOR_RECORDS]
    if any(record["status"] != "completed" or record["dataset"]["revision"] != arc.DATA_REVISION
           for record in (before, later)):
        raise ValueError("Historical data-use records must be completed and refer to the pinned ARC revision")
    identifiers = {identifier for group in before["dataset"]["selected_ids"].values() for identifier in group}
    identifiers.update(later["dataset"]["test"]["selected_ids"])
    for condition in later["dataset"]["seed_conditions"].values():
        identifiers.update(identifier for group in condition["selected_ids"].values() for identifier in group)
    return identifiers


def prepare_editing(cache):
    import pyarrow.parquet as parquet
    from neural_weight_lab.benchmarks import _convert_row, import_arc_rows
    from neural_weight_lab.campaigns import validate_campaign
    from neural_weight_lab.evaluation import normalized_text

    previous = known_prior_ids()
    datasets, selections, all_source, populations = {}, {}, {}, {}
    for split, count, destination in (("train", 12, "edit"), ("validation", 4, "validation"),
                                       ("test", 32, "holdout")):
        rows = parquet.read_table(cache / "ai2_arc" / f"ARC-Easy/{split}-00000-of-00001.parquet").to_pylist()
        all_source[split] = rows
        available = [row for row in rows if row["id"] not in previous]
        datasets[split] = import_arc_rows(available, source_split=split, split=destination, limit=count, seed=5029,
            source_file_sha256=arc.DATA_FILES[split][1], source_revision=arc.DATA_REVISION,
            source_file=f"ARC-Easy/{split}-00000-of-00001.parquet")
        selections[split] = [row["id"] for row in datasets[split]["examples"]]
        populations[split] = {"source": len(rows), "eligible": len(available), "selected": count}
    historical_rows = [row for rows in all_source.values() for row in rows if row["id"] in previous]
    historical_prompts = {normalized_text(_convert_row(row, "ARC-Easy", "holdout")["prompt"])
                          for row in historical_rows}
    selected_prompts = [normalized_text(row["prompt"]) for dataset in datasets.values() for row in dataset["examples"]]
    if len(set(selected_prompts)) != len(selected_prompts) or set(selected_prompts).intersection(historical_prompts):
        raise ValueError("A selected prompt repeats a current or historical input; no replacement sampling is allowed")
    train = datasets["train"]["examples"]
    roles = {"step-1-target": train[:2], "step-1-gate": train[2:4], "step-2-target": train[4:6],
             "step-2-gate": train[6:8], "preserve": train[8:], "final-audit": datasets["validation"]["examples"]}

    def examples(role):
        return [{"prompt": row["prompt"], "target": row["choices"][row["answer"]], "group": role}
                for row in roles[role]]

    campaign = {"schema": "nwl-edit-campaign-v1", "name": "Qwen2.5 fixed ARC-Easy campaign seed 5029",
                "preserve_examples": examples("preserve"), "audit_examples": examples("final-audit"),
                "protect_previous_targets": True, "max_cumulative_preserve_drop": 0.01,
                "max_previous_target_drop": 0.01, "max_audit_drop": 0.01, "steps": []}
    for number in (1, 2):
        campaign["steps"].append({"id": f"step-{number}", "tensor": "model.norm.weight",
            "target_examples": examples(f"step-{number}-target"), "holdout_examples": examples(f"step-{number}-gate"),
            "step_size": 0.05, "max_parameters": 64, "max_backtracks": 4, "min_target_gain": 0.0,
            "max_preserve_drop": 0.01, "max_holdout_drop": 0.01})
    return {"campaign": validate_campaign(campaign), "test_dataset": datasets["test"],
            "selection": {"seed": 5029, "source_populations": populations, "selected_ids": selections,
                          "selected_role_ids": {role: [row["id"] for row in rows] for role, rows in roles.items()},
                          "excluded_prior_ids": sorted(previous), "prior_id_overlap": 0,
                          "prior_normalized_prompt_overlap": 0,
                          "prior_records_sha256": {name: arc.digest(ROOT / name) for name in PRIOR_RECORDS},
                          "rule": "Exclude all known prior selected IDs before ascending SHA-256(seed:source_id), then source_id. No outcome/length filtering, replacement or tuning."},
            "control": {"seed": 6221, "construction": "Representable sign randomization on accepted coordinates; preserve every effective displacement magnitude exactly. If the draw equals the proposal, flip the first reversible coordinate. If no coordinate is reversible, retain and report an identical control.",
                        "scope": "Shares learned support and displacement magnitudes. Not an independent isotropic or independently optimized control.",
                        "diagnostics": "After fixing policy/control, measure the same 16 campaign-cohort continuation scores under baseline, policy, and control. These already observed cohorts are descriptive diagnostics, not a fresh holdout; no result can change the fixed candidates."},
            "normalization": "sum", "bootstrap_samples": 1000, "bootstrap_seed": 1729,
            "condition_order": ["baseline", "accepted_policy_or_baseline", "norm_matched_sign_control"],
            "retuning_allowed": False, "winner_selection_allowed": False, "apply_to_workspace_allowed": False}


def definition(args, assets):
    if arc.digest(ROOT / PREDECLARATION) != PREDECLARATION_SHA256:
        raise ValueError("Scientific predeclaration differs from its original pinned bytes")
    model = MODELS[args.model]
    return {"schema": "nwl-multimodel-reference-plan-v1", "task": args.task, "model_key": args.model,
            "model": {key: model[key] for key in ("repository", "revision", "license", "tensor")},
            "assets": [{key: value for key, value in asset.items() if key != "origin"} for asset in assets],
            "source_code_sha256": code_identity(), "environment": ENVIRONMENT,
            "scientific_predeclaration_sha256": PREDECLARATION_SHA256,
            "packages": {name: metadata.version(name) for name in ("torch", "transformers", "tokenizers", "safetensors", "numpy", "pyarrow")},
            "python": platform.python_version(),
            "protocol": copy.deepcopy(INTEGRATION) if args.task == "integration" else prepare_editing(args.cache),
            "external_pretraining_overlap": None,
            "policy": "Freeze before inference. Keep negative results and failed attempts; no outcome-based replacement or retries."}


def tensor_digest(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    h = hashlib.sha256(str((str(array.dtype), tuple(array.shape))).encode())
    h.update(memoryview(array).cast("B"))
    return h.hexdigest()


def loaded_state(runtime):
    weights = {name: tensor_digest(value) for name, value in runtime.model.state_dict().items()}
    gradients = [(name, parameter.requires_grad, id(parameter.grad),
                  tensor_digest(parameter.grad) if parameter.grad is not None else None)
                 for name, parameter in runtime.model.named_parameters()]
    hooks = [(name, module.training, tuple(module._forward_hooks), tuple(module._forward_pre_hooks),
              tuple(module._backward_hooks)) for name, module in runtime.model.named_modules()]
    return {"weights_sha256": arc.json_digest(weights), "gradient_state": gradients, "hook_and_training_state": hooks}


def workspace_state(runtime):
    patch = runtime.workspace.patch()
    patch.pop("created_at", None)
    return {"patch": patch, "history": runtime.workspace.history(), "revision": runtime.revision}


def integration(runtime, frozen):
    import torch
    from neural_weight_lab.evaluation import _partial_result

    protocol = frozen["protocol"]
    name = frozen["model"]["tensor"]
    result, initial, workspace_initial = {}, None, None
    edit_active, phase = False, "initial_state"
    try:
        initial = loaded_state(runtime)
        workspace_initial = workspace_state(runtime)
        result["loaded_state_before_sha256"] = initial["weights_sha256"]
        phase = "baseline"
        baseline = result["baseline"] = runtime.evaluate(protocol["examples"])
        phase = "generation"
        generation = result["generation"] = runtime.predict(protocol["completion_prompt"], protocol["max_new_tokens"])
        phase = "chat_template_generation"
        result["chat_template_generation"] = {"available": False,
            "reason": "The pinned tokenizer has no chat template; no template was invented."}
        if runtime.tokenizer.chat_template:
            messages = [{"role": "system", "content": protocol["chat_system_prompt"]},
                        {"role": "user", "content": protocol["chat_user_prompt"]}]
            chat = result["chat_template_generation"] = {"available": True, "messages": messages}
            rendered = runtime.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            chat["rendered_prompt"] = rendered
            chat["result"] = runtime.predict(rendered, protocol["max_new_tokens"])
        phase = "sensitivity"
        sensitivity = result["sensitivity"] = runtime.sensitivity(
            protocol["examples"][0]["prompt"], protocol["examples"][0]["target"],
            name, protocol["coordinate"], protocol["requested_delta"])
        phase = "temporary_restoration"
        temporary_restored = initial == loaded_state(runtime) and workspace_initial == workspace_state(runtime)
        if not temporary_restored:
            raise AssertionError("Sensitivity/generation/scoring changed the initial runtime or workspace")
        parameter = runtime._executable_parameter(name)
        original = float(parameter[0].detach())
        phase = "edit"
        edit = result["edit"] = runtime.workspace.edit(name, [0], original + protocol["requested_delta"], expected_revision=0)
        edit_active = True
        phase = "edited"
        edited = result["edited"] = runtime.evaluate(protocol["examples"])
        phase = "edit_propagation"
        actual_parameter = float(runtime._executable_parameter(name)[0].detach())
        if actual_parameter != edit["effective_value"]:
            raise AssertionError("The stored dtype-rounded edit did not reach executable model state")
        phase = "undo"
        undo = result["undo"] = runtime.workspace.undo()
        edit_active = False
        phase = "restored"
        restored = result["restored"] = runtime.evaluate(protocol["examples"])
        phase = "verification"
        final = loaded_state(runtime)
        final_workspace = workspace_state(runtime)
        flags = {"temporary_analysis_restored": temporary_restored, "loaded_values_and_flags_restored": final == initial,
                 "scores_exactly_restored": [x["score"] for x in baseline["examples"]] == [x["score"] for x in restored["examples"]],
                 "overlay_empty_after_undo": not final_workspace["patch"]["edits"],
                 "edit_and_undo_revision_sequence": edit["revision"] == 1 and undo["revision"] == 2,
                 "effective_edit_propagated": actual_parameter == edit["effective_value"],
                 "finite_nonzero_gradient": math.isfinite(sensitivity["gradient"]) and sensitivity["gradient"] != 0,
                 "finite_generation_scores": all(math.isfinite(x) for x in generation["token_scores"])}
        result.update(measured_mean_score_delta=edited["mean_score"] - baseline["mean_score"], checks=flags,
                      source_tensor_selection=[name], loaded_state_after_sha256=final["weights_sha256"],
                      workspace_final=final_workspace,
                      executable_parameters=sum(parameter.numel() for parameter in runtime.model.parameters()),
                      attention_implementation=getattr(runtime.model.config, "_attn_implementation", None),
                      device=str(next(runtime.model.parameters()).device), dtype=str(next(runtime.model.parameters()).dtype),
                      cuda_available=torch.cuda.is_available())
        if not all(flags.values()):
            raise AssertionError(f"Integration checks failed: {flags}")
        return result
    except BaseException as exc:
        nested = getattr(exc, "partial_result", None)
        if isinstance(nested, dict):
            result["interrupted_operation"] = nested
        cleanup = {"edit_cleanup_required": edit_active, "restoration_verified": None}
        try:
            if edit_active:
                cleanup["undo"] = runtime.workspace.undo()
            if initial is not None and workspace_initial is not None:
                runtime._ensure_model()
                final = loaded_state(runtime)
                final_workspace = workspace_state(runtime)
                cleanup.update(loaded_state_after_sha256=final["weights_sha256"], workspace_final=final_workspace,
                    restoration_verified=(final == initial
                        and final_workspace["patch"]["edits"] == workspace_initial["patch"]["edits"]))
                if not edit_active:
                    cleanup["workspace_unchanged"] = final_workspace == workspace_initial
        except BaseException as cleanup_error:
            cleanup["error"] = {"type": type(cleanup_error).__name__, "message": str(cleanup_error)[:2048]}
        result["failure_cleanup"] = cleanup
        exc.partial_result = _partial_result({"schema": "nwl-integration-partial-v1", **result}, phase, exc)
        raise


def sign_control(changes, quantize, seed=6221):
    """Match effective L2 exactly without observing any evaluation outcome."""
    rng = random.Random(seed)
    result, reversible = [], []
    for change in changes:
        current = dict(change)
        delta = change["new_value"] - change["old_value"]
        opposite = quantize(change["tensor"], change["old_value"] - delta)
        can_reverse = opposite - change["old_value"] == -delta
        reversible.append(can_reverse)
        if rng.getrandbits(1) and can_reverse:
            current["new_value"] = opposite
        result.append(current)
    forced = False
    if result == changes and any(reversible):
        index = reversible.index(True)
        result[index]["new_value"] = quantize(changes[index]["tensor"],
            2 * changes[index]["old_value"] - changes[index]["new_value"])
        forced = True
    original_squared = math.fsum((x["new_value"] - x["old_value"]) ** 2 for x in changes)
    control_squared = math.fsum((x["new_value"] - x["old_value"]) ** 2 for x in result)
    if control_squared != original_squared:
        raise AssertionError("Control does not exactly match the effective perturbation norm")
    return result, {"seed": seed, "coordinates": len(changes), "reversible_coordinates": sum(reversible),
                    "sign_flips": sum(a["new_value"] != b["new_value"] for a, b in zip(changes, result)),
                    "forced_first_reversible_flip": forced, "identical_to_policy": result == changes,
                    "policy_effective_l2": math.sqrt(original_squared), "control_effective_l2": math.sqrt(control_squared),
                    "effective_squared_norms_exactly_equal": control_squared == original_squared}


@contextmanager
def temporary_changes(runtime, changes):
    grouped = {}
    for item in changes:
        grouped.setdefault(item["tensor"], []).append(item)
    with ExitStack() as stack:
        for name, items in grouped.items():
            parameter = runtime._executable_parameter(name)
            indices = [tuple(row["indices"]) for row in items]
            values = [row["new_value"] for row in items]
            stack.enter_context(runtime._temporary_sparse(parameter, indices, values))
        yield


def measure_changes(runtime, engine, prepared, changes):
    from neural_weight_lab.multiple_choice import _measure
    with temporary_changes(runtime, changes):
        return _measure(engine, prepared, "sum", None)


def redact(value):
    """Publish numeric evidence/identities without raw ARC text or an applyable patch."""
    if isinstance(value, list):
        return [redact(x) for x in value]
    if isinstance(value, dict):
        removed = {"prompt", "target", "choices", "changes", "candidate_changes", "plan", "test_dataset"}
        return {key: redact(item) for key, item in value.items() if key not in removed}
    return value


def editing(runtime, frozen, cache, output=None):
    import pyarrow.parquet as parquet
    from neural_weight_lab.benchmarks import _convert_row
    from neural_weight_lab.campaigns import run_campaign
    from neural_weight_lab.lm_eval_adapter import RuntimeHarnessEngine
    from neural_weight_lab.multiple_choice import _differences, _prepare_inputs

    protocol = frozen["protocol"]
    initial, workspace_initial = loaded_state(runtime), workspace_state(runtime)
    engine = RuntimeHarnessEngine(runtime)
    prepared, token_audit = _prepare_inputs(engine, protocol["test_dataset"], "holdout", None)
    test_tokens = {tuple(pairs[0][0]) for _, pairs, _ in prepared}
    campaign_rows = [*protocol["campaign"]["preserve_examples"], *protocol["campaign"]["audit_examples"]]
    for step in protocol["campaign"]["steps"]:
        campaign_rows.extend(step["target_examples"])
        campaign_rows.extend(step["holdout_examples"])
    campaign_tokens = [tuple(engine._encode_pair(row["prompt"], row["target"])[0]) for row in campaign_rows]
    if len(set(campaign_tokens)) != len(campaign_tokens) or test_tokens.intersection(campaign_tokens):
        raise ValueError("Campaign and final-test token contexts are not disjoint")
    historical = known_prior_ids()
    prior_tokens = set()
    for split in ("train", "validation", "test"):
        rows = parquet.read_table(cache / "ai2_arc" / f"ARC-Easy/{split}-00000-of-00001.parquet").to_pylist()
        for row in rows:
            if row["id"] in historical:
                converted = _convert_row(row, "ARC-Easy", "holdout")
                prior_tokens.add(tuple(engine._encode_pair(converted["prompt"], converted["choices"][0])[0]))
    all_current_tokens = test_tokens.union(campaign_tokens)
    if all_current_tokens.intersection(prior_tokens):
        raise ValueError("A selected current token context repeats a known historical input")
    campaign = run_campaign(runtime, protocol["campaign"])
    if initial != loaded_state(runtime) or workspace_initial != workspace_state(runtime):
        raise AssertionError("Campaign did not restore loaded state and workspace")
    changes = campaign["changes"] if campaign["accepted"] else []
    control, control_info = sign_control(changes, runtime._quantized, protocol["control"]["seed"])
    if output is not None:
        arc.write_json(output / "campaign-result.json", campaign)
        arc.write_json(output / "fixed-candidates.json", {"policy": changes, "control": control,
                                                        "control_info": control_info})
    diagnostic_baseline = runtime.evaluate(campaign_rows)
    with temporary_changes(runtime, changes):
        diagnostic_policy = runtime.evaluate(campaign_rows)
    with temporary_changes(runtime, control):
        diagnostic_control = runtime.evaluate(campaign_rows)
    diagnostics = {"baseline": diagnostic_baseline, "policy": diagnostic_policy, "control": diagnostic_control,
                   "policy_minus_baseline": runtime._comparison(diagnostic_baseline, diagnostic_policy),
                   "control_minus_baseline": runtime._comparison(diagnostic_baseline, diagnostic_control),
                   "scope": protocol["control"]["diagnostics"]}
    if output is not None:
        arc.write_json(output / "campaign-cohort-diagnostics.json", diagnostics)
    # No test score is available before both policy and control are fixed.
    baseline = measure_changes(runtime, engine, prepared, [])
    if output is not None:
        arc.write_json(output / "baseline-result.json", baseline)
    current = measure_changes(runtime, engine, prepared, changes)
    if output is not None:
        arc.write_json(output / "policy-result.json", current)
    random_control = measure_changes(runtime, engine, prepared, control)
    if output is not None:
        arc.write_json(output / "control-result.json", random_control)
    difference = _differences(baseline, current, protocol["bootstrap_samples"], protocol["bootstrap_seed"])
    control_difference = _differences(baseline, random_control, protocol["bootstrap_samples"], protocol["bootstrap_seed"])
    policy_vs_control = _differences(random_control, current, protocol["bootstrap_samples"], protocol["bootstrap_seed"])
    policy_vs_control["direction"] = "Accepted policy minus the single sign-randomized control; conditional paired-question comparison"
    final, workspace_final = loaded_state(runtime), workspace_state(runtime)
    checks = {"all_loaded_weights_flags_gradients_hooks_restored": initial == final,
              "workspace_revision_overlay_history_unchanged": workspace_initial == workspace_final,
              "test_token_overlap_with_known_prior_inputs": len(test_tokens.intersection(prior_tokens)),
              "all_current_token_overlap_with_known_prior_inputs": len(all_current_tokens.intersection(prior_tokens)),
              "campaign_and_test_token_contexts_disjoint": True,
              "control_norm_exactly_matched": control_info["effective_squared_norms_exactly_equal"]}
    if not checks["all_loaded_weights_flags_gradients_hooks_restored"] or not checks["workspace_revision_overlay_history_unchanged"]:
        raise AssertionError("Editing comparison did not restore all initial state")
    return {"campaign": campaign, "control": control_info, "campaign_cohort_diagnostics": diagnostics,
            "token_audit": token_audit,
            "historical_token_inputs_checked": len(prior_tokens), "baseline": baseline, "policy": current,
            "sign_control": random_control, "policy_minus_baseline": difference,
            "control_minus_baseline": control_difference, "policy_minus_control": policy_vs_control,
            "restoration": checks, "loaded_state_before_sha256": initial["weights_sha256"],
            "loaded_state_after_sha256": final["weights_sha256"],
            "scope": "One fixed campaign, one related sign control, 32 shared questions. Intervals describe paired question variation, not independent control, model, or task populations. Conditional likelihood accuracy is not free-generation accuracy.",
            "winner_selected": False, "workspace_edit_applied": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--task", choices=("integration", "editing"), default="integration")
    parser.add_argument("--download", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--execute-frozen", action="store_true")
    args = parser.parse_args()
    args.cache, args.output = args.cache.resolve(), args.output.resolve()
    if args.cache.is_relative_to(ROOT) or args.output.is_relative_to(ROOT):
        raise ValueError("Model cache and raw evidence must remain outside the code repository")
    if args.output.is_relative_to(args.cache) or args.cache.is_relative_to(args.output):
        raise ValueError("Output and cache directories must be separate, without containment")
    if args.task == "editing" and args.model != "qwen2.5":
        raise ValueError("The fixed editing protocol is declared only for Qwen2.5")
    args.output.mkdir(parents=True, exist_ok=True)
    assets = source_assets(args.cache, args.model, args.download, args.task == "editing")
    frozen = definition(args, assets)
    fingerprint = arc.json_digest(frozen)
    path = args.output / "frozen-plan.json"
    if args.execute_frozen:
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != frozen:
            raise ValueError("Frozen source, settings or environment changed; execution refused")
    else:
        arc.write_json(path, frozen)
    print(f"Frozen protocol {fingerprint}; no inference performed yet.", flush=True)
    if args.freeze_only:
        return
    arc.write_json(args.output / "execution-started.json", {"protocol_sha256": fingerprint})
    os.environ.update({"NWL_DEVICE": "cpu", "NWL_MAX_RUNTIME_PARAMETERS": "600000000",
                       "NWL_MEMORY_BUDGET_MB": "4096", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    import torch
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1729)
    workspace = TensorWorkspace(args.cache / MODELS[args.model]["directory"])
    runtime = ResearchRuntime(workspace)
    before = runtime.compatibility()
    started = time.perf_counter()
    raw, partial, error, execution_check = None, None, None, None
    partial_published, partial_publication_error = False, None
    phase = "initial_execution_verification"
    try:
        execution_check = runtime.verify()
        phase = args.task + "_measurement"
        raw = integration(runtime, frozen) if args.task == "integration" else editing(runtime, frozen, args.cache, args.output)
        arc.write_json(args.output / "raw-result.json", raw)
    except BaseException as exc:
        error = {"type": type(exc).__name__, "message": str(exc), "phase": phase}
        partial = getattr(exc, "partial_result", None)
        if isinstance(partial, dict):
            try:
                arc.write_json(args.output / "partial-result.json", partial)
                partial_published = True
            except BaseException as publication_error:
                partial_publication_error = {"type": type(publication_error).__name__,
                                             "message": str(publication_error)[:2048]}
        arc.write_json(args.output / "failure.json", error)
        raise
    finally:
        elapsed = time.perf_counter() - started
        source_error = None
        try:
            sources_unchanged = source_assets(args.cache, args.model, False, args.task == "editing") == [
                {**x, "origin": "verified_cache"} for x in frozen["assets"]]
        except Exception as exc:
            sources_unchanged = False
            source_error = {"type": type(exc).__name__, "message": str(exc)}
        code_error = None
        try:
            code_unchanged = code_identity() == frozen["source_code_sha256"]
        except Exception as exc:
            code_unchanged = False
            code_error = {"type": type(exc).__name__, "message": str(exc)}
        compatibility_after, compatibility_error = None, None
        try:
            compatibility_after = runtime.compatibility()
        except Exception as exc:
            compatibility_error = {"type": type(exc).__name__, "message": str(exc)}
        status = "completed" if error is None and sources_unchanged and code_unchanged and compatibility_error is None else "failed"
        summary = {"schema": "nwl-multimodel-reference-summary-v1", "status": status,
                   "task": args.task, "model": frozen["model"], "protocol_sha256": fingerprint,
                   "source_code_sha256": frozen["source_code_sha256"], "assets": frozen["assets"],
                   "scientific_predeclaration_sha256": frozen["scientific_predeclaration_sha256"],
                   "environment": frozen["environment"], "packages": frozen["packages"], "python": frozen["python"],
                   "protocol": frozen["protocol"] if args.task == "integration" else redact(frozen["protocol"]),
                   "compatibility_before_load": before, "compatibility_after_load": compatibility_after,
                   "compatibility_after_error": compatibility_error,
                   "initial_execution_check": execution_check,
                   "result": raw if args.task == "integration" else redact(raw), "error": error,
                   "source_files_unchanged": sources_unchanged, "implementation_files_unchanged": code_unchanged,
                   "source_verification_error": source_error,
                   "implementation_verification_error": code_error,
                   "cost": {"elapsed_seconds": elapsed, "process_peak_rss_bytes": arc.peak_rss_bytes()},
                   "external_pretraining_overlap": None,
                   "raw_result_sha256": arc.digest(args.output / "raw-result.json") if raw is not None else None,
                   "attribution": {"model": f"https://huggingface.co/{frozen['model']['repository']}/tree/{frozen['model']['revision']}",
                       "dataset": "ARC by Clark et al. (2018), CC-BY-SA-4.0; numeric summary only, no raw question text" if args.task == "editing" else None}}
        if isinstance(partial, dict):
            summary["partial_result"] = partial if args.task == "integration" else redact(partial)
            summary["partial_result_sha256"] = arc.digest(args.output / "partial-result.json") if partial_published else None
            if partial_publication_error is not None:
                summary["partial_publication_error"] = partial_publication_error
        try:
            arc.write_json(args.output / "summary.json", summary)
        finally:
            workspace.close()
        if not sources_unchanged or not code_unchanged or compatibility_error is not None:
            raise AssertionError("Source files changed during execution; the saved run is not current-code verification")
    print(json.dumps({"status": "completed", "summary": str(args.output / "summary.json"),
                      "seconds": elapsed, "peak_rss_bytes": arc.peak_rss_bytes()}), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
