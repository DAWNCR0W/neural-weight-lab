#!/usr/bin/env python3
"""Run six frozen ARC editing conditions, with no implicit network or retuning.

Requires the research extra and pyarrow. Raw plans contain licensed question
text and must remain outside the repository. Only summary.json is public.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

import validate_arc_reference as reference

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1729, 2718, 3141)
TENSORS = ("model.norm.weight", "model.layers.29.post_attention_layernorm.weight")
TEST_SEED = 8675309
PRIOR_RECORD = "docs/evidence/v0.3.0-arc-summary.json"
CODE_FILES = [*reference.CODE_FILES, "neural_weight_lab/jobs.py", "neural_weight_lab/replication.py",
              "scripts/validate_replication_reference.py", PRIOR_RECORD]
ENVIRONMENT = {"device": "cpu", "dtype": "float32", "intra_op_threads": 2, "inter_op_threads": 2,
               "runtime_parameter_limit": 150000000, "known_buffer_budget_mib": 2048,
               "deterministic_algorithms": True, "torch_seed": 1729}


def code_identity():
    return {name: reference.digest(ROOT / name) for name in CODE_FILES}


def package_versions():
    return {name: metadata.version(name) for name in ("torch", "transformers", "tokenizers", "safetensors", "numpy", "pyarrow")}


def prepare_plan(cache):
    import pyarrow.parquet as parquet

    from neural_weight_lab.benchmarks import _convert_row, import_arc_rows
    from neural_weight_lab.evaluation import normalized_text
    from neural_weight_lab.replication import validate_replication

    prior = json.loads((ROOT / PRIOR_RECORD).read_text(encoding="utf-8"))
    if (prior["status"] != "completed" or prior["model"]["revision"] != reference.MODEL_REVISION
            or prior["dataset"]["revision"] != reference.DATA_REVISION):
        raise ValueError("The pinned prior evaluation record has an incompatible source identity")
    prior_test_ids = prior["dataset"]["selected_ids"]["test"]
    if len(prior_test_ids) != 64 or len(set(prior_test_ids)) != 64:
        raise ValueError("The prior record must identify exactly 64 distinct evaluated test questions")
    rows = {split: parquet.read_table(cache / "ai2_arc" / f"ARC-Easy/{split}-00000-of-00001.parquet").to_pylist()
            for split in ("train", "validation", "test")}
    test_ids = {row["id"] for row in rows["test"]}
    if not set(prior_test_ids).issubset(test_ids):
        raise ValueError("A previously evaluated question ID is absent from the pinned source")
    eligible = [row for row in rows["test"] if row["id"] not in set(prior_test_ids)]

    def select(split, source_rows, count, seed, destination):
        return import_arc_rows(source_rows, source_split=split, split=destination, limit=count, seed=seed,
                               source_file_sha256=reference.DATA_FILES[split][1],
                               source_revision=reference.DATA_REVISION,
                               source_file=f"ARC-Easy/{split}-00000-of-00001.parquet")

    test = select("test", eligible, 64, TEST_SEED, "holdout")
    prior_prompts = {normalized_text(_convert_row(row, "ARC-Easy", "holdout")["prompt"])
                     for row in rows["test"] if row["id"] in set(prior_test_ids)}
    if any(normalized_text(row["prompt"]) in prior_prompts for row in test["examples"]):
        raise ValueError("A new selected question repeats an earlier test prompt; no replacement sampling is allowed")
    cells, selections, historical = [], {}, []
    previous_audit = set(prior["dataset"]["selected_ids"]["final-audit"])
    for seed in SEEDS:
        train = select("train", rows["train"], 12, seed, "edit")
        validation = select("validation", rows["validation"], 4, seed, "validation")
        chosen = train["examples"]
        roles = {"step-1-target": chosen[0:2], "step-1-gate": chosen[2:4],
                 "step-2-target": chosen[4:6], "step-2-gate": chosen[6:8],
                 "preserve": chosen[8:12], "final-audit": validation["examples"]}
        selections[str(seed)] = {"train_dataset_sha256": train["dataset_sha256"],
                                 "validation_dataset_sha256": validation["dataset_sha256"],
                                 "selected_ids": {role: [row["id"] for row in selected] for role, selected in roles.items()},
                                 "source_selection": {"train": train["source"]["selection"],
                                                      "validation": validation["source"]["selection"]}}

        def examples(role):
            return [{"prompt": row["prompt"], "target": row["choices"][row["answer"]], "group": role}
                    for row in roles[role]]

        for tensor_index, tensor in enumerate(TENSORS):
            identifier = f"seed-{seed}-tensor-{tensor_index + 1}"
            campaign = {"schema": "nwl-edit-campaign-v1", "name": f"ARC-Easy {identifier}",
                        "preserve_examples": examples("preserve"), "audit_examples": examples("final-audit"),
                        "protect_previous_targets": True, "max_cumulative_preserve_drop": 0.01,
                        "max_previous_target_drop": 0.01, "max_audit_drop": 0.01, "steps": []}
            for step in (1, 2):
                campaign["steps"].append({"id": f"arc-train-{step}", "tensor": tensor,
                    "target_examples": examples(f"step-{step}-target"), "holdout_examples": examples(f"step-{step}-gate"),
                    "step_size": 0.02, "max_parameters": 64, "max_backtracks": 4, "min_target_gain": 0.0,
                    "max_preserve_drop": 0.01, "max_holdout_drop": 0.01})
            cells.append({"id": identifier, "selection_seed": seed, "campaign": campaign})
            historical.append({"cell_id": identifier,
                               "audit_ids_previously_evaluated_in_v0_3": sorted(previous_audit.intersection(
                                   selections[str(seed)]["selected_ids"]["final-audit"]))})
    plan = validate_replication({"schema": "nwl-replication-plan-v1", "name": "ARC-Easy six fixed seed/tensor conditions",
                                 "cells": cells, "evaluation_dataset": test, "normalization": "sum",
                                 "bootstrap_samples": 1000, "bootstrap_seed": 1729})
    selection = {"seed_conditions": selections, "test": {"selection_seed": TEST_SEED,
                  "source_population_examples": len(rows["test"]), "eligible_examples": len(eligible),
                  "examples": 64, "selected_ids": [row["id"] for row in test["examples"]],
                  "dataset_sha256": test["dataset_sha256"], "source_selection": test["source"]["selection"],
                  "prior_test_id_overlap": 0, "prior_test_normalized_prompt_overlap": 0},
                 "prior_record": {"path": PRIOR_RECORD, "sha256": reference.digest(ROOT / PRIOR_RECORD),
                                  "experiment_sha256": prior["experiment_sha256"]},
                 "exclusion_policy": "Exclude all 64 test IDs evaluated in the v0.3 record before ranking remaining IDs by ascending SHA-256 of UTF-8 8675309:source_id, then source_id. No outcome or length filtering, truncation, retries or replacement sampling.",
                 "excluded_prior_test_ids": prior_test_ids,
                 "excluded_prior_test_ids_sha256": reference.json_digest(prior_test_ids),
                 "known_prior_audit_reuse": historical,
                 "prior_audit_scope": "The four v0.3 validation audit inputs were already evaluated. Reusing them is disclosed, not treated as fresh independent validation. Other external uses and pretraining overlap remain unknown."}
    return plan, selection, prior


def scientific_identity(frozen):
    result = {key: value for key, value in frozen.items() if key != "experiment_sha256"}
    result["assets"] = [{key: value for key, value in item.items() if key != "origin"} for item in frozen["assets"]]
    return result


def freeze(args, assets):
    plan, selection, prior = prepare_plan(args.cache)
    frozen = {"schema": "nwl-replication-reference-plan-v1", "plan": plan, "selection": selection,
              "assets": assets, "code_sha256": code_identity(), "environment": ENVIRONMENT,
              "package_versions": package_versions(), "python_version": platform.python_version(),
              "tensor_selection": "Two 576-value RMSNorm tensors, chosen by architectural position: the final model norm and final transformer block post-attention norm. No tensor search uses evaluation outcomes.",
              "selection_seed_role": "Three deterministic selections of campaign data; no independently trained models or stochastic optimizer trials.",
              "execution_order": ["freeze all six conditions and common test", "load one pinned model",
                                  "verify exact token separation and prior test exclusion", "generate all independent campaign proposals",
                                  "measure common initial-current baseline", "measure each accepted candidate once with restoration",
                                  "aggregate all six fixed policies over shared question indices", "verify all weights and source bytes"],
              "retuning_allowed": False, "best_cell_selection_allowed": False}
    frozen["experiment_sha256"] = reference.json_digest(scientific_identity(frozen))
    path = args.output / "frozen-plan.json"
    if args.execute_frozen:
        from neural_weight_lab.evaluation import _loads

        if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("Expected one regular frozen plan of at most 8 MiB")
        stored = _loads(path.read_text(encoding="utf-8"))
        if (stored.get("experiment_sha256") != reference.json_digest(scientific_identity(stored))
                or stored["experiment_sha256"] != frozen["experiment_sha256"]):
            raise ValueError("Frozen inputs, implementation, package versions or protocol changed; no execution is permitted")
        frozen = stored
    else:
        reference.write_json(path, frozen)
    print(f"Frozen experiment {frozen['experiment_sha256']}; no model score has been read.", flush=True)
    return frozen, prior


def loaded_state_digest(runtime):
    """Hash every loaded state-dict value without a second full model copy."""
    value = hashlib.sha256()
    for name, tensor in sorted(runtime.model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        value.update(reference.json_digest({"name": name, "shape": list(array.shape), "dtype": str(array.dtype)}).encode())
        value.update(memoryview(array).cast("B"))
    return value.hexdigest()


def historical_token_check(runtime, plan, prior):
    from neural_weight_lab.lm_eval_adapter import RuntimeHarnessEngine
    from neural_weight_lab.multiple_choice import _prepare_inputs

    prepared, audit = _prepare_inputs(RuntimeHarnessEngine(runtime), plan["evaluation_dataset"], "holdout", None)
    previous = {row["prompt_token_sha256"] for row in prior["token_separation"]["prompt_fingerprints"]["test"]}
    current = {item[2]["prompt_token_sha256"] for item in prepared}
    if previous.intersection(current):
        raise ValueError("A new test input repeats a previously evaluated token context; no replacement sampling is allowed")
    return {"runtime_token_audit": audit, "prior_test_token_prompt_overlap": 0,
            "known_prior_test_contexts": len(previous), "new_test_contexts": len(current),
            "scope": "Actual context-token hashes against the pinned v0.3 record using the same model/tokenizer source bytes. This does not detect semantic paraphrases or undocumented prior evaluation."}


def normalization_outcomes(baseline, current):
    result = {}
    for normalization in ("sum", "char", "token"):
        before, after = baseline["examples"], current["examples"]
        old = [row["predictions"][normalization] == row["answer"] for row in before]
        new = [row["predictions"][normalization] == row["answer"] for row in after]
        result[normalization] = {"baseline_correct": sum(old), "current_correct": sum(new),
                                 "wins": sum(not a and b for a, b in zip(old, new)),
                                 "losses": sum(a and not b for a, b in zip(old, new)),
                                 "flips": sum(a["predictions"][normalization] != b["predictions"][normalization]
                                              for a, b in zip(before, after)),
                                 "baseline_ties": sum(len(row["tie_indices"][normalization]) > 1 for row in before),
                                 "current_ties": sum(len(row["tie_indices"][normalization]) > 1 for row in after)}
    return result


def public_summary(report, frozen, token_history, restoration, timings, output):
    from neural_weight_lab import __version__

    cells = []
    for cell in report["cells"]:
        cells.append({key: copy.deepcopy(cell[key]) for key in (
            "id", "selection_seed", "tensors", "status", "phase", "campaign_plan_sha256", "campaign_elapsed_seconds",
            "evaluation_elapsed_seconds", "audit_reuse_within_study", "reused_baseline_measurement",
            "additional_evaluation_forward_calls", "evaluation_policy")})
        cells[-1].update(campaign=reference.public_campaign(cell["campaign_result"]),
                         evaluation={key: value for key, value in cell["evaluation"].items() if key != "examples"},
                         difference={key: value for key, value in cell["difference"].items() if key != "examples"},
                         normalization_outcomes=normalization_outcomes(report["baseline"], cell["evaluation"]))
    aggregate = {key: value for key, value in report["aggregate"].items() if key != "examples"}
    aggregate["per_question_mean_accuracy_deltas"] = [
        {"id": row["id"], "delta": row["mean_deltas"]["accuracy"]} for row in report["aggregate"]["examples"]]
    choices = [len(row["choices"]) for row in frozen["plan"]["evaluation_dataset"]["examples"]]
    return {"schema": "nwl-replication-reference-summary-v1", "status": "completed", "package_version": __version__,
            "experiment_sha256": frozen["experiment_sha256"], "plan_sha256": report["plan_sha256"],
            "code_sha256": frozen["code_sha256"], "model": {"repository": reference.MODEL_REPO,
                "revision": reference.MODEL_REVISION, "license": "Apache-2.0"},
            "dataset": {"repository": reference.DATA_REPO, "revision": reference.DATA_REVISION,
                        "configuration": "ARC-Easy", "license": "CC-BY-SA-4.0", **frozen["selection"]},
            "assets": frozen["assets"], "environment": {**frozen["environment"],
                "platform": platform.platform(), "python_version": frozen["python_version"],
                "package_versions": frozen["package_versions"], "peak_process_rss_bytes": reference.peak_rss_bytes()},
            "runtime": report["runtime"], "frozen_parameters": {"seeds": list(SEEDS), "tensors": list(TENSORS),
                "tensor_selection": frozen["tensor_selection"], "selection_seed_role": frozen["selection_seed_role"],
                "cell_campaigns": [{"id": cell["id"], "campaign": {key: value for key, value in cell["campaign"].items()
                    if key not in {"steps", "preserve_examples", "audit_examples", "leakage_checks"}},
                    "steps": [{key: value for key, value in step.items() if key not in {"target_examples", "holdout_examples"}}
                              for step in cell["campaign"]["steps"]]} for cell in frozen["plan"]["cells"]],
                "normalization": frozen["plan"]["normalization"], "bootstrap_samples": frozen["plan"]["bootstrap_samples"],
                "bootstrap_seed": frozen["plan"]["bootstrap_seed"]},
            "data_reuse": report["data_reuse"], "prior_test_token_check": token_history,
            "baseline": {key: value for key, value in report["baseline"].items() if key != "examples"},
            "cells": cells, "aggregate": aggregate, "restoration": {**report["restoration"], **restoration},
            "uniform_choice_expected_accuracy": sum(1 / count for count in choices) / len(choices),
            "choice_count_distribution": {str(count): choices.count(count) for count in sorted(set(choices))},
            "timings": timings, "raw_evidence": {name: reference.digest(output / name) for name in (
                "frozen-plan.json", "execution-started.json", "historical-token-check.json", "replication-raw.json")},
            "limitations": [*report["warnings"],
                "One 64-question subset of ARC-Easy, one small pretrained model and six fixed data/tensor conditions; not a full benchmark score or six independently trained models.",
                "Each condition has only four final-audit examples. The seed-1729 audit was previously measured in v0.3, and both tensor conditions reuse each seed's campaign/audit data.",
                "Freshness means exclusion of the known v0.3 test IDs and exact prompt/token contexts only. Prior undocumented evaluation, semantic overlap and pretraining contamination remain unknown.",
                "Surrogate target log-probability improvements are distinct from multiple-choice accuracy and general capability preservation.",
                "The primary fixed-cell mean interval resamples 64 question indices, not 384 supposedly independent cell-question pairs. No best condition is selected or applied.",
                "No chat template, few-shot examples, answer-label-only scoring or free generation; preprocessing differs from official leaderboard protocols."],
            "attribution": "AI2 Reasoning Challenge (Clark et al., 2018), Allen Institute for AI; CC-BY-SA-4.0. Adaptations: deterministic selections with disclosed prior-ID exclusion, explicit Question/Answer prompts and leading-space continuations, original answer-label mapping. Raw benchmark text and weight values remain outside the repository; this summary publishes numerical aggregates, per-question mean accuracy deltas, identifiers and hashes."}


def run(args):
    started = time.perf_counter()
    reference.verify_cache_layout(args.cache, complete=False)
    assets = []
    for item, path in reference.asset_specs(args.cache):
        origin = reference.obtain(path, item["url"], item["bytes"], item["sha256"], args.download)
        assets.append({**item, "origin": origin})
    reference.verify_cache_layout(args.cache, complete=True)
    frozen, prior = freeze(args, assets)
    if args.freeze_only:
        return
    reference.write_json(args.output / "execution-started.json", {"experiment_sha256": frozen["experiment_sha256"],
                                                                  "status": "single_execution_started"})
    import torch

    from neural_weight_lab.replication import run_replication
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.manual_seed(1729)
    torch.use_deterministic_algorithms(True)
    timings = {"asset_verification_and_freeze_seconds": time.perf_counter() - started}
    with TensorWorkspace(args.cache / "SmolLM2-135M-Instruct") as workspace:
        runtime = ResearchRuntime(workspace)
        loaded = time.perf_counter()
        runtime._ensure_model()
        timings["model_load_seconds"] = time.perf_counter() - loaded
        if any(runtime._executable_parameter(name).numel() != 576 for name in TENSORS):
            raise ValueError("The two prespecified architecture tensors must each contain 576 parameters")
        before_weights = loaded_state_digest(runtime)
        before_patch, before_history, revision = workspace.patch(), workspace.history(), runtime.revision
        before_flags = [parameter.requires_grad for parameter in runtime.model.parameters()]
        token_history = historical_token_check(runtime, frozen["plan"], prior)
        reference.write_json(args.output / "historical-token-check.json", token_history)
        print("Loaded pinned model; fresh common test contexts verified. Running all six frozen campaigns before test scores.", flush=True)
        study_started = time.perf_counter()
        try:
            report = run_replication(runtime, frozen["plan"])
            reference.write_json(args.output / "replication-raw.json", report)
        except BaseException as exc:
            partial = getattr(exc, "partial_result", None)
            if partial is not None:
                reference.write_json(args.output / "replication-partial.json", partial)
            raise
        finally:
            after_weights = loaded_state_digest(runtime)
            if (before_weights != after_weights or workspace.patch()["edits"] != before_patch["edits"]
                    or workspace.history() != before_history or runtime.revision != revision
                    or before_flags != [parameter.requires_grad for parameter in runtime.model.parameters()]):
                raise AssertionError("Loaded model, flags, revision, overlay or transaction history was not restored")
            for item, path in reference.asset_specs(args.cache):
                reference.verify(path, item["bytes"], item["sha256"])
            reference.verify_cache_layout(args.cache, complete=True)
        timings["replication_and_restoration_seconds"] = time.perf_counter() - study_started
        restoration = {"all_loaded_state_dict_values_sha256_before": before_weights,
                       "all_loaded_state_dict_values_sha256_after": after_weights,
                       "all_loaded_state_dict_values_restored": True, "source_bytes_verified_unchanged": True,
                       "initial_revision": revision, "final_revision": runtime.revision,
                       "transactions_created": 0, "model_parameters": sum(p.numel() for p in runtime.model.parameters())}
    if code_identity() != frozen["code_sha256"] or package_versions() != frozen["package_versions"]:
        raise ValueError("Relevant implementation or dependency versions changed during the frozen execution")
    timings["total_seconds"] = time.perf_counter() - started
    summary = public_summary(report, frozen, token_history, restoration, timings, args.output)
    reference.write_json(args.output / "summary.json", summary)
    print(json.dumps({"output": str(args.output), "status": summary["status"],
                      "accepted_cells": sum(cell["campaign"]["accepted"] for cell in summary["cells"]),
                      "baseline_accuracy": summary["baseline"]["aggregate"]["accuracy"],
                      "primary_accuracy_mean_delta": summary["aggregate"]["mean_deltas"]["accuracy"],
                      "primary_interval": summary["aggregate"]["primary_confidence_interval"],
                      "peak_process_rss_bytes": summary["environment"]["peak_process_rss_bytes"],
                      "total_seconds": timings["total_seconds"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="External cache of fixed allowlisted source assets")
    parser.add_argument("--output", type=Path, required=True, help="New external output directory, or the unexecuted frozen directory")
    parser.add_argument("--download", action="store_true", help="Explicitly fetch missing pinned assets from their allowlisted URLs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true", help="Save prespecification without loading or scoring a model")
    mode.add_argument("--execute-frozen", action="store_true", help="Verify and execute an existing unexecuted frozen plan once")
    args = parser.parse_args()
    if args.cache.expanduser().is_symlink() or args.output.expanduser().is_symlink():
        parser.error("Cache and output must not be symbolic links")
    args.cache, args.output = args.cache.expanduser().resolve(), args.output.expanduser().resolve()
    if args.cache.is_relative_to(ROOT) or args.output.is_relative_to(ROOT):
        parser.error("Cache and raw output must be outside the repository")
    if (args.output == args.cache or args.output.is_relative_to(args.cache / "SmolLM2-135M-Instruct")
            or args.output.is_relative_to(args.cache / "ai2_arc")):
        parser.error("Output must remain separate from pinned source files")
    if args.execute_frozen:
        if not args.output.is_dir() or {path.name for path in args.output.iterdir()} != {"frozen-plan.json"}:
            parser.error("Execute only a directory containing its unexecuted frozen-plan.json; prior attempts are never overwritten")
    else:
        args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                       "NWL_DEVICE": "cpu", "NWL_MAX_RUNTIME_PARAMETERS": "150000000", "NWL_MEMORY_BUDGET_MB": "2048"})
    sys.path.insert(0, str(ROOT))
    try:
        run(args)
    except BaseException as exc:
        reference.write_json(args.output / "failure.json", {"status": "failed_without_retuning", "type": type(exc).__name__,
                                                            "error": str(exc)[:2000]})
        raise


if __name__ == "__main__":
    main()
