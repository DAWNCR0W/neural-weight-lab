#!/usr/bin/env python3
"""Reproduce one fixed ARC subset/campaign experiment, with no implicit network.

Requires the research extra plus pyarrow. The cache and new output directory
must be outside the repository: raw outputs contain licensed ARC text and the
local proposal. Only summary.json is intended for publication.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
DATA_REPO = "allenai/ai2_arc"
DATA_REVISION = "210d026faf9955653af8916fad021475a3f00453"
SEED = 1729
MODEL_FILES = {
    "config.json": (861, "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a"),
    "generation_config.json": (132, "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013"),
    "merges.txt": (466391, "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510"),
    "model.safetensors": (269060552, "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"),
    "special_tokens_map.json": (655, "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52"),
    "tokenizer.json": (2104556, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
    "tokenizer_config.json": (3764, "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df"),
    "vocab.json": (800662, "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79"),
}
DATA_FILES = {
    "train": (330598, "b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5"),
    "validation": (86080, "ed890ff1e4cef7a7140d3a30dcea3ed2c9d467c6458f447ad9ef0176d8dcbb74"),
    "test": (346257, "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"),
}
CODE_FILES = [
    "neural_weight_lab/__init__.py", "neural_weight_lab/benchmarks.py",
    "neural_weight_lab/campaigns.py", "neural_weight_lab/evaluation.py",
    "neural_weight_lab/lm_eval_adapter.py", "neural_weight_lab/multiple_choice.py",
    "neural_weight_lab/runtime.py", "neural_weight_lab/tensors.py",
    "scripts/validate_arc_reference.py",
]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    # Exclusive creation protects an earlier frozen plan or experiment output.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def verify(path, size, sha256):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular, non-symlink cached file: {path}")
    if path.stat().st_size != size or digest(path) != sha256:
        raise ValueError(f"Pinned size/SHA-256 mismatch: {path.name}; existing files are never overwritten")


def obtain(path, url, size, sha256, download):
    if path.exists() or path.is_symlink():
        verify(path, size, sha256)
        return "verified_cache"
    if not download:
        raise FileNotFoundError(f"Missing {path}; supply --download to fetch fixed allowlisted sources")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="nwl-download-", dir=path.parent)
    temporary = Path(temporary)
    try:
        received = 0
        with os.fdopen(descriptor, "wb") as stream:
            with urllib.request.urlopen(url, timeout=60) as response:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    received += len(block)
                    if received > size:
                        raise ValueError("Downloaded file exceeds its pinned byte count")
                    stream.write(block)
        verify(temporary, size, sha256)
        # Publish without replacing any concurrently created cache entry.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return "downloaded_and_verified"


def asset_specs(cache):
    for name, (size, sha256) in MODEL_FILES.items():
        yield {"kind": "model", "name": name, "bytes": size, "sha256": sha256,
               "url": f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{name}"}, cache / "SmolLM2-135M-Instruct" / name
    for split, (size, sha256) in DATA_FILES.items():
        name = f"ARC-Easy/{split}-00000-of-00001.parquet"
        yield {"kind": "dataset", "name": name, "bytes": size, "sha256": sha256,
               "url": f"https://huggingface.co/datasets/{DATA_REPO}/resolve/{DATA_REVISION}/{name}"}, cache / "ai2_arc" / name


def verify_cache_layout(cache, *, complete):
    """Reject source-loading overrides even when every pinned file is intact."""
    if cache.is_symlink() or (cache.exists() and not cache.is_dir()):
        raise ValueError("Source cache must be a non-symlink directory")
    groups = ((cache / "SmolLM2-135M-Instruct", set(MODEL_FILES), False),
              (cache / "ai2_arc", {"ARC-Easy"}, True),
              (cache / "ai2_arc" / "ARC-Easy", {f"{split}-00000-of-00001.parquet" for split in DATA_FILES}, False))
    for directory, allowed, children_are_directories in groups:
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValueError(f"Pinned source directories must be non-symlink directories: {directory}")
        if not directory.exists():
            if complete:
                raise ValueError(f"Missing pinned source directory: {directory}")
            continue
        children = list(directory.iterdir())
        names = {path.name for path in children}
        if names - allowed:
            raise ValueError(f"Pinned source directory contains unexpected files: {sorted(names - allowed)}")
        if complete and names != allowed:
            raise ValueError(f"Pinned source directory is incomplete: {directory}")
        for path in children:
            regular = path.is_dir() if children_are_directories else path.is_file()
            if path.is_symlink() or not regular:
                raise ValueError(f"Pinned source entries must have their expected regular type: {path}")


def code_identity():
    return {name: digest(ROOT / name) for name in CODE_FILES}


def peak_rss_bytes():
    try:
        import resource
    except ImportError:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def prepare_plan(cache):
    import pyarrow.parquet as parquet

    from neural_weight_lab.benchmarks import import_arc_rows
    from neural_weight_lab.campaigns import validate_campaign
    from neural_weight_lab.evaluation import normalized_text

    datasets = {}
    for source_split, limit, destination in (("train", 12, "edit"), ("validation", 4, "validation"),
                                              ("test", 64, "holdout")):
        relative = f"ARC-Easy/{source_split}-00000-of-00001.parquet"
        rows = parquet.read_table(cache / "ai2_arc" / relative).to_pylist()
        datasets[source_split] = import_arc_rows(
            rows, source_split=source_split, split=destination, limit=limit, seed=SEED,
            source_file_sha256=DATA_FILES[source_split][1], source_revision=DATA_REVISION,
            source_file=relative,
        )
    train = datasets["train"]["examples"]
    roles = {"step-1-target": train[0:2], "step-1-gate": train[2:4],
             "step-2-target": train[4:6], "step-2-gate": train[6:8],
             "preserve": train[8:12], "final-audit": datasets["validation"]["examples"],
             "test": datasets["test"]["examples"]}
    seen = set()
    for rows in roles.values():
        for row in rows:
            key = normalized_text(row["prompt"])
            if key in seen:
                raise ValueError("Fixed selected campaign/audit/test prompts overlap; no replacement sampling is allowed")
            seen.add(key)

    def examples(role):
        return [{"prompt": row["prompt"], "target": row["choices"][row["answer"]], "group": role}
                for row in roles[role]]

    plan = {"schema": "nwl-edit-campaign-v1", "name": "ARC-Easy fixed train campaign seed 1729",
            "preserve_examples": examples("preserve"), "audit_examples": examples("final-audit"),
            "protect_previous_targets": True, "max_cumulative_preserve_drop": 0.01,
            "max_previous_target_drop": 0.01, "max_audit_drop": 0.01, "steps": []}
    for step in (1, 2):
        plan["steps"].append({"id": f"arc-train-{step}", "tensor": "model.norm.weight",
            "target_examples": examples(f"step-{step}-target"),
            "holdout_examples": examples(f"step-{step}-gate"), "step_size": 0.02,
            "max_parameters": 64, "max_backtracks": 4, "min_target_gain": 0.0,
            "max_preserve_drop": 0.01, "max_holdout_drop": 0.01})
    return validate_campaign(plan), datasets, roles


def token_separation(runtime, roles):
    """Check actual model inputs across train, validation and test before scoring."""
    from neural_weight_lab.lm_eval_adapter import RuntimeHarnessEngine

    engine = RuntimeHarnessEngine(runtime)
    seen, fingerprints, choices_checked = set(), {}, 0
    for role, rows in roles.items():
        fingerprints[role] = []
        for row in rows:
            pairs = [engine._encode_pair(row["prompt"], choice) for choice in row["choices"]]
            prefix = pairs[0][0]
            hashed = json_digest(prefix)
            if hashed in seen:
                raise ValueError("Fixed campaign/audit/test prompts have token aliases; no replacement sampling is allowed")
            seen.add(hashed)
            fingerprints[role].append({"id": row["id"], "prompt_token_sha256": hashed})
            if len({tuple(target) for _, target in pairs}) != len(pairs):
                raise ValueError("Fixed sample contains token-identical candidates")
            for context, target in pairs:
                if context != prefix or not target or len(context) + len(target) - 1 > engine.max_length:
                    raise ValueError("Fixed candidate exceeds context budget or has invalid tokenization; no truncation is allowed")
            choices_checked += len(pairs)
    return {"checked_prompts": len(seen), "checked_candidates": choices_checked,
            "normalized_prompt_disjoint": True, "token_prompt_disjoint": True,
            "prompt_fingerprints": fingerprints,
            "scope": "Exact normalized/token inputs in this invocation; semantic or pretraining overlap remains unknown."}


def aggregate_comparison(report):
    if report is None:
        return None
    return {key: value for key, value in report.items() if key != "examples"}


def public_campaign(report):
    result = {key: report[key] for key in (
        "schema", "plan_sha256", "score_name", "accepted", "rejection_reason",
        "accepted_steps", "rejected_steps", "proposed_parameters", "audit_evaluated",
        "audit_gate_enforced", "audit_error", "audit_examples_sha256", "audit_prompt_token_sha256",
    )}
    for key in ("cumulative_preserve_report", "target_report", "audit_report"):
        result[key] = aggregate_comparison(report[key])
    result["retention_summary"] = {key: value for key, value in report["retention_summary"].items()
                                   if key != "examples"}
    result["steps"] = [{"id": step["id"], "accepted": step["accepted"], "reason": step["reason"],
                        "local_proposal": step["local_proposal"],
                        "cumulative_preserve_report": aggregate_comparison(step["cumulative_preserve_report"])}
                       for step in report["steps"]]
    return result


def public_multiple_choice(report):
    result = {key: report[key] for key in (
        "schema", "dataset_sha256", "protocol", "protocol_sha256", "versions", "runtime",
        "runtime_token_audit", "elapsed_seconds", "warnings", "interpretation",
    )}
    for key in ("baseline", "current", "difference"):
        result[key] = {field: value for field, value in report[key].items() if field != "examples"}
    result["normalization_outcomes"] = {}
    for normalization in ("sum", "char", "token"):
        before, after = report["baseline"]["examples"], report["current"]["examples"]
        old = [row["predictions"][normalization] == row["answer"] for row in before]
        new = [row["predictions"][normalization] == row["answer"] for row in after]
        result["normalization_outcomes"][normalization] = {
            "baseline_correct": sum(old), "current_correct": sum(new),
            "wins": sum(not a and b for a, b in zip(old, new)),
            "losses": sum(a and not b for a, b in zip(old, new)),
            "flips": sum(a["predictions"][normalization] != b["predictions"][normalization]
                         for a, b in zip(before, after)),
            "baseline_ties": sum(len(row["tie_indices"][normalization]) > 1 for row in before),
            "current_ties": sum(len(row["tie_indices"][normalization]) > 1 for row in after),
        }
    return result


def run(args):
    import torch

    from neural_weight_lab.campaigns import run_campaign
    from neural_weight_lab.multiple_choice import compare_multiple_choice
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    started = time.perf_counter()
    assets = []
    verify_cache_layout(args.cache, complete=False)
    for item, path in asset_specs(args.cache):
        origin = obtain(path, item["url"], item["bytes"], item["sha256"], args.download)
        assets.append({**item, "origin": origin})
    verify_cache_layout(args.cache, complete=True)
    asset_seconds = time.perf_counter() - started
    # All source bytes have now been pinned and checked, before Parquet parsing.
    code = code_identity()
    plan, datasets, roles = prepare_plan(args.cache)
    frozen = {"schema": "nwl-arc-reference-plan-v1", "seed": SEED, "plan": plan,
              "data": datasets, "selected_ids": {role: [row["id"] for row in rows] for role, rows in roles.items()},
              "assets": assets, "code_sha256": code,
              "measurement": {"normalization": "sum", "bootstrap_samples": 1000, "bootstrap_seed": SEED},
              "execution_order": ["freeze plan", "load model", "validate token separation", "run train campaign",
                                  "one final validation audit", "apply accepted proposal locally", "compare test", "undo"],
              "retuning_allowed": False}
    # Cache hits and fresh downloads supply the same pinned scientific inputs.
    identity = {**frozen, "assets": [{key: value for key, value in item.items() if key != "origin"}
                                    for item in assets]}
    frozen["experiment_sha256"] = json_digest(identity)
    write_json(args.output / "frozen-plan.json", frozen)
    print(f"Frozen experiment {frozen['experiment_sha256']}; no test outcomes have been measured.", flush=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    timings = {"asset_verification_and_download_seconds": asset_seconds}
    model_path = args.cache / "SmolLM2-135M-Instruct"
    with TensorWorkspace(model_path) as workspace:
        runtime = ResearchRuntime(workspace)
        before_load = time.perf_counter()
        runtime._ensure_model()
        timings["model_load_seconds"] = time.perf_counter() - before_load
        initial_norm = runtime._params["model.norm.weight"].detach().clone()
        initial_revision = runtime.revision
        initial_patch = workspace.patch()
        audit = token_separation(runtime, roles)
        write_json(args.output / "token-audit.json", audit)
        print(f"Loaded model; {audit['checked_prompts']} train/audit/test prompts are token-disjoint. Running frozen campaign.", flush=True)
        before_campaign = time.perf_counter()
        campaign = run_campaign(runtime, plan)
        timings["campaign_seconds"] = time.perf_counter() - before_campaign
        write_json(args.output / "campaign-raw.json", campaign)
        if runtime.revision != initial_revision or workspace.patch()["edits"] != initial_patch["edits"]:
            raise AssertionError("Campaign altered workspace state")
        if not torch.equal(initial_norm, runtime._params["model.norm.weight"].detach()):
            raise AssertionError("Campaign failed to restore the loaded tensor")
        print(f"Campaign accepted={campaign['accepted']}; accepted_steps={campaign['accepted_steps']}. Measuring fixed test subset once.", flush=True)
        applied = False
        try:
            if campaign["accepted"]:
                workspace.apply_changes(campaign["changes"], campaign["revision"], label="Fixed ARC reference campaign")
                applied = True
            mc = compare_multiple_choice(runtime, datasets["test"], normalization="sum",
                                         bootstrap_samples=1000, seed=SEED)
            write_json(args.output / "multiple-choice-raw.json", mc)
        finally:
            if applied:
                workspace.undo()
            runtime._ensure_model()
            if workspace.patch()["edits"] != initial_patch["edits"]:
                raise AssertionError("Workspace overlay was not restored")
            if not torch.equal(initial_norm, runtime._params["model.norm.weight"].detach()):
                raise AssertionError("Loaded edited tensor was not restored")
            for item, path in asset_specs(args.cache):
                verify(path, item["bytes"], item["sha256"])
            verify_cache_layout(args.cache, complete=True)
        restoration = {"source_bytes_verified_unchanged": True, "overlay_restored": True,
                       "loaded_tensor_restored": True, "proposal_applied_temporarily": applied,
                       "initial_revision": initial_revision, "final_revision": runtime.revision,
                       "undo_transactions": int(applied)}
    if code_identity() != code:
        raise ValueError("Relevant source code changed during execution; do not publish this as a fixed-code run")
    choice_counts = [len(row["choices"]) for row in datasets["test"]["examples"]]
    summary = {"schema": "nwl-arc-reference-summary-v1", "status": "completed",
        "experiment_sha256": frozen["experiment_sha256"], "plan_sha256": plan["plan_sha256"],
        "code_sha256": code, "model": {"repository": MODEL_REPO, "revision": MODEL_REVISION, "license": "Apache-2.0"},
        "dataset": {"repository": DATA_REPO, "revision": DATA_REVISION, "configuration": "ARC-Easy",
                    "license": "CC-BY-SA-4.0", "source_population_counts": {
                        key: value["source"]["selection"]["population_examples"] for key, value in datasets.items()},
                    "selected_ids": frozen["selected_ids"], "dataset_sha256": {
                        key: value["dataset_sha256"] for key, value in datasets.items()},
                    "selection": "Ascending SHA-256 of UTF-8 1729:source_id, then source_id; first 12 train, 4 validation, 64 test. No outcome-based filtering.",
                    "pretraining_overlap": "Unknown; source-split separation is not pretraining decontamination."},
        "assets": assets, "environment": {"platform": platform.platform(), "device": "cpu", "dtype": "float32",
            "intra_op_threads": 2, "inter_op_threads": 2, "runtime_parameter_limit": 150000000,
            "known_buffer_budget_mib": 2048, "deterministic_algorithms": True,
            "pyarrow_version": metadata.version("pyarrow"), "safetensors_version": metadata.version("safetensors"),
            "peak_process_rss_bytes": peak_rss_bytes()},
        "frozen_parameters": {"steps": [{key: value for key, value in step.items()
                                         if key not in {"target_examples", "holdout_examples"}} for step in plan["steps"]],
            "protect_previous_targets": plan["protect_previous_targets"],
            "max_cumulative_preserve_drop": plan["max_cumulative_preserve_drop"],
            "max_previous_target_drop": plan["max_previous_target_drop"], "max_audit_drop": plan["max_audit_drop"]},
        "token_separation": audit, "campaign": public_campaign(campaign), "multiple_choice": public_multiple_choice(mc),
        "uniform_choice_expected_accuracy": sum(1 / count for count in choice_counts) / len(choice_counts),
        "choice_count_distribution": {str(count): choice_counts.count(count) for count in sorted(set(choice_counts))},
        "restoration": restoration, "timings": {**timings, "total_seconds": time.perf_counter() - started},
        "raw_evidence": {name: digest(args.output / name) for name in
                         ("frozen-plan.json", "token-audit.json", "campaign-raw.json", "multiple-choice-raw.json")},
        "limitations": ["One fixed 64-question subset, not the full ARC benchmark or an official leaderboard protocol.",
            "No chat template, few-shot examples, or free generation. Normalization choices can change predictions.",
            "Campaign scores use separately tokenized mean target log probabilities; MC uses joint conditional likelihoods.",
            "Four validation audit inputs are too few to establish general preservation; rejected edits are not retried.",
            "Training overlap of the pretrained model is unknown. Exact token separation is not semantic independence.",
            "Paired bootstrap intervals describe this empirical sample, not all future tasks or edit choices.",
            "All settings and selections were frozen before model inference; no audit/test-driven retuning was performed."],
        "attribution": "AI2 Reasoning Challenge (Clark et al., 2018), Allen Institute for AI; CC-BY-SA-4.0. Adaptations: deterministic subset, explicit Question/Answer prompt, leading-space continuations, original answer-label mapping. Benchmark text is kept only in local raw evidence; this public summary contains aggregate results and identifiers."}
    write_json(args.output / "summary.json", summary)
    print(json.dumps({"output": str(args.output), "campaign_accepted": campaign["accepted"],
                      "normalization_outcomes": summary["multiple_choice"]["normalization_outcomes"],
                      "total_seconds": summary["timings"]["total_seconds"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="External directory for the fixed allowlisted assets")
    parser.add_argument("--output", type=Path, required=True, help="New external directory; must not already exist")
    parser.add_argument("--download", action="store_true", help="Explicitly allow fetching missing fixed pinned sources")
    args = parser.parse_args()
    if args.cache.expanduser().is_symlink():
        parser.error("Cache must not be a symbolic link")
    args.cache, args.output = args.cache.expanduser().resolve(), args.output.expanduser().resolve()
    if args.cache.is_relative_to(ROOT) or args.output.is_relative_to(ROOT):
        parser.error("Cache and raw output must be outside the repository; do not publish model weights or ARC text")
    if args.output == args.cache or args.output.is_relative_to(args.cache / "SmolLM2-135M-Instruct") or args.output.is_relative_to(args.cache / "ai2_arc"):
        parser.error("Output must be separate from cached source files")
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                       "NWL_DEVICE": "cpu", "NWL_MAX_RUNTIME_PARAMETERS": "150000000", "NWL_MEMORY_BUDGET_MB": "2048"})
    sys.path.insert(0, str(ROOT))
    try:
        run(args)
    except BaseException as exc:
        write_json(args.output / "failure.json", {"status": "failed_without_retuning", "type": type(exc).__name__,
                                                  "error": str(exc)[:2000]})
        raise


if __name__ == "__main__":
    main()
