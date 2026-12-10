"""Versioned release gates reject altered raw observations and frozen conditions."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from neural_weight_lab.evaluation import answer_metrics, generation_diagnostics, paired_generation_diagnostics, parse_dataset
from neural_weight_lab.evaluation_suites import parse_suite

ROOT = Path(__file__).resolve().parents[1]
def load_contract(slug):
    directory = str(ROOT / "scripts")
    sys.path.insert(0, directory)
    try:
        spec = importlib.util.spec_from_file_location(slug + "_contract_tests", ROOT / f"scripts/{slug}_reference_contract.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(directory)


CONTRACTS = [load_contract(slug) for slug in ("v08", "v09")]
contract = CONTRACTS[0]


@pytest.fixture(params=CONTRACTS, ids=lambda item: item.VERSION, autouse=True)
def release_contract(request, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "contract", request.param)


def condition(raw=None, current=False):
    rows = parse_dataset(raw or contract.dataset())["examples"]
    for index, row in enumerate(rows):
        text = row["target"] + (" extra" if current and index == 0 else "")
        row.update(completion=text, generated_tokens=8 if current or index else 1,
                   target_tokens=1, stop_reason="length" if current or index else "eos", matched_stop=None,
                   metrics={**answer_metrics(text, row["answers"]), "mean_target_logprob": -1.0 if current else -2.0})
    aggregate = {"examples": len(rows), **{metric: sum(row["metrics"][metric] / len(rows) for row in rows)
                                           for metric in contract.METRICS}}
    return {"examples": rows, "aggregate": aggregate, "generation_diagnostics": generation_diagnostics(rows),
            "cost": {"generated_tokens": sum(row["generated_tokens"] for row in rows), "target_tokens": 2,
                     "model_forward_calls": sum(row["generated_tokens"] + 1 for row in rows)}}


def comparison(raw, model, patch):
    before, after = condition(raw), condition(raw, current=True)
    return {"schema": "nwl-evaluation-report-v1", "dataset_sha256": parse_dataset(raw)["dataset_sha256"],
            "split": "holdout", "revision": 3, "active_edit_count": 1, "base_fingerprint": patch["base"],
            "active_patch_sha256": contract.digest(contract.canonical(patch)),
            "runtime": {"backend": "transformers", "device": "cpu", "compute_dtype": "float32"},
            "protocol": {"decoding": "greedy", "max_new_tokens": 8, "stop": [], "eos_token_ids": contract.EOS[model],
                         "bootstrap_samples": 100, "bootstrap_seed": 1729, "bootstrap_confidence": 0.95},
            "baseline": before, "current": after,
            "difference": {"aggregate": {metric: after["aggregate"][metric] - before["aggregate"][metric]
                                           for metric in contract.METRICS},
                           "generation_diagnostics": paired_generation_diagnostics(before["examples"], after["examples"])}}


def manifest(raw, mode):
    effective = copy.deepcopy(raw)
    examples = []
    for row in effective["examples"]:
        original = row["prompt"]
        if mode == "chat":
            row["prompt"] = "<user>" + original + "</user><assistant>"
        ids = [11, 12]
        examples.append({"id": row["id"], "rendered_prompt": row["prompt"], "input_ids": ids, "input_tokens": len(ids),
                         "original_prompt_sha256": contract.digest(original.encode()),
                         "rendered_prompt_sha256": contract.digest(row["prompt"].encode()),
                         "prompt_token_sha256": contract.digest(contract.canonical({"scheme": "nwl-prompt-token-ids-v1",
                                                                                     "input_ids": ids}))})
    result = {"schema": "nwl-prompt-manifest-v1", "rendered_prompts_frozen": True, "model_forward_calls": 0,
              "revision": 3, "prompt_format": {"mode": mode, "system": "", "template_name": None, "enable_thinking": None},
              "source_dataset_sha256": parse_dataset(raw)["dataset_sha256"],
              "effective_dataset_sha256": parse_dataset(effective)["dataset_sha256"],
              "prompt_fingerprint_scheme": "nwl-prompt-token-ids-v1",
              "tokenization": {"native_tokenization_parity": mode == "chat"}, "examples": examples}
    result["manifest_sha256"] = contract.digest(contract.canonical(result))
    return effective, result


def record(model="gpt2"):
    legacy = contract.legacy_contract()
    model_info = {key: legacy.MODELS[model][key] for key in ("repository", "revision", "license", "tensor")}
    assets = [{"kind": "model", "name": name, "bytes": size, "sha256": value,
               "url": f"https://huggingface.co/{model_info['repository']}/resolve/{model_info['revision']}/{name}"}
              for name, (size, value) in legacy.MODELS[model]["files"].items()]
    plan_schema = getattr(contract, "PLAN_SCHEMA", "nwl-v08-runtime-plan-v1")
    plan = {"schema": plan_schema, "version": contract.VERSION, "model_key": model,
            "source_code_sha256": contract.source_identity(ROOT), "dataset": contract.dataset(),
            "suite": contract.suite(model), "model": model_info, "assets": assets,
            "integration": copy.deepcopy(legacy.INTEGRATION), "environment": copy.deepcopy(legacy.ENVIRONMENT),
            "declaration": json.loads((ROOT / contract.DECLARATION).read_text()),
            "generation": {"max_new_tokens": 8, "stop": [], "bootstrap_samples": 100, "seed": 1729}}
    weights = [{"name": item["name"], "size": item["bytes"], "sha256": item["sha256"]}
               for item in assets if item["name"].endswith(".safetensors")]
    weights.sort(key=lambda item: item["name"])
    base = {"files": weights, "sha256": contract.digest(contract.canonical(weights))}
    empty_patch = {"schema": "neural-weight-lab.patch.v1", "base": base, "revision": 2, "edits": []}
    patch = {**copy.deepcopy(empty_patch), "revision": 3,
             "edits": [{"tensor": model_info["tensor"], "indices": [0], "old": 1.0, "new": 1.0234375}]}
    edit = {"tensor": model_info["tensor"], "indices": [0], "requested_value": 1.02,
            "effective_value": 1.0234375, "changes": 1, "edits": 1, "revision": 1}
    linked_plan = parse_suite(plan["suite"])
    tasks, before, after = [], [], []
    for task in linked_plan["tasks"]:
        effective, inputs = manifest(task["dataset"], task["prompt_format"]["mode"])
        paired = comparison(effective, model, patch)
        tasks.append({"id": task["id"], "status": "completed", "selected_examples": 2,
                      "prompt_manifest": inputs, "comparison": paired})
        for side, rows in (("baseline", before), ("current", after)):
            rows.extend({**row, "id": json.dumps([task["id"], row["id"]], ensure_ascii=False)}
                        for row in paired[side]["examples"])
    linked_diagnostics = paired_generation_diagnostics(before, after)
    linked_diagnostics.update(task_count=2, case_count=2)
    return {"schema": contract.SCHEMA, "version": contract.VERSION, "attempt": contract.ATTEMPT,
            "status": "completed", "model_key": model, "plan": plan,
            "plan_sha256": contract.digest(contract.canonical(plan)),
            "checks": dict.fromkeys(contract.RESTORATION_CHECKS, True),
            "execution_check": {"execution_check": {"status": "passed", "revision": 0, "finite_logits": True,
                                                      "device": "cpu", "compute_dtype": "float32"}},
            "diagnostic_edit": {**edit, "revision": 3},
            "integration": {"checks": dict.fromkeys(contract.INTEGRATION_CHECKS, True),
                "device": "cpu", "dtype": "torch.float32", "loaded_state_before_sha256": "a" * 64,
                "loaded_state_after_sha256": "a" * 64, "edit": edit, "undo": {"revision": 2},
                "sensitivity": {"tensor": model_info["tensor"], "indices": [0], "delta": 0.02, "gradient": 0.4,
                                "original_value": 1.0, "new_value": 1.0234375},
                "workspace_final": {"revision": 2, "patch": empty_patch}},
            "single_dataset": comparison(plan["dataset"], model, patch),
            "linked_suite": {"schema": "nwl-evaluation-suite-report-v2", "status": "completed", "revision": 3,
                "tasks": tasks, "suite": linked_plan, "suite_sha256": linked_plan["suite_sha256"],
                "sampling": linked_plan["sampling"], "sampling_sha256": linked_plan["sampling_sha256"],
                "initial_patch_sha256": contract.digest(contract.canonical(patch)), "initial_active_edit_count": 1,
                "base_fingerprint": base, "generation_diagnostics": linked_diagnostics,
                "aggregate": {"case_count": 2, "answer_observations": 4, "sampling_unit": "linked_case"},
                "restoration": {"restored": True, "workspace_unchanged": True,
                                "rng": {"python": True, "numpy": True, "torch_cpu": True}}}}


def test_independent_counter_keeps_matching_length_cap_separate():
    result = contract.verify_diagnostics(condition())
    assert result["matching_answers"]["exact_match"] == {"observed_stop": 1, "length_limit": 1, "unknown": 0}
    damaged = condition()
    damaged["generation_diagnostics"]["matching_answers"]["exact_match"]["observed_stop"] = 2
    with pytest.raises(ValueError, match="disagree"):
        contract.verify_diagnostics(damaged)


def test_native_token_fingerprint_uses_declared_domain_separation():
    raw = contract.dataset()
    _, inputs = manifest(raw, "raw")
    row = inputs["examples"][0]
    # A retained GPT-2 token vector for the fixed archivist prompt. The native
    # fingerprint includes its scheme, rather than hashing a bare token list.
    row["input_ids"] = [464, 3934, 30944, 7773, 4624, 262, 3975, 2641, 262]
    row["input_tokens"] = 9
    row["prompt_token_sha256"] = "2a41a5adb6d3dffb7c73388f983f33e9a121268f1741ff5dce534b9901216c61"
    inputs["manifest_sha256"] = contract.digest(contract.canonical({key: value for key, value in inputs.items()
                                                                    if key != "manifest_sha256"}))
    assert contract.verify_prompt_manifest(inputs, raw, "raw")["archivist"] == raw["examples"][0]["prompt"]
    row["prompt_token_sha256"] = contract.digest(contract.canonical(row["input_ids"]))
    inputs["manifest_sha256"] = contract.digest(contract.canonical({key: value for key, value in inputs.items()
                                                                    if key != "manifest_sha256"}))
    with pytest.raises(ValueError, match="token identity differs"):
        contract.verify_prompt_manifest(inputs, raw, "raw")


@pytest.mark.parametrize("model", contract.MODELS)
def test_complete_evidence_is_bound_to_current_implementation_and_native_inputs(model):
    data = record(model)
    assert contract.verify_record(data, ROOT) is data
    data["plan"]["source_code_sha256"]["neural_weight_lab/static/app.js"] = "0" * 64
    data["plan_sha256"] = contract.digest(contract.canonical(data["plan"]))
    with pytest.raises(ValueError, match="predates"):
        contract.verify_record(data, ROOT)


@pytest.mark.parametrize("change", [
    "failed", "model", "missing_task", "restoration", "missing_check", "retuned", "damaged_plan",
    "fake_check_names", "model_revision", "asset", "declaration", "execution", "edit", "raw_prompt", "raw_answer",
    "metric", "paired_diagnostic", "case_count", "suite_restoration", "task_format", "chat_rendering", "token_hash",
    "task_swap", "generation_limit", "partial_length", "cost", "active_patch",
])
def test_release_rejects_partial_wrong_model_unrestored_or_changed_protocol(change):
    data = record("smollm2")
    task = next(task for task in data["linked_suite"]["tasks"] if task["id"] == "instruction")
    row = data["single_dataset"]["current"]["examples"][0]
    if change == "failed":
        data["status"] = "failed"
    elif change == "model":
        data["model_key"] = "gpt2"
    elif change == "missing_task":
        data["linked_suite"]["tasks"].pop()
    elif change == "restoration":
        data["checks"]["comparisons_preserve_rng"] = False
    elif change == "missing_check":
        del data["checks"]["comparisons_preserve_rng"]
    elif change == "retuned":
        data["plan"]["generation"]["max_new_tokens"] = 16
    elif change == "damaged_plan":
        data["plan_sha256"] = "0" * 64
    elif change == "fake_check_names":
        data["integration"]["checks"] = dict.fromkeys([str(i) for i in range(8)], True)
    elif change == "model_revision":
        data["plan"]["model"]["revision"] = "0" * 40
    elif change == "asset":
        data["plan"]["assets"][0]["sha256"] = "0" * 64
    elif change == "declaration":
        data["plan"]["declaration"]["failure_policy"] = "Select the best attempt"
    elif change == "execution":
        data["execution_check"]["execution_check"]["finite_logits"] = False
    elif change == "edit":
        data["diagnostic_edit"]["requested_value"] += 0.01
    elif change == "raw_prompt":
        row["prompt"] = "A different question"
    elif change == "raw_answer":
        row["completion"] = row["target"]
    elif change == "metric":
        row["metrics"]["exact_match"] = 1
    elif change == "paired_diagnostic":
        data["single_dataset"]["difference"]["generation_diagnostics"]["observed_stop_to_length_limit"] = 0
    elif change == "case_count":
        data["linked_suite"]["generation_diagnostics"]["case_count"] = 4
    elif change == "suite_restoration":
        data["linked_suite"]["restoration"]["rng"]["numpy"] = False
    elif change == "task_format":
        task["prompt_manifest"]["prompt_format"]["mode"] = "raw"
    elif change == "chat_rendering":
        task["comparison"]["current"]["examples"][0]["prompt"] = "Wrong rendered input"
    elif change == "token_hash":
        task["prompt_manifest"]["examples"][0]["input_ids"].append(15)
    elif change == "task_swap":
        task["id"] = "raw"
    elif change == "generation_limit":
        data["single_dataset"]["protocol"]["max_new_tokens"] = 16
    elif change == "partial_length":
        row["generated_tokens"] = 7
    elif change == "cost":
        data["single_dataset"]["current"]["cost"]["model_forward_calls"] = 1
    elif change == "active_patch":
        data["single_dataset"]["active_patch_sha256"] = "0" * 64
    if change != "damaged_plan":
        data["plan_sha256"] = contract.digest(contract.canonical(data["plan"]))
    with pytest.raises(ValueError):
        contract.verify_record(data, ROOT)
