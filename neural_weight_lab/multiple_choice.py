"""Bounded, reversible conditional-likelihood multiple-choice comparisons.

Completion likelihood is not free-generation accuracy. All normalization rules,
ties, source metadata and actual model-input fingerprints remain explicit.
Callers must serialize access to the attached runtime, as for other protocols.
"""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import math
import platform
import re
import time

import numpy as np

from . import __version__
from .evaluation import (
    MAX_DATASET_BYTES,
    MAX_DATASET_EXAMPLES,
    MAX_EVALUATION_EXAMPLES,
    SPLITS,
    _check,
    _checkpoint_baseline,
    _loads,
    _text,
    normalized_text,
    paired_bootstrap,
)
from .lm_eval_adapter import RuntimeHarnessEngine
from .runtime import _torch

DATASET_SCHEMA = "nwl-multiple-choice-dataset-v1"
REPORT_SCHEMA = "nwl-multiple-choice-report-v1"
MAX_CHOICES = 8
MAX_CANDIDATE_SCORES = 2048
NORMALIZATIONS = ("sum", "char", "token")
METRICS = ("accuracy", "accuracy_sum", "accuracy_char", "accuracy_token",
           "gold_margin", "gold_margin_sum", "gold_margin_char", "gold_margin_token")


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _source_metadata(source, identities):
    if source is None:
        return None
    if not isinstance(source, dict):
        raise ValueError("Source metadata must be an object")
    allowed = {"dataset", "revision", "configuration", "split", "file_path", "file_sha256",
               "license", "url", "selection", "verification", "formatter"}
    if set(source) - allowed:
        raise ValueError("Unknown source metadata fields")
    result = {}
    for key, value in source.items():
        if key == "selection":
            continue
        maximum = 2048 if key in {"url", "verification", "formatter", "file_path"} else 160
        result[key] = _text(value, f"Source {key}", maximum)
    if "file_sha256" in result and re.fullmatch(r"[a-f0-9]{64}", result["file_sha256"]) is None:
        raise ValueError("Source file_sha256 must be a lowercase SHA-256 digest")
    if "revision" in result and re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", result["revision"]) is None:
        raise ValueError("Source revision must be a full immutable 40- or 64-character hash")
    if "selection" in source:
        selection = source["selection"]
        if not isinstance(selection, dict) or set(selection) - {"method", "seed", "population_examples", "selected_ids"}:
            raise ValueError("Unknown or invalid source selection metadata")
        selected = selection.get("selected_ids")
        if (not isinstance(selected, list) or selected != identities
                or any(not isinstance(item, str) for item in selected)):
            raise ValueError("Source selected_ids must match the dataset example IDs in order")
        seed, population = selection.get("seed"), selection.get("population_examples")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Source selection seed must be an integer in [0, 2**32)")
        if type(population) is not int or not len(identities) <= population <= 100_000:
            raise ValueError("Source population_examples must cover the selected examples and be at most 100,000")
        result["selection"] = {"method": _text(selection.get("method"), "Selection method", 160),
                               "seed": seed, "population_examples": population, "selected_ids": selected[:]}
    return result


def validate_multiple_choice(data: str | list[dict] | dict) -> dict:
    """Canonicalize explicit splits; reject duplicate questions and choices.

    Text duplicates use NFKC, casefold and collapsed whitespace. Token aliases
    are checked later with the actual model, across every supplied split.
    Supplied source metadata is a declaration, not a verified download receipt.
    """
    if isinstance(data, str):
        if len(data.encode("utf-8")) > MAX_DATASET_BYTES:
            raise ValueError("Multiple-choice dataset exceeds the 2 MiB raw text limit")
        text = data.strip()
        if not text:
            raise ValueError("Multiple-choice dataset is empty")
        try:
            data = _loads(text)
        except json.JSONDecodeError:
            data = [_loads(line) for line in text.splitlines() if line.strip()]
    try:
        json.dumps(data, ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValueError("Multiple-choice data must contain finite JSON values") from exc
    if isinstance(data, list):
        data = {"examples": data}
    elif isinstance(data, dict) and "prompt" in data:
        data = {"examples": [data]}
    if not isinstance(data, dict):
        raise ValueError("Multiple-choice data must be an object, array, or JSONL records")
    allowed = {"schema", "name", "description", "source", "examples", "dataset_sha256", "split_counts", "leakage_checks"}
    if set(data) - allowed:
        raise ValueError("Unknown multiple-choice dataset fields")
    if data.get("schema", DATASET_SCHEMA) != DATASET_SCHEMA:
        raise ValueError("Unsupported multiple-choice dataset schema")
    raw = data.get("examples")
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_DATASET_EXAMPLES:
        raise ValueError(f"Multiple-choice dataset requires 1 to {MAX_DATASET_EXAMPLES} examples")
    rows, identities, prompts = [], set(), {}
    counts = dict.fromkeys(SPLITS, 0)
    for position, item in enumerate(raw):
        if not isinstance(item, dict) or set(item) - {"id", "prompt", "choices", "answer", "split", "group"}:
            raise ValueError(f"Invalid or unknown fields in multiple-choice record {position + 1}")
        identity = _text(item.get("id", f"example-{position + 1:04d}"), "Example id", 120)
        if identity in identities:
            raise ValueError(f"Duplicate example id: {identity}")
        identities.add(identity)
        prompt = _text(item.get("prompt"), "Prompt", 8192, empty=True)
        split = item.get("split")
        if not isinstance(split, str) or split not in SPLITS:
            raise ValueError("Each example requires an explicit edit, validation, or holdout split")
        group = _text(item.get("group", "default"), "Group", 80)
        choices = item.get("choices")
        if not isinstance(choices, list) or not 2 <= len(choices) <= MAX_CHOICES:
            raise ValueError(f"Each example requires 2 to {MAX_CHOICES} choices")
        choices = [_text(choice, "Choice", 2048) for choice in choices]
        # Case and compatibility characters carry scientific meaning (mW/MW,
        # x²/x2, heterozygous/homozygous gene symbols). Preserve them exactly;
        # the runtime separately rejects candidates that tokenize identically.
        if any(not choice.strip() for choice in choices) or len(set(choices)) != len(choices):
            raise ValueError("Choices must be nonblank and distinct as exact submitted strings")
        if any(len(prompt) + len(choice) > 8192 for choice in choices):
            raise ValueError("Prompt plus choice exceeds 8192 characters")
        answer = item.get("answer")
        if type(answer) is not int or not 0 <= answer < len(choices):
            raise ValueError("Answer must be an integer choice index in range")
        normalized = normalized_text(prompt)
        if normalized in prompts:
            previous_id, previous_split = prompts[normalized]
            kind = "Cross-split" if previous_split != split else "Repeated"
            raise ValueError(f"{kind} normalized prompt: {previous_id} and {identity}")
        prompts[normalized] = (identity, split)
        counts[split] += 1
        rows.append({"id": identity, "prompt": prompt, "choices": choices, "answer": answer,
                     "group": group, "split": split})
    result = {"schema": DATASET_SCHEMA,
              "name": _text(data.get("name", "Local multiple-choice evaluation"), "Dataset name", 160),
              "description": _text(data.get("description", ""), "Dataset description", 2048, empty=True),
              "source": _source_metadata(data.get("source"), [row["id"] for row in rows]), "examples": rows}
    content = _canonical(result)
    if len(content) > MAX_DATASET_BYTES:
        raise ValueError("Normalized multiple-choice dataset exceeds the 2 MiB limit")
    result.update(dataset_sha256=hashlib.sha256(content).hexdigest(), split_counts=counts, leakage_checks={
        "repeated_normalized_prompts": 0, "cross_split_prompt_collisions": 0,
        "duplicate_exact_choices": 0, "runtime_token_audit": "required before evaluation",
        "normalization": "Prompt checks: Unicode NFKC, casefold and whitespace collapse; punctuation retained",
        "choice_distinctness": "Exact submitted strings preserve case and scientific symbols; actual token aliases are rejected before scoring",
        "scope": "Supplied examples only; semantic paraphrases and unknown pretraining contamination are not detected",
    })
    return result


def _prepare_inputs(engine, dataset, split, check_cancel):
    selected, prompts, audit = [], {}, []
    candidate_count = 0
    for row in dataset["examples"]:
        _check(check_cancel)
        engine._ready()
        pairs = [engine._encode_pair(row["prompt"], choice) for choice in row["choices"]]
        prefix = pairs[0][0]
        if any(context != prefix for context, _ in pairs):
            raise ValueError("Choice encodings must share the same context prefix")
        prompt_hash = _digest(prefix)
        if prompt_hash in prompts:
            previous = prompts[prompt_hash]
            raise ValueError(f"Repeated tokenized prompts: {previous} and {row['id']}; split labels cannot make identical model inputs independent")
        prompts[prompt_hash] = row["id"]
        fingerprints = []
        for context, continuation in pairs:
            if not continuation:
                raise ValueError(f"Choice in {row['id']} has an empty token encoding")
            if not context or len(context) + len(continuation) - 1 > engine.max_length:
                raise ValueError(f"Example {row['id']} exceeds the research context limit; no truncation is performed")
            fingerprints.append(_digest(continuation))
        if len(set(fingerprints)) != len(fingerprints):
            raise ValueError(f"Different choices in {row['id']} have identical token encodings")
        item_audit = {"id": row["id"], "prompt_token_sha256": prompt_hash, "choice_token_sha256": fingerprints}
        audit.append(item_audit)
        if row["split"] == split:
            selected.append((row, pairs, item_audit))
            candidate_count += len(pairs)
    if not 1 <= len(selected) <= MAX_EVALUATION_EXAMPLES or candidate_count > MAX_CANDIDATE_SCORES:
        raise ValueError(f"Selected split requires 1 to {MAX_EVALUATION_EXAMPLES} examples and at most {MAX_CANDIDATE_SCORES} candidate scores per checkpoint")
    return selected, {"scheme": "nwl-mc-token-inputs-v1", "checked_examples": len(audit),
                      "tokenized_dataset_sha256": _digest(audit), "repeated_prompt_token_sequences": 0,
                      "duplicate_choice_token_sequences": 0, "candidate_scores_per_checkpoint": candidate_count,
                      "scope": "Exact encoded model inputs across all supplied splits, including empty-context EOT fallback"}


def _finite(value, description):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {description}; no multiple-choice result is accepted")
    return value


def _aggregate(rows):
    result = {"examples": len(rows)}
    result.update({key: _finite(math.fsum(row["metrics"][key] / len(rows) for row in rows), key)
                   for key in METRICS})
    return result


def _measure(engine, prepared, normalization, check_cancel):
    started, rows, input_tokens, scored_tokens = time.perf_counter(), [], 0, 0
    for example, pairs, audit in prepared:
        scores = {key: [] for key in NORMALIZATIONS}
        lengths, chars = [], []
        for choice, (context, continuation) in zip(example["choices"], pairs):
            _check(check_cancel)
            engine._ready()
            likelihood, _ = engine._score_ids(context, continuation)
            likelihood = _finite(likelihood, "conditional loglikelihood")
            scores["sum"].append(likelihood)
            scores["char"].append(_finite(likelihood / len(choice), "character-normalized loglikelihood"))
            scores["token"].append(_finite(likelihood / len(continuation), "token-normalized loglikelihood"))
            lengths.append(len(continuation))
            chars.append(len(choice))
            input_tokens += len(context) + len(continuation) - 1
            scored_tokens += len(continuation)
        predictions, ties, margins = {}, {}, {}
        gold = example["answer"]
        for method in NORMALIZATIONS:
            vector = scores[method]
            best = max(vector)
            tied = [index for index, score in enumerate(vector) if score == best]
            predictions[method], ties[method] = tied[0], tied
            margins[method] = _finite(vector[gold] - max(score for index, score in enumerate(vector) if index != gold), "gold-choice margin")
        metrics = {f"accuracy_{method}": float(predictions[method] == gold) for method in NORMALIZATIONS}
        metrics.update({f"gold_margin_{method}": margins[method] for method in NORMALIZATIONS})
        metrics.update(accuracy=metrics[f"accuracy_{normalization}"], gold_margin=margins[normalization])
        rows.append({**example, **audit, "scores": scores, "choice_token_counts": lengths, "choice_character_counts": chars,
                     "predictions": predictions, "prediction": predictions[normalization], "tie_indices": ties,
                     "tie": len(ties[normalization]) > 1, "metrics": metrics})
    engine._ready()
    def summary(selected):
        return {**_aggregate(selected), "worst_gold_margin": min(row["metrics"]["gold_margin"] for row in selected),
                "tie_examples": sum(row["tie"] for row in selected)}
    return {"aggregate": summary(rows),
            "groups": {group: summary([row for row in rows if row["group"] == group]) for group in sorted({row["group"] for row in rows})},
            "examples": rows, "cost": {"elapsed_seconds": time.perf_counter() - started,
                "model_forward_calls": sum(len(row["choices"]) for row in rows),
                "scored_continuation_tokens": scored_tokens, "input_tokens_with_repeated_contexts": input_tokens}}


def _differences(before, after, samples, seed):
    old = {row["id"]: row for row in before["examples"]}
    rows = []
    for row in after["examples"]:
        initial = old[row["id"]]
        before_correct, after_correct = bool(initial["metrics"]["accuracy"]), bool(row["metrics"]["accuracy"])
        rows.append({"id": row["id"], "group": row["group"],
            "metrics": {key: _finite(row["metrics"][key] - initial["metrics"][key], f"{key} difference") for key in METRICS},
            "flipped": row["prediction"] != initial["prediction"], "win": not before_correct and after_correct,
            "loss": before_correct and not after_correct,
            "flips_by_normalization": {method: row["predictions"][method] != initial["predictions"][method] for method in NORMALIZATIONS}})
    def summary(selected):
        return {**_aggregate(selected), "flips": sum(row["flipped"] for row in selected),
                "wins": sum(row["win"] for row in selected), "losses": sum(row["loss"] for row in selected),
                "worst_example_delta": {key: min(row["metrics"][key] for row in selected) for key in METRICS},
                "confidence_intervals": {key: paired_bootstrap([row["metrics"][key] for row in selected], samples=samples, seed=seed) for key in METRICS}}
    return {"aggregate": summary(rows),
            "groups": {group: summary([row for row in rows if row["group"] == group]) for group in sorted(after["groups"])},
            "examples": rows, "direction": "Current minus original checkpoint; positive accuracy and gold-margin deltas are improvements on these examples"}


def compare_multiple_choice(runtime, dataset, *, split="holdout", normalization="sum",
                            bootstrap_samples=1000, seed=1729, check_cancel=None):
    """Compare original and edited weights without changing workspace history."""
    started = time.perf_counter()
    if split not in SPLITS or normalization not in NORMALIZATIONS:
        raise ValueError("Select an explicit split and normalization sum, char, or token")
    paired_bootstrap([0.0], samples=bootstrap_samples, seed=seed)
    dataset = validate_multiple_choice(dataset)
    selected = [row for row in dataset["examples"] if row["split"] == split]
    if not 1 <= len(selected) <= MAX_EVALUATION_EXAMPLES or sum(len(row["choices"]) for row in selected) > MAX_CANDIDATE_SCORES:
        raise ValueError(f"Selected split requires 1 to {MAX_EVALUATION_EXAMPLES} examples and at most {MAX_CANDIDATE_SCORES} candidate scores per checkpoint")
    _check(check_cancel)
    engine = RuntimeHarnessEngine(runtime, check_cancel=check_cancel)
    prepared, token_audit = _prepare_inputs(engine, dataset, split, check_cancel)
    patch = runtime.workspace.patch()
    patch_identity = {key: value for key, value in patch.items() if key != "created_at"}
    revision = runtime.revision
    protocol = {"scoring": "Conditional summed loglikelihood of each complete candidate; no free generation",
                "prompt_format": "Caller-supplied completion text; no implicit chat template or added special tokens",
                "primary_normalization": normalization, "reported_normalizations": list(NORMALIZATIONS),
                "character_length": "Unicode code points in the exact submitted continuation, including leading whitespace",
                "token_length": "Actual continuation IDs from joint context/continuation tokenization",
                "boundary": "Trailing context whitespace moves to continuation; reject prefix-changing BPE merges",
                "empty_context": "EOT token from the evaluation harness convention",
                "tie_break": "Lowest original candidate index for exact score ties; ties remain reported",
                "truncation": "Rejected; no silent context or candidate truncation",
                "bootstrap_samples": bootstrap_samples, "bootstrap_seed": seed, "bootstrap_confidence": 0.95}
    versions = {"neural_weight_lab": __version__, "python": platform.python_version(),
                "numpy": np.__version__, "torch": _torch().__version__}
    if runtime._backend == "transformers":
        for package in ("transformers", "tokenizers"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = None
    warnings = ["Multiple-choice likelihood accuracy is distinct from free-generation accuracy.",
                "Character normalization includes supplied whitespace; it is not automatically an external harness acc_norm implementation."]
    if split != "holdout":
        warnings.append("This is a tuning split, not an independent holdout evaluation.")
    if len(prepared) < 20:
        warnings.append("Fewer than 20 examples: report individual outcomes and avoid broad capability conclusions.")
    if dataset["source"]:
        warnings.append("Source metadata is supplied by the importer/caller; NWL computes the converted dataset fingerprint but does not independently attest the original source bytes.")
    corpus = (runtime._config or {}).get("training_corpus", "")
    contaminated = [row["id"] for row, _, _ in prepared
                    if corpus and any(row["prompt"] + choice in corpus for choice in row["choices"])]
    if contaminated:
        warnings.append("Selected examples overlap literally with the disclosed demo training corpus; holdout labels do not remove training contamination.")
    with _checkpoint_baseline(runtime, patch):
        baseline = _measure(engine, prepared, normalization, check_cancel)
    _check(check_cancel)
    current = _measure(engine, prepared, normalization, check_cancel)
    runtime._check_provenance()
    runtime.workspace._ensure_unchanged()
    if runtime.revision != revision:
        raise ValueError("Workspace changed during multiple-choice evaluation")
    result = {"schema": REPORT_SCHEMA, "revision": revision, "dataset_name": dataset["name"],
              "dataset_sha256": dataset["dataset_sha256"], "split": split, "split_counts": dataset["split_counts"],
              "source": dataset["source"], "base_fingerprint": patch["base"], "active_edit_count": len(patch["edits"]),
              "active_patch_sha256": _digest(patch_identity), "runtime": engine.runtime_provenance,
              "protocol": protocol, "protocol_sha256": _digest(protocol), "versions": versions,
              "leakage_checks": dataset["leakage_checks"], "runtime_token_audit": token_audit,
              "known_demo_training_overlap": contaminated, "warnings": warnings,
              "baseline": baseline, "current": current,
              "difference": _differences(baseline, current, bootstrap_samples, seed),
              "elapsed_seconds": time.perf_counter() - started,
              "interpretation": "Paired empirical comparison on this fixed candidate protocol. No claim of global preservation, absence of pretraining contamination, or full external-benchmark equivalence."}
    _canonical(result)  # Reject non-finite or non-JSON evidence before returning.
    return result
