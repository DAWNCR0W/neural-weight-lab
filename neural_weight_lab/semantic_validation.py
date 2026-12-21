"""Frozen, finite-sample checks of a user-supplied SAE feature hypothesis.

Detection, component interventions and preservation scores are separate results.
No output constitutes an automatic semantic label, a complete causal circuit,
an official SAEBench metric or a guarantee about unobserved inputs.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from . import interpretability as ip
from .evaluation import normalized_text
from .runtime import SCORE_NAME, _finite_mean, _torch

SCHEMA = "nwl-semantic-hypothesis-v1"
MODES = ("sham", "remove", "inject", "random_remove", "random_inject")
MAX_EXAMPLES = 64
MAX_DATA_BYTES = 262_144
NORMALIZED_PROMPT_FINGERPRINT_SCHEME = "nwl-prompt-nfkc-casefold-whitespace-sha256-v1"


def validate_semantic_inputs(examples, feature_index, hypothesis, threshold=None,
                             injection=None, max_delta_l2=4.0,
                             permutation_samples=1000, seed=1729):
    """Validate the serializable request without loading a model or an artifact."""
    feature_index = ip._integer(feature_index, "feature_index", 0, 65_535)
    if not isinstance(hypothesis, str) or not hypothesis.strip() or len(hypothesis) > 500:
        raise ValueError("hypothesis must be a nonempty user-supplied description of at most 500 characters")
    threshold = None if threshold is None else ip._finite(threshold, "threshold", 0, 1e12)
    injection = None if injection is None else ip._finite(injection, "injection", 0, 1e12)
    max_delta_l2 = ip._finite(max_delta_l2, "max_delta_l2", 0, 1000)
    if max_delta_l2 == 0:
        raise ValueError("max_delta_l2 must be positive")
    permutation_samples = ip._integer(permutation_samples, "permutation_samples", 100, 10_000)
    seed = ip._integer(seed, "seed", 0, 2**32 - 1)
    if not isinstance(examples, list) or not 8 <= len(examples) <= MAX_EXAMPLES:
        raise ValueError("Semantic validation needs 8 to 64 examples")
    checked, ids, prompts = [], set(), set()
    counts = {split: {0: 0, 1: 0} for split in ("discovery", "holdout")}
    allowed = {"id", "prompt", "target", "preserve_target", "label", "split"}
    for item in examples:
        if not isinstance(item, dict) or set(item) != allowed:
            raise ValueError("Each semantic example needs exactly id, prompt, target, preserve_target, label and split")
        identity = item["id"]
        if not isinstance(identity, str) or not identity or len(identity) > 200 or identity in ids:
            raise ValueError("Semantic example IDs must be unique nonempty strings of at most 200 characters")
        ids.add(identity)
        if type(item["label"]) is not int or item["label"] not in (0, 1):
            raise ValueError("Semantic labels must be integers 0 or 1")
        if not isinstance(item["split"], str) or item["split"] not in counts:
            raise ValueError("Semantic splits must be discovery or holdout")
        for key in ("prompt", "target", "preserve_target"):
            if not isinstance(item[key], str) or key != "prompt" and not item[key]:
                raise ValueError("Semantic prompts and targets must be strings; target strings must not be empty")
        if len(item["prompt"]) + max(len(item["target"]), len(item["preserve_target"])) > 8192:
            raise ValueError("Semantic example text exceeds 8192 characters")
        if item["target"] == item["preserve_target"]:
            raise ValueError("The target and preservation target must be distinct")
        prompt = normalized_text(item["prompt"])
        if prompt in prompts:
            raise ValueError("Repeated normalized prompts are not allowed within or across semantic splits")
        prompts.add(prompt)
        counts[item["split"]][item["label"]] += 1
        checked.append({key: item[key] for key in sorted(allowed)})
    for split, labels in counts.items():
        if labels[0] != labels[1] or labels[0] < 2:
            raise ValueError(f"{split} must have balanced labels with at least two examples per label")
    if len(json.dumps(checked, ensure_ascii=False).encode()) > MAX_DATA_BYTES:
        raise ValueError("Semantic input exceeds the bounded data size")
    return {"examples": checked, "feature_index": feature_index, "hypothesis": hypothesis.strip(),
            "threshold": threshold, "injection": injection, "max_delta_l2": max_delta_l2,
            "permutation_samples": permutation_samples, "seed": seed}


def _classification(values, labels, threshold):
    values, labels = np.asarray(values, dtype=np.float64), np.asarray(labels, dtype=np.int64)
    predicted = values > threshold
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    recall, specificity = tp / (tp + fn), tn / (tn + fp)
    return {"samples": len(labels), "true_positive": tp, "false_positive": fp,
            "false_negative": fn, "true_negative": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": recall, "specificity": specificity,
            "balanced_accuracy": (recall + specificity) / 2,
            "positive_mean_activation": float(values[labels == 1].mean()),
            "negative_mean_activation": float(values[labels == 0].mean()),
            "predicted_labels": predicted.astype(int).tolist()}


def _calibrate(values, labels, threshold, injection):
    """The feature and positive activation direction are never searched here."""
    values, labels = np.asarray(values, dtype=np.float64), np.asarray(labels, dtype=np.int64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("SAE feature activations must be finite and nonnegative")
    if threshold is None:
        # Nonnegative thresholds use strict >. Including zero handles inactive
        # features; the largest threshold wins ties to avoid hidden tie choices.
        candidates = np.unique(np.concatenate(([0.0], values)))
        threshold = max(candidates, key=lambda value: (
            _classification(values, labels, float(value))["balanced_accuracy"], float(value)))
    if injection is None:
        injection = float(np.quantile(values[labels == 1], 0.75, method="linear"))
    return (ip._finite(float(threshold), "calibrated threshold", 0, 1e12),
            ip._finite(float(injection), "calibrated injection", 0, 1e12))


def _permutation(values, labels, samples, seed, cancel=None):
    """A prespecified, one-sided conditional label-exchangeability diagnostic."""
    values, labels = np.asarray(values, dtype=np.float64), np.asarray(labels, dtype=np.int64)
    n_positive, n = int(labels.sum()), len(labels)
    observed = float(values[labels == 1].mean() - values[labels == 0].mean())
    if not math.isfinite(observed):
        raise ValueError("Semantic association is not finite")
    total = math.comb(n, n_positive)
    exact = total <= samples
    rng = np.random.default_rng(seed)
    partitions = (itertools.combinations(range(n), n_positive) if exact
                  else (rng.permutation(n)[:n_positive] for _ in range(samples)))
    tolerance = 100 * np.finfo(np.float64).eps * abs(observed)
    exceedances, trials = 0, 0
    for selected in partitions:
        ip._check(cancel)
        mask = np.zeros(n, dtype=bool)
        mask[list(selected)] = True
        statistic = float(values[mask].mean() - values[~mask].mean())
        exceedances += statistic >= observed - tolerance
        trials += 1
    return {"statistic": "positive minus negative mean activation", "observed": observed,
            "alternative": "greater", "method": "exact" if exact else "monte_carlo_plus_one",
            "p_value": exceedances / trials if exact else (exceedances + 1) / (trials + 1),
            "exceedances": int(exceedances), "partitions": trials,
            "possible_partitions": total, "seed": seed, "roundoff_tolerance": tolerance,
            "assumption": "Labels are exchangeable under the null for this fixed held-out feature. Authored or dependent samples may violate this assumption.",
            "scope": "A conditional association diagnostic, not the probability that the semantic label is correct. No repeated-hypothesis correction is applied."}


def _file_hash(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Semantic SAE provenance must use regular artifact files")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1_048_576), b""):
            digest.update(block)
    return digest.hexdigest()


def _freeze_plan(value):
    # A canonical JSON copy eliminates caller-owned nested mutable references.
    frozen = json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    return frozen, ip._digest(frozen)


def _score(runtime, example, cancel):
    value = ip._score(runtime, example, cancel)
    if not math.isfinite(value):
        raise ValueError("Semantic behavior scores must be finite")
    return value


def _difference(after, before):
    value = after - before
    if not math.isfinite(value):
        raise ValueError("Semantic score changes must be finite")
    return value


def _has_activation_hooks(runtime):
    global_hooks = _torch().nn.modules.module
    return bool(global_hooks._global_forward_hooks or global_hooks._global_forward_pre_hooks or
                any(module._forward_hooks or module._forward_pre_hooks for module in runtime.model.modules()))


def _intervention(runtime, layer, local_weights, example, feature, mode, injection,
                  control, max_delta_l2, cancel):
    torch = _torch()
    position = len(ip._prompt_ids(runtime, example["prompt"])) - 1
    observations = []

    def measured(vector):
        # Keep the forward on its device. Metal cannot promote the single
        # activation row or its realized change to float64 for the norm.
        return (vector.cpu() if vector.device.type == "mps" else vector).double()

    def transform(value):
        local = local_weights(value)
        original = value[0, position]
        features, _ = ip._sae_forward(local, original)
        decoder = local["W_dec"][feature] * local["scale"]
        coefficient = (-features[feature] if mode in ("remove", "random_remove")
                       else injection if mode in ("inject", "random_inject") else 0.0)
        delta = coefficient * decoder
        if mode.startswith("random_"):
            magnitude = torch.linalg.vector_norm(measured(delta))
            delta = torch.as_tensor(control, device=value.device, dtype=value.dtype) * magnitude.to(value.dtype)
        if not torch.isfinite(delta).all():
            raise ValueError("Semantic intervention produced a non-finite delta")
        changed = value.clone()
        changed[0, position] = original + delta
        realized = measured(changed[0, position]) - measured(original)
        norm = float(torch.linalg.vector_norm(realized))
        if not math.isfinite(norm) or norm > max_delta_l2:
            raise ValueError("Semantic intervention exceeds the declared realized L2 limit; the run is not completed")
        updated_features, _ = ip._sae_forward(local, changed[0, position])
        other = (updated_features - features).abs().clone()
        other[feature] = 0
        observations.append({"original_encoded_activation": float(features[feature]),
                             "reencoded_activation": float(updated_features[feature]),
                             "max_other_encoded_feature_change": float(other.max()),
                             "requested_delta_l2": float(torch.linalg.vector_norm(measured(delta))),
                             "actual_delta_l2": norm})
        return None if mode == "sham" else changed

    score = ip._score_with(runtime, layer, example, transform, cancel)
    if not math.isfinite(score):
        raise ValueError("Semantic intervention score is not finite")
    return score, observations[0]


def _summarize(rows, mode):
    selected = [row["interventions"][mode] for row in rows]
    target = [row["target_score_change"] for row in selected]
    preservation = [row["preserve_score_change"] for row in selected]
    return {"examples": len(rows), "mean_target_score_change": _finite_mean(target),
            "worst_target_score_change": float(min(target)),
            "mean_preserve_score_change": _finite_mean(preservation),
            "worst_preserve_score_change": float(min(preservation)),
            "max_absolute_preserve_score_change": float(max(map(abs, preservation))),
            "maximum_actual_delta_l2": max(max(row["target_intervention"]["actual_delta_l2"],
                                               row["preserve_intervention"]["actual_delta_l2"]) for row in selected)}


def validate_semantic_hypothesis(runtime, directory, examples, feature_index, hypothesis,
                                 threshold=None, injection=None, max_delta_l2=4.0,
                                 permutation_samples=1000, seed=1729, cancel=None):
    """Calibrate on discovery, freeze once, then report every holdout outcome."""
    request = validate_semantic_inputs(examples, feature_index, hypothesis, threshold,
                                      injection, max_delta_l2, permutation_samples, seed)
    examples = request["examples"]
    ip._check(cancel)
    runtime._ensure_model()
    if any(module.training for module in runtime.model.modules()) or _has_activation_hooks(runtime):
        raise ValueError("Semantic validation requires an evaluation model without existing activation hooks")
    fingerprints = [ip._prompt_fingerprint(runtime, row["prompt"]) for row in examples]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("Semantic data contains duplicate tokenized prompts within or across splits")
    for row in examples:
        prompt_length = len(ip._prompt_ids(runtime, row["prompt"]))
        target_ids, preserve_ids = runtime._encode(row["target"]), runtime._encode(row["preserve_target"])
        if not target_ids or not preserve_ids or prompt_length + max(len(target_ids), len(preserve_ids)) > runtime._context_limit():
            raise ValueError("Semantic example has an empty target encoding or exceeds the research context limit")
        if target_ids == preserve_ids:
            raise ValueError("Target and preservation target are actual token aliases")
    manifest, weights, layer = ip.load_sae(runtime, directory)
    ip._integer(feature_index, "feature_index", 0, manifest["n_features"] - 1)
    identity, revision = ip._identity(runtime), runtime.revision
    directory = Path(directory)
    source_hashes = {name: _file_hash(directory / name) for name in ("nwl_sae.json", "sae.safetensors")}
    if source_hashes["sae.safetensors"] != manifest["weights_sha256"]:
        raise ValueError("SAE artifact changed after loading")
    discovery = [row for row in examples if row["split"] == "discovery"]
    heldout = [row for row in examples if row["split"] == "holdout"]
    external = manifest.get("origin") == "external"
    if external:
        source_hashes["source_cfg.json"] = _file_hash(directory / "source_cfg.json")
        if source_hashes["source_cfg.json"] != manifest["source"]["config_sha256"]:
            raise ValueError("SAE source configuration changed after loading")
    if json.loads((directory / "nwl_sae.json").read_text(encoding="utf-8")) != manifest:
        raise ValueError("SAE manifest changed after loading")
    overlap = None
    if not external:
        text_hashes, token_hashes = (set(manifest["training"][key])
                                    for key in ("prompt_sha256", "prompt_token_sha256"))
        overlap = [row["id"] for row in heldout if ip._digest(row["prompt"].strip()) in text_hashes
                   or ip._prompt_fingerprint(runtime, row["prompt"]) in token_hashes]
        if overlap:
            raise ValueError("Semantic holdout overlaps known SAE training prompts: " + ", ".join(overlap))
    cache = {}

    def local_weights(value):
        key = (value.device, value.dtype)
        if key not in cache:
            cache[key] = {name: item.to(device=value.device, dtype=value.dtype) for name, item in weights.items()}
        return cache[key]

    def activation(row):
        value, _, _ = ip._capture_prompt(runtime, layer, row["prompt"], cancel=cancel)
        if value.shape[-1] != manifest["input_width"]:
            raise ValueError("SAE input width does not match the observed activation")
        with _torch().no_grad():
            features, _ = ip._sae_forward(local_weights(value), value[0])
        return float(features[feature_index])

    discovery_values = [activation(row) for row in discovery]
    discovery_labels = [row["label"] for row in discovery]
    threshold, injection = _calibrate(discovery_values, discovery_labels, threshold, injection)
    control = np.random.default_rng(seed).normal(size=manifest["input_width"])
    control /= np.linalg.norm(control)
    plan, plan_hash = _freeze_plan({"schema": SCHEMA, "request": request,
        "revision": revision, "model_identity": identity, "artifact_files_sha256": source_hashes,
        "module": manifest["module"], "feature_index": feature_index,
        "threshold": threshold, "threshold_rule": "predict label 1 iff activation > threshold",
        "threshold_source": "user_declaration" if request["threshold"] is not None else "discovery_balanced_accuracy_largest_threshold_on_ties",
        "injection": injection, "injection_source": "user_declaration" if request["injection"] is not None else "discovery_positive_75th_percentile_linear",
        "intervention_scope": "Residual-preserving decoder-component removal/addition at the last prompt position only",
        "control_direction_sha256": ip._digest(control.tolist()),
        "prompt_fingerprint_scheme": ip.PROMPT_FINGERPRINT_SCHEME,
        "prompt_token_sha256": fingerprints})
    # No holdout activation, score, threshold search or intervention preceded the
    # frozen plan. Subsequent outcomes never change threshold, feature or dose.
    ip._check(cancel)
    heldout_values = [activation(row) for row in heldout]
    heldout_labels = [row["label"] for row in heldout]
    detection = _classification(heldout_values, heldout_labels, threshold)
    rows = []
    for index, example in enumerate(heldout):
        ip._check(cancel)
        target = {"prompt": example["prompt"], "target": example["target"]}
        preserve = {"prompt": example["prompt"], "target": example["preserve_target"]}
        baseline_target, baseline_preserve = _score(runtime, target, cancel), _score(runtime, preserve, cancel)
        measured = {}
        for mode in MODES:
            target_score, target_info = _intervention(runtime, layer, local_weights, target, feature_index,
                                                     mode, injection, control, max_delta_l2, cancel)
            preserve_score, preserve_info = _intervention(runtime, layer, local_weights, preserve, feature_index,
                                                         mode, injection, control, max_delta_l2, cancel)
            if mode == "sham" and (target_score != baseline_target or preserve_score != baseline_preserve):
                raise ValueError("Sham intervention changed a measured score; deterministic comparison is not established")
            measured[mode] = {"target_score": target_score, "preserve_score": preserve_score,
                              "target_score_change": _difference(target_score, baseline_target),
                              "preserve_score_change": _difference(preserve_score, baseline_preserve),
                              "target_intervention": target_info, "preserve_intervention": preserve_info}
        rows.append({**example, "activation": heldout_values[index], "predicted_label": detection["predicted_labels"][index],
                     "baseline_target_score": baseline_target, "baseline_preserve_score": baseline_preserve,
                     "interventions": measured})
    association = _permutation(heldout_values, heldout_labels, permutation_samples, seed, cancel)
    if runtime.revision != revision or ip._identity(runtime) != identity:
        raise ValueError("Model or workspace changed during semantic validation")
    if any(_file_hash(directory / name) != digest for name, digest in source_hashes.items()):
        raise ValueError("SAE artifact changed during semantic validation")
    if _has_activation_hooks(runtime):
        raise ValueError("Unexpected activation hooks remain after semantic validation")
    summaries = {mode: {**_summarize(rows, mode),
                       "by_label": {str(label): _summarize([row for row in rows if row["label"] == label], mode)
                                    for label in (0, 1)}} for mode in MODES}
    adjusted = {mode: {"mean_target_change_minus_random_control": _finite_mean([
                           _difference(row["interventions"][mode]["target_score_change"],
                                       row["interventions"]["random_" + mode]["target_score_change"]) for row in rows]),
                       "mean_preserve_change_minus_random_control": _finite_mean([
                           _difference(row["interventions"][mode]["preserve_score_change"],
                                       row["interventions"]["random_" + mode]["preserve_score_change"]) for row in rows])}
                for mode in ("remove", "inject")}
    corpus = (runtime._config or {}).get("training_corpus", "")
    contaminated = [row["id"] for row in heldout if corpus and row["prompt"] + row["target"] in corpus]
    preserve_contaminated = [row["id"] for row in heldout if corpus and row["prompt"] + row["preserve_target"] in corpus]
    warnings = ["The label is a user hypothesis; labels, authored examples and target scores are not validated semantic ground truth.",
                "This finite, balanced sample does not establish population precision, complete necessity/sufficiency or a unique meaning for a weight.",
                "One norm-matched random direction is a comparison control, not a calibrated null distribution or proof of specificity.",
                "Decoder-component changes do not force the re-encoded feature to the requested coefficient; other encoded features may change.",
                "Normalized/text/token checks do not detect semantic paraphrases, pretraining contamination or holdout use outside retained records."]
    if external:
        warnings.append("External SAE training overlap and original-framework hook equivalence are not established by this semantic experiment.")
    if injection == 0:
        warnings.append("The fixed injection is zero; addition and its control are no-ops and provide no positive addition evidence.")
    if contaminated or preserve_contaminated:
        warnings.append("Some held-out prompt/target or prompt/preservation pairs occur literally in the disclosed demo training corpus.")
    result = {"schema": SCHEMA, "status": "completed", "semantic_status": "unverified_hypothesis",
            "hypothesis": request["hypothesis"], "frozen_plan": plan, "plan_sha256": plan_hash,
            "revision": revision, "model_identity": identity, "runtime_provenance": runtime.provenance(),
            "score_name": SCORE_NAME, "feature_index": feature_index, "module": manifest["module"],
            "discovery": {**_classification(discovery_values, discovery_labels, threshold),
                          "example_ids": [row["id"] for row in discovery], "activations": discovery_values},
            "holdout": {**detection, "evaluated": True, "example_ids": [row["id"] for row in heldout],
                        "normalized_prompt_sha256": [hashlib.sha256(normalized_text(row["prompt"]).encode()).hexdigest() for row in heldout],
                        "normalized_prompt_fingerprint_scheme": NORMALIZED_PROMPT_FINGERPRINT_SCHEME,
                        "prompt_token_sha256": [ip._prompt_fingerprint(runtime, row["prompt"]) for row in heldout],
                        "prompt_fingerprint_scheme": ip.PROMPT_FINGERPRINT_SCHEME},
            "counterexamples": {"false_positive_ids": [row["id"] for row in rows if row["label"] == 0 and row["predicted_label"] == 1],
                                "false_negative_ids": [row["id"] for row in rows if row["label"] == 1 and row["predicted_label"] == 0]},
            "association_permutation": association, "interventions": summaries, "control_comparisons": adjusted,
            "examples": rows, "training_overlap_ids": overlap, "is_sae_holdout": None if external else True,
            "training_overlap_status": "unknown_external_training_data" if external else "checked_against_local_training_exact_text_and_token_fingerprints",
            "known_demo_training_overlap": contaminated,
            "known_demo_preservation_training_overlap": preserve_contaminated,
            "control_matching": "Requested L2 magnitude before addition to the activation; realized dtype-rounded norms are reported for both target continuations.",
            "restoration": {"workspace_revision_unchanged": True, "model_identity_unchanged": True,
                            "temporary_hooks_removed": True, "sae_files_unchanged": True},
            "versions": {"torch": _torch().__version__, "numpy": np.__version__}, "warnings": warnings}
    json.dumps(result, allow_nan=False)
    return result
