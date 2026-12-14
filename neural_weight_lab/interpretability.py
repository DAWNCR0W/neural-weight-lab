"""Bounded activation interventions and a provenance-checked ReLU SAE adapter.

These experiments measure the supplied examples. They do not attach verified
semantic names to neurons, recover complete circuits, or certify capabilities.
All model interventions use temporary output hooks, never parameter mutation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import uuid
from pathlib import Path

import numpy as np

from .runtime import SCORE_NAME, _torch

MAX_ACTIVATION_ELEMENTS = 4_194_304
# Wide MLP projections still share the activation and dictionary element budgets.
MAX_FEATURE_WIDTH = 32_768
MAX_DICTIONARY_COORDINATES = 1_048_576
SAE_SCHEMA = "nwl-relu-sae-v2"
PROMPT_FINGERPRINT_SCHEME = "nwl-prompt-token-ids-v1"


def _check(cancel):
    if cancel is not None:
        cancel()


def _integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _finite(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(f"{name} is outside the allowed range")
    return float(value)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _identity(runtime):
    patch = runtime.workspace.patch()
    provenance = runtime.provenance()
    return {
        "base_sha256": patch["base"]["sha256"],
        "weight_state_sha256": _digest({"base": patch["base"], "edits": patch["edits"]}),
        "metadata_sha256": _digest(provenance["metadata"]),
        "backend": provenance["backend"], "compute_dtype": provenance["compute_dtype"],
    }


def _module(runtime, name):
    runtime._ensure_model()
    if not isinstance(name, str) or not name or len(name) > 2048:
        raise ValueError("Select a nonempty named module")
    layer = dict(runtime.model.named_modules()).get(name)
    if layer is None:
        raise ValueError(f"Unknown module: {name}")
    return layer


def _prompt_ids(runtime, prompt):
    if not isinstance(prompt, str) or len(prompt) > 8192:
        raise ValueError("Prompt must be a string of at most 8192 characters")
    ids = runtime._encode(prompt) or [runtime._bos()]
    if len(ids) > runtime._context_limit():
        raise ValueError("Prompt exceeds the research context limit")
    return ids


def _prompt_fingerprint(runtime, prompt):
    """Hash the exact prompt-only model input, including the empty-input fallback."""
    return _digest({"scheme": PROMPT_FINGERPRINT_SCHEME, "input_ids": _prompt_ids(runtime, prompt)})


def _output(output):
    torch = _torch()
    value = output[0] if type(output) in {tuple, list} and output else output
    if not isinstance(value, torch.Tensor) or value.ndim != 3 or value.shape[0] != 1:
        raise ValueError("Interventions require a [1, sequence, features] tensor or the first tensor of a plain tuple/list output")
    if value.numel() > MAX_ACTIVATION_ELEMENTS or value.shape[-1] > MAX_FEATURE_WIDTH:
        raise ValueError("Module activation exceeds the bounded intervention size; choose a smaller hidden module")
    if not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError("Module activation must contain finite floating-point values")
    return value


def _replace(output, replacement):
    if type(output) is tuple:
        return (replacement, *output[1:])
    if type(output) is list:
        return [replacement, *output[1:]]
    return replacement


def _hooked(runtime, layer, forward, transform, cancel=None):
    """Invoke a selected output exactly once and always remove our hook."""
    torch = _torch()
    calls = 0

    def hook(_layer, _inputs, output):
        nonlocal calls
        calls += 1
        if calls != 1:
            raise ValueError("The selected module executes more than once; select a uniquely invoked module")
        _check(cancel)
        value = _output(output)
        changed = transform(value)
        if changed is None:
            return None
        if changed.shape != value.shape or changed.dtype != value.dtype or changed.device != value.device:
            raise ValueError("Activation intervention changed output shape, dtype, or device")
        if not torch.isfinite(changed).all():
            raise ValueError("Activation intervention produced non-finite values")
        return _replace(output, changed)

    _check(cancel)
    handle = layer.register_forward_hook(hook)
    try:
        with torch.no_grad():
            result = forward()
        if calls != 1:
            raise ValueError("The selected module was not invoked by this input")
        return result
    finally:
        handle.remove()


def _positions(values, length, name):
    if values is None:
        return [length - 1]
    if not isinstance(values, list) or not 1 <= len(values) <= 64:
        raise ValueError(f"{name} needs between 1 and 64 prompt-token positions")
    if any(type(value) is not int or value < 0 or value >= length for value in values):
        raise ValueError(f"{name} must address prompt tokens only; target-token patches are not allowed")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicates")
    return values


def _capture_prompt(runtime, layer, prompt, positions=None, cancel=None):
    torch = _torch()
    ids = _prompt_ids(runtime, prompt)
    selected = _positions(positions, len(ids), "positions")
    captured = []

    def capture(value):
        if value.shape[1] != len(ids):
            raise ValueError("Module output sequence axis does not align with input tokens")
        captured.append(value[0, selected, :].detach().clone())

    _hooked(runtime, layer,
            lambda: runtime._logits(torch.tensor([ids], dtype=torch.long, device=runtime._device)),
            capture, cancel)
    return captured[0], selected, len(ids)


def _score(runtime, example, cancel=None):
    _check(cancel)
    with _torch().no_grad():
        return float(runtime._score(example["prompt"], example["target"])[0])


def _score_with(runtime, layer, example, transform, cancel=None):
    prompt_length = len(_prompt_ids(runtime, example["prompt"]))
    expected_length = prompt_length + len(runtime._encode(example["target"])) - 1

    def aligned(value):
        if value.shape[1] != expected_length:
            raise ValueError("Module output sequence axis does not align with teacher-forced input tokens")
        return transform(value)

    return float(_hooked(runtime, layer,
                        lambda: runtime._score(example["prompt"], example["target"])[0],
                        aligned, cancel))


def activation_patch(runtime, clean_prompt, corrupted_prompt, target, module,
                     clean_positions=None, corrupt_positions=None, features=None, cancel=None):
    """Patch clean prompt activations into mapped corrupt prompt positions.

    Source activations are captured from a prompt-only pass. Even during
    teacher-forced scoring, neither source nor destination can name a target
    token. Different prompt lengths require no implicit positional alignment:
    the explicit/default last-token map is returned with the measurements.
    """
    examples = runtime._validate_examples([
        {"prompt": clean_prompt, "target": target}, {"prompt": corrupted_prompt, "target": target}])
    layer = _module(runtime, module)
    source, clean_positions, clean_length = _capture_prompt(runtime, layer, clean_prompt, clean_positions, cancel)
    corrupt_length = len(_prompt_ids(runtime, corrupted_prompt))
    corrupt_positions = _positions(corrupt_positions, corrupt_length, "corrupt_positions")
    if len(clean_positions) != len(corrupt_positions):
        raise ValueError("Clean and corrupt position maps must have equal length")
    width = source.shape[-1]
    if features is None:
        selected_features = list(range(width))
    elif not isinstance(features, list) or not features or len(features) > MAX_FEATURE_WIDTH:
        raise ValueError("features must be a nonempty bounded list of feature indices")
    else:
        selected_features = [_integer(x, "feature", 0, width - 1) for x in features]
        if len(set(selected_features)) != len(selected_features):
            raise ValueError("features must not contain duplicates")
    clean_score = _score(runtime, examples[0], cancel)
    corrupt_score = _score(runtime, examples[1], cancel)

    def patch(value):
        if value.shape[-1] != width:
            raise ValueError("Clean and corrupt activation widths do not agree")
        changed = value.clone()
        for source_row, destination in enumerate(corrupt_positions):
            changed[0, destination, selected_features] = source[source_row, selected_features]
        return changed

    patched_score = _score_with(runtime, layer, examples[1], patch, cancel)
    gap = clean_score - corrupt_score
    threshold = 1e-7 * max(1.0, abs(clean_score), abs(corrupt_score))
    interpretable_gap = gap > threshold
    return {
        "module": module, "revision": runtime.revision, "score_name": SCORE_NAME,
        "clean_score": clean_score, "corrupt_score": corrupt_score, "patched_score": patched_score,
        "effect": patched_score - corrupt_score, "clean_corrupt_gap": gap,
        "normalized_recovery": (patched_score - corrupt_score) / gap if interpretable_gap else None,
        "normalization_reason": None if interpretable_gap else "Clean score is not meaningfully higher than corrupt score; recovery is undefined.",
        "token_mapping": [{"clean": a, "corrupt": b} for a, b in zip(clean_positions, corrupt_positions)],
        "prompt_token_counts": {"clean": clean_length, "corrupt": corrupt_length},
        "features": selected_features, "activation_width": width,
        "source_scope": "Prompt-only activations; default mapping is the last prompt token of each input.",
        "interpretation": "A measured effect under this corruption, position map, feature set and score; not a complete causal circuit or semantic proof. Recovery is not clipped to [0,1].",
    }


def _distinct_examples(runtime, examples, name, minimum=1):
    checked = runtime._validate_examples(examples)
    if len(checked) < minimum:
        raise ValueError(f"{name} needs at least {minimum} examples")
    prompts = [x["prompt"].strip() for x in checked]
    if len(set(prompts)) != len(prompts):
        raise ValueError(f"{name} contains duplicate prompts")
    runtime._ensure_model()
    token_prompts = [_prompt_fingerprint(runtime, x["prompt"]) for x in checked]
    if len(set(token_prompts)) != len(token_prompts):
        raise ValueError(f"{name} contains duplicate tokenized prompts")
    return checked


def _separate(runtime, left, right):
    if {x["prompt"].strip() for x in left} & {x["prompt"].strip() for x in right}:
        raise ValueError("Discovery/training and holdout prompts must be disjoint")
    if ({_prompt_fingerprint(runtime, x["prompt"]) for x in left}
            & {_prompt_fingerprint(runtime, x["prompt"]) for x in right}):
        raise ValueError("Discovery/training and holdout tokenized prompts must be disjoint")


def _association(values, labels):
    positive, negative = values[labels == 1], values[labels == 0]
    difference = positive.mean(axis=0) - negative.mean(axis=0)
    scale = values.std(axis=0)
    standardized = np.divide(difference, scale, out=np.zeros_like(difference), where=scale > 1e-12)
    if not np.isfinite(difference).all() or not np.isfinite(scale).all() or not np.isfinite(standardized).all():
        raise ValueError("Contrastive statistics overflow float64; select a numerically stable module")
    return difference, standardized, scale > 1e-12


def contrastive_profile(runtime, module, examples, top_k=6, cancel=None):
    """Rank discovery associations, then independently measure holdout effects."""
    top_k = _integer(top_k, "top_k", 1, 16)
    checked = _distinct_examples(runtime, examples, "contrastive data", minimum=4)
    labels, splits = [], []
    for original in examples:
        if type(original.get("label")) is not int or original["label"] not in {0, 1}:
            raise ValueError("Contrastive labels must be integers 0 or 1")
        if original.get("split") not in {"discovery", "holdout"}:
            raise ValueError("Each contrastive example needs split discovery or holdout")
        labels.append(original["label"])
        splits.append(original["split"])
    labels, splits = np.asarray(labels), np.asarray(splits)
    for split in ("discovery", "holdout"):
        if set(labels[splits == split]) != {0, 1}:
            raise ValueError("Both discovery and holdout must contain both contrastive labels")
    layer = _module(runtime, module)
    activations, baselines, positions = [], [], []
    for example in checked:
        value, position, _ = _capture_prompt(runtime, layer, example["prompt"], cancel=cancel)
        activations.append(value[0].cpu().double().numpy())
        positions.append(position[0])
        baselines.append(_score(runtime, example, cancel))
    matrix = np.asarray(activations)
    discovery = _association(matrix[splits == "discovery"], labels[splits == "discovery"])
    holdout = _association(matrix[splits == "holdout"], labels[splits == "holdout"])
    ranked = np.argsort(-np.abs(discovery[1]), kind="stable")[:min(top_k, matrix.shape[-1])]
    candidates = []
    for feature in ranked:
        effects = []
        for index, example in enumerate(checked):
            def ablate(value, position=positions[index], coordinate=int(feature)):
                changed = value.clone()
                changed[0, position, coordinate] = 0
                return changed

            ablated = _score_with(runtime, layer, example, ablate, cancel)
            effects.append(ablated - baselines[index])
        summaries = {}
        for split in ("discovery", "holdout"):
            subset = np.asarray(effects)[splits == split]
            summaries[split] = {
                "examples": int(len(subset)), "mean_score_change": float(subset.mean()),
                "worst_score_change": float(subset.min()), "max_absolute_score_change": float(np.abs(subset).max()),
                "by_label": {str(label): float(np.asarray(effects)[(splits == split) & (labels == label)].mean()) for label in (0, 1)},
            }
        candidates.append({
            "feature": int(feature),
            "discovery": {"mean_difference": float(discovery[0][feature]),
                          "standardized_difference": float(discovery[1][feature]) if discovery[2][feature] else None},
            "holdout": {"mean_difference": float(holdout[0][feature]),
                        "standardized_difference": float(holdout[1][feature]) if holdout[2][feature] else None},
            "zero_ablation": summaries, "per_example_score_changes": effects,
            "semantic_status": "unverified_hypothesis",
        })
    return {"module": module, "revision": runtime.revision, "score_name": SCORE_NAME,
            "activation_width": int(matrix.shape[-1]), "selection_scope": "Last prompt token; discovery split only",
            "candidates": candidates,
            "examples": [{**x, "label": int(labels[i]), "split": str(splits[i]),
                          "baseline_score": baselines[i], "token_position": positions[i]} for i, x in enumerate(checked)],
            "interpretation": "Association and zero-ablation effects are separate measurements. User labels are not inferred semantics; a few heldout examples do not establish generalization or sufficiency."}


def _collect(runtime, layer, examples, cancel=None):
    values = [_capture_prompt(runtime, layer, item["prompt"], cancel=cancel)[0][0].detach().cpu().float()
              for item in examples]
    result = _torch().stack(values)
    if not _torch().isfinite(result).all():
        raise ValueError("SAE activation samples overflow float32")
    return result


def _sae_forward(weights, value):
    torch = _torch()
    normalized = (value - weights["center"]) / weights["scale"]
    features = torch.relu(normalized @ weights["W_enc"] + weights["b_enc"])
    reconstructed = (features @ weights["W_dec"] + weights["b_dec"]) * weights["scale"] + weights["center"]
    if not torch.isfinite(features).all() or not torch.isfinite(reconstructed).all():
        raise ValueError("SAE produced non-finite features or reconstructions")
    return features, reconstructed


def _reconstruction(weights, values):
    torch = _torch()
    with torch.no_grad():
        features, reconstructed = _sae_forward(weights, values)
        residual = (values.double() - reconstructed.double()).square().sum()
        total = (values.double() - weights["center"].double()).square().sum()
        return {
            "samples": len(values), "mse": float(residual / values.numel()),
            "relative_squared_error": float(residual / total) if total > 1e-20 else None,
            "explained_variance_against_training_center": float(1 - residual / total) if total > 1e-20 else None,
            "mean_active_features": float((features > 0).float().sum(-1).mean()),
            "dead_features_on_samples": int((features <= 0).all(0).sum()),
            "feature_activation_fraction": (features > 0).float().mean(0).tolist(),
            "feature_mean_activation": features.mean(0).tolist(),
        }


def _behavior(runtime, layer, weights, examples, feature_index=None, feature_scale=0.0, cancel=None):
    measurements = []
    for example in examples:
        _check(cancel)
        position = len(_prompt_ids(runtime, example["prompt"])) - 1
        baseline = _score(runtime, example, cancel)

        def reconstruct(value):
            local = {k: v.to(device=value.device, dtype=value.dtype) for k, v in weights.items()}
            _, recovered = _sae_forward(local, value[0, position])
            changed = value.clone()
            changed[0, position] = recovered
            return changed

        reconstruction_score = _score_with(runtime, layer, example, reconstruct, cancel)
        row = {**example, "token_position": position, "baseline_score": baseline,
               "reconstructed_score": reconstruction_score,
               "reconstruction_score_change": reconstruction_score - baseline}
        if feature_index is not None:
            def intervene(value):
                local = {k: v.to(device=value.device, dtype=value.dtype) for k, v in weights.items()}
                features, _ = _sae_forward(local, value[0, position])
                # Preserve the reconstruction residual. A factor of one is an
                # exact no-op; factor zero removes this SAE decoder component.
                delta = (feature_scale - 1) * features[feature_index] * local["W_dec"][feature_index] * local["scale"]
                changed = value.clone()
                changed[0, position] = value[0, position] + delta
                return changed

            feature_score = _score_with(runtime, layer, example, intervene, cancel)
            row.update(feature_score=feature_score, feature_score_change=feature_score - baseline)
        measurements.append(row)
    reconstruction_changes = [x["reconstruction_score_change"] for x in measurements]
    result = {
        "examples": measurements, "mean_reconstruction_score_change": float(np.mean(reconstruction_changes)),
        "worst_reconstruction_score_change": float(min(reconstruction_changes)),
        "max_absolute_reconstruction_score_change": float(max(map(abs, reconstruction_changes))),
        "replacement_scope": "Only the final prompt position is replaced; later teacher-forced target positions remain unmodified.",
    }
    if feature_index is not None:
        changes = [x["feature_score_change"] for x in measurements]
        result.update(feature_index=feature_index, feature_scale=feature_scale,
                      mean_feature_score_change=float(np.mean(changes)),
                      worst_feature_score_change=float(min(changes)),
                      feature_intervention="Residual-preserving decoder-component scaling at the last prompt token.")
    return result


def train_sae(runtime, module, train_examples, holdout_examples, directory,
              n_features=64, steps=100, l1=0.01, seed=1729, cancel=None):
    """Train a bounded CPU ReLU SAE and write a new, verified artifact directory."""
    torch = _torch()
    n_features = _integer(n_features, "n_features", 2, 256)
    steps = _integer(steps, "steps", 1, 1000)
    seed = _integer(seed, "seed", 0, 2**32 - 1)
    l1 = _finite(l1, "l1", 0, 10)
    train = _distinct_examples(runtime, train_examples, "SAE training data", minimum=2)
    holdout = _distinct_examples(runtime, holdout_examples, "SAE holdout data", minimum=2)
    _separate(runtime, train, holdout)
    directory = Path(directory)
    if directory.exists() or directory.is_symlink():
        raise ValueError("SAE destination must not already exist")
    layer = _module(runtime, module)
    identity = _identity(runtime)
    revision = runtime.revision
    values = _collect(runtime, layer, train, cancel)
    heldout_values = _collect(runtime, layer, holdout, cancel)
    width = values.shape[-1]
    if width * n_features > MAX_DICTIONARY_COORDINATES:
        raise ValueError("SAE dictionary exceeds the coordinate budget")
    center = values.mean(0)
    scale = (values - center).square().mean().sqrt()
    if not torch.isfinite(scale) or scale < 1e-6:
        raise ValueError("Training activations have insufficient variation for SAE training")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weights = {
        "center": center, "scale": scale.reshape(1),
        "W_enc": (torch.randn(width, n_features, generator=generator) / math.sqrt(width)).requires_grad_(),
        "b_enc": torch.zeros(n_features, requires_grad=True),
        "W_dec": (torch.randn(n_features, width, generator=generator) / math.sqrt(width)).requires_grad_(),
        "b_dec": torch.zeros(width, requires_grad=True),
    }
    with torch.no_grad():
        weights["W_dec"].div_(weights["W_dec"].norm(dim=1, keepdim=True).clamp_min(1e-8))
    optimizer = torch.optim.Adam([weights[k] for k in ("W_enc", "b_enc", "W_dec", "b_dec")], lr=0.01)
    losses = []
    for step in range(steps):
        _check(cancel)
        optimizer.zero_grad(set_to_none=True)
        features, reconstructed = _sae_forward(weights, values)
        normalized_mse = ((reconstructed - values) / scale).square().mean()
        sparsity = (features * weights["W_dec"].norm(dim=1)).sum(-1).mean() / width
        loss = normalized_mse + l1 * sparsity
        if not torch.isfinite(loss):
            raise ValueError("SAE training produced a non-finite loss")
        loss.backward()
        optimizer.step()
        # Unit decoder norms prevent latent shrinkage/decoder growth from
        # evading the sparsity penalty, within this reference trainer.
        with torch.no_grad():
            weights["W_dec"].div_(weights["W_dec"].norm(dim=1, keepdim=True).clamp_min(1e-8))
        if step == 0 or step == steps - 1 or (step + 1) % 25 == 0:
            losses.append({"step": step + 1, "objective_before_update": float(loss.detach())})
    weights = {k: v.detach().contiguous() for k, v in weights.items()}
    train_metrics = _reconstruction(weights, values)
    holdout_metrics = _reconstruction(weights, heldout_values)
    behavior = _behavior(runtime, layer, weights, holdout, cancel=cancel)
    _check(cancel)
    if runtime.revision != revision or _identity(runtime) != identity:
        raise ValueError("Model changed while training SAE; discard this run")
    manifest = {
        "schema": SAE_SCHEMA, "architecture": "linear_relu", "module": module,
        "input_width": int(width), "n_features": n_features, "model_identity": identity,
        "trained_revision": revision,
        "normalization": "training_mean_and_scalar_rms", "activation_scope": "last_prompt_token",
        "training": {"seed": seed, "steps": steps, "l1": l1, "learning_rate": 0.01, "device": "cpu",
                     "samples": len(train), "dataset_sha256": _digest(train),
                     "prompt_sha256": [_digest(x["prompt"].strip()) for x in train],
                     "prompt_fingerprint_scheme": PROMPT_FINGERPRINT_SCHEME,
                     "prompt_token_sha256": [_prompt_fingerprint(runtime, x["prompt"]) for x in train]},
        "holdout": {"samples": len(holdout), "dataset_sha256": _digest(holdout)},
        "semantic_status": "unverified_dictionary_features",
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
        "license": "Weights trained locally by the user; no external SAE weights bundled.",
    }
    from safetensors.torch import save_file
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.with_name(f".{directory.name}.{uuid.uuid4().hex}.tmp")
    try:
        staging.mkdir()
        save_file(weights, str(staging / "sae.safetensors"))
        manifest["weights_sha256"] = hashlib.sha256((staging / "sae.safetensors").read_bytes()).hexdigest()
        (staging / "nwl_sae.json").write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        _check(cancel)
        if directory.exists() or directory.is_symlink():
            raise ValueError("SAE destination appeared during training")
        os.rename(staging, directory)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"artifact_directory": str(directory), "manifest": manifest, "training_curve": losses,
            "train_reconstruction": train_metrics, "holdout_reconstruction": holdout_metrics,
            "holdout_behavior": behavior, "revision": revision, "score_name": SCORE_NAME,
            "interpretation": "A small reference ReLU dictionary trained on last-prompt activations. Reconstruction and sparsity do not establish monosemanticity. Holdout here means excluded from SAE fitting, not necessarily from base-model training."}


def load_sae(runtime, directory):
    """Load only the documented bounded SafeTensors SAE schema, never pickle."""
    torch = _torch()
    from safetensors import safe_open
    directory = Path(directory)
    manifest_path, weight_path = directory / "nwl_sae.json", directory / "sae.safetensors"
    if directory.is_symlink() or manifest_path.is_symlink() or weight_path.is_symlink():
        raise ValueError("SAE artifact files must not be symbolic links")
    if manifest_path.stat().st_size > 1_048_576:
        raise ValueError("SAE artifact exceeds the size budget")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise ValueError("Invalid SAE manifest") from exc
    from .sae_adapters import EXTERNAL_SAE_SCHEMA, load_external_sae
    if isinstance(manifest, dict) and manifest.get("schema") == EXTERNAL_SAE_SCHEMA:
        return load_external_sae(runtime, directory, manifest)
    if weight_path.stat().st_size > 16_777_216:
        raise ValueError("SAE artifact exceeds the size budget")
    if not isinstance(manifest, dict) or manifest.get("schema") != SAE_SCHEMA or manifest.get("architecture") != "linear_relu":
        raise ValueError("Unsupported SAE schema or architecture")
    if manifest.get("normalization") != "training_mean_and_scalar_rms" or manifest.get("activation_scope") != "last_prompt_token":
        raise ValueError("Unsupported SAE normalization or activation scope")
    training = manifest.get("training")
    if not isinstance(training, dict) or training.get("prompt_fingerprint_scheme") != PROMPT_FINGERPRINT_SCHEME:
        raise ValueError("SAE training prompt fingerprint scheme is missing or unsupported; retrain legacy artifacts")
    if type(training.get("samples")) is not int or not 2 <= training["samples"] <= 64:
        raise ValueError("SAE training sample count must be an integer between 2 and 64")
    for key in ("prompt_sha256", "prompt_token_sha256"):
        prompt_hashes = training.get(key)
        if (not isinstance(prompt_hashes, list) or len(prompt_hashes) != training["samples"]
                or any(not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None for value in prompt_hashes)
                or len(set(prompt_hashes)) != len(prompt_hashes)):
            raise ValueError("SAE training prompt fingerprints must be unique SHA-256 values matching the declared sample count")
    if type(manifest.get("trained_revision")) is not int or manifest["trained_revision"] < 0:
        raise ValueError("SAE manifest needs a nonnegative integer trained_revision")
    width = _integer(manifest.get("input_width"), "input_width", 1, MAX_FEATURE_WIDTH)
    features = _integer(manifest.get("n_features"), "n_features", 2, 256)
    if width * features > MAX_DICTIONARY_COORDINATES:
        raise ValueError("SAE dictionary exceeds the coordinate budget")
    layer = _module(runtime, manifest.get("module"))
    if manifest.get("model_identity") != _identity(runtime) or manifest.get("trained_revision") != runtime.revision:
        raise ValueError("SAE model, tokenizer, precision, or revision does not match the active checkpoint")
    if hashlib.sha256(weight_path.read_bytes()).hexdigest() != manifest.get("weights_sha256"):
        raise ValueError("SAE weight fingerprint mismatch")
    expected = {"W_enc": (width, features), "b_enc": (features,), "W_dec": (features, width),
                "b_dec": (width,), "center": (width,), "scale": (1,)}
    with safe_open(str(weight_path), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != set(expected):
            raise ValueError("SAE artifact tensor names do not match the schema")
        weights = {}
        for key, shape in expected.items():
            if tuple(handle.get_slice(key).get_shape()) != shape:
                raise ValueError(f"Invalid SAE shape for {key}")
            value = handle.get_tensor(key)
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError("SAE weights must be finite float32 tensors")
            weights[key] = value
    if weights["scale"].item() < 1e-6:
        raise ValueError("SAE scale must be positive and at least 1e-6")
    return manifest, weights, layer


def evaluate_sae(runtime, directory, examples, feature_index=None, feature_scale=0.0, cancel=None):
    checked = _distinct_examples(runtime, examples, "SAE evaluation data")
    feature_scale = _finite(feature_scale, "feature_scale", -10, 10)
    manifest, weights, layer = load_sae(runtime, directory)
    if feature_index is not None:
        feature_index = _integer(feature_index, "feature_index", 0, manifest["n_features"] - 1)
    values = _collect(runtime, layer, checked, cancel)
    if values.shape[-1] != manifest["input_width"]:
        raise ValueError("SAE input width does not match the actual module output")
    from .sae_adapters import EXTERNAL_SAE_SCHEMA, WARNINGS
    external = manifest["schema"] == EXTERNAL_SAE_SCHEMA
    reconstruction = _reconstruction(weights, values)
    if external:
        overlap, is_holdout = None, None
        warnings = list(WARNINGS)
        reconstruction["reference_center"] = "source decoder bias" if manifest["source"]["apply_b_dec_to_input"] else "zero"
        reconstruction["explained_variance_against_reference_center"] = reconstruction.pop("explained_variance_against_training_center")
    else:
        training_prompts = set(manifest["training"]["prompt_sha256"])
        training_token_prompts = set(manifest["training"]["prompt_token_sha256"])
        overlap = [index for index, item in enumerate(checked)
                   if (_digest(item["prompt"].strip()) in training_prompts
                       or _prompt_fingerprint(runtime, item["prompt"]) in training_token_prompts)]
        is_holdout, warnings = not overlap, []
    return {"manifest": manifest, "revision": runtime.revision, "score_name": SCORE_NAME,
            "reconstruction": reconstruction,
            "behavior": _behavior(runtime, layer, weights, checked, feature_index, feature_scale, cancel),
            "training_overlap_indices": overlap, "is_sae_holdout": is_holdout,
            "training_overlap_status": "unknown_external_training_data" if external else "checked_against_local_training_fingerprints",
            "warnings": warnings,
            "interpretation": "Feature indices identify dictionary coordinates, not verified meanings. Intervention preserves the SAE reconstruction residual and changes one component at the last prompt token only."}
