"""Predeclared lexical-label study on the pinned public GPT-2 SAE.

This measures one discovery-selected feature on authored held-out adjectives.
It does not establish a sentiment capability, a unique feature meaning, or
compatibility with the external SAE's original training execution.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import uuid

import validate_external_sae_reference as reference

ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION_FILES = (
    "neural_weight_lab/__init__.py", "neural_weight_lab/runtime.py",
    "neural_weight_lab/tensors.py", "neural_weight_lab/evaluation.py",
    "neural_weight_lab/interpretability.py", "neural_weight_lab/sae_adapters.py",
    "neural_weight_lab/semantic_validation.py",
    "scripts/validate_external_sae_reference.py", "scripts/validate_semantic_reference.py",
)
ADJECTIVES = {
    "discovery": {
        1: ("joyful", "cheerful", "delightful", "wonderful", "pleasant", "excellent", "fantastic", "superb"),
        0: ("miserable", "awful", "terrible", "dreadful", "unpleasant", "horrible", "abysmal", "disastrous"),
    },
    "holdout": {
        1: ("happy", "good", "lovely", "brilliant", "enjoyable", "satisfying", "splendid", "impressive"),
        0: ("sad", "bad", "ugly", "disappointing", "upsetting", "grim", "wretched", "appalling"),
    },
}
EXAMPLES = [{"id": f"{split}-{label}-{index + 1}", "prompt": "The situation felt " + adjective,
             "target": ".", "preserve_target": ",", "label": label, "split": split}
            for split, classes in ADJECTIVES.items() for label, adjectives in classes.items()
            for index, adjective in enumerate(adjectives)]
HYPOTHESIS = "The selected SAE feature is more active for these positively valenced final adjectives than these negatively valenced final adjectives."


def implementation_identity():
    return {name: reference.file_sha256(ROOT / name) for name in IMPLEMENTATION_FILES}


def verify_implementation(expected):
    if implementation_identity() != expected:
        raise ValueError("Relevant implementation changed; this is not a fixed-code semantic run")


def predeclared_protocol():
    return {
        "examples": EXAMPLES, "hypothesis": HYPOTHESIS,
        "candidate_feature_indices": list(range(1024)),
        "feature_selection": "Highest discovery balanced accuracy; lowest feature index wins ties",
        "threshold_selection": "Discovery-only strict activation > threshold; largest threshold wins balanced-accuracy ties",
        "injection_selection": "Discovery-positive 75th activation percentile with linear interpolation",
        "max_delta_l2": 4.0, "permutation_samples": 1000, "seed": 1729,
        "intervention_scope": "Last prompt position; residual-preserving decoder-component removal/addition",
        "binding": {"source_hook": reference.SAE_SUBDIRECTORY, "runtime_module": reference.MODULE,
                    "status": "user_declared_shape_checked", "nonempty_prompt_bos_prepended": False,
                    "original_training_execution_equivalence_established": False},
        "claim_scope": "Finite authored lexical-label classification and punctuation-continuation scores, not a sentiment capability benchmark",
    }


def select_discovery_feature(values, labels, candidate_features):
    """Only a caller-supplied discovery matrix can determine this selection."""
    from neural_weight_lab import semantic_validation as semantic
    rankings = []
    for feature in candidate_features:
        observations = values[:, feature].tolist()
        threshold, injection = semantic._calibrate(observations, labels, None, None)
        metrics = semantic._classification(observations, labels, threshold)
        rankings.append({"feature_index": feature, "threshold": threshold, "injection": injection,
                         "balanced_accuracy": metrics["balanced_accuracy"],
                         "positive_mean_activation": metrics["positive_mean_activation"],
                         "negative_mean_activation": metrics["negative_mean_activation"]})
    selected = max(rankings, key=lambda row: (row["balanced_accuracy"], -row["feature_index"]))
    return {"selected": selected, "all_candidates": rankings,
            "selected_discovery_activations": values[:, selected["feature_index"]].tolist()}


def run_measurement(cache, sources, expected_code, protocol, selection_path):
    import torch
    from neural_weight_lab import __version__
    from neural_weight_lab import interpretability as ip
    from neural_weight_lab import semantic_validation as semantic
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.sae_adapters import import_saelens
    from neural_weight_lab.tensors import TensorWorkspace

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.manual_seed(0)
    semantic.validate_semantic_inputs(EXAMPLES, 0, HYPOTHESIS)
    started = time.monotonic()
    with TensorWorkspace(cache / "gpt2") as workspace:
        runtime = ResearchRuntime(workspace)
        model = runtime._ensure_model()
        before = {"model_state": reference.model_state_sha256(model), "hooks": reference.hook_state(model),
                  "revision": runtime.revision, "history": workspace.history(), "patch": reference.patch_state(workspace),
                  "gradient_flags": [parameter.requires_grad for parameter in model.parameters()],
                  "training_modes": [module.training for module in model.modules()]}
        probe = torch.tensor([ip._prompt_ids(runtime, "hello")], dtype=torch.long)
        with torch.no_grad():
            probe_before = runtime._logits(probe).clone()
        fingerprints = [ip._prompt_fingerprint(runtime, row["prompt"]) for row in EXAMPLES]
        if len(set(fingerprints)) != len(fingerprints):
            raise ValueError("Prespecified study contains actual prompt-token aliases")
        artifact = cache / "semantic-sae-imports" / uuid.uuid4().hex
        import_saelens(runtime, cache / "external-sae", artifact, reference.MODULE,
                        f"https://huggingface.co/{reference.SAE_REPOSITORY}", reference.SAE_REVISION,
                        "unknown", probe_prompt="hello")
        artifact_hashes = {path.name: reference.file_sha256(path) for path in artifact.iterdir()}
        try:
            manifest, weights, layer = ip.load_sae(runtime, artifact)
            discovery = [row for row in EXAMPLES if row["split"] == "discovery"]
            # The holdout is not captured, scored, or used to inspect candidate
            # features here. All 1,024 declared candidate summaries are retained.
            with torch.no_grad():
                captured = torch.cat([ip._capture_prompt(runtime, layer, row["prompt"])[0] for row in discovery])
                features, _ = ip._sae_forward(weights, captured)
            selection = select_discovery_feature(features, [row["label"] for row in discovery],
                                                  protocol["candidate_feature_indices"])
            selection.update(discovery_example_ids=[row["id"] for row in discovery],
                             discovery_prompt_token_sha256=[ip._prompt_fingerprint(runtime, row["prompt"]) for row in discovery],
                             model_identity=ip._identity(runtime), artifact_files_sha256=artifact_hashes,
                             implementation_files_sha256=expected_code, predeclared_protocol_sha256=ip._digest(protocol),
                             holdout_captured=False)
            selection, selection_hash = semantic._freeze_plan(selection)
            verify_implementation(expected_code)
            reference.write_new_json(selection_path, {"schema": "nwl-semantic-discovery-selection-v1",
                                                       "selection_sha256": selection_hash, "selection": selection})
            chosen = selection["selected"]
            print(f"Frozen discovery selection: feature {chosen['feature_index']}; holdout measurement starts now", flush=True)
            result = semantic.validate_semantic_hypothesis(
                runtime, artifact, EXAMPLES, chosen["feature_index"], HYPOTHESIS,
                threshold=chosen["threshold"], injection=chosen["injection"],
                max_delta_l2=protocol["max_delta_l2"], permutation_samples=protocol["permutation_samples"],
                seed=protocol["seed"],
            )
            if result["is_sae_holdout"] is not None:
                raise AssertionError("External SAE training overlap must remain unknown")
        finally:
            after_hash = reference.model_state_sha256(model)
            with torch.no_grad():
                probe_after = runtime._logits(probe)
            restoration = {
                "model_state_sha256_before": before["model_state"], "model_state_sha256_after": after_hash,
                "model_parameters_and_buffers_identical": before["model_state"] == after_hash,
                "hooks_restored": reference.hook_state(model) == before["hooks"],
                "revision_unchanged": runtime.revision == before["revision"],
                "history_unchanged": workspace.history() == before["history"],
                "workspace_patch_unchanged": reference.patch_state(workspace) == before["patch"],
                "gradient_flags_unchanged": [parameter.requires_grad for parameter in model.parameters()] == before["gradient_flags"],
                "training_modes_unchanged": [module.training for module in model.modules()] == before["training_modes"],
                "probe_logits_identical": bool(torch.equal(probe_before, probe_after)),
                "source_files_unchanged": reference.prepare_inputs(cache, False) == sources,
                "artifact_files_unchanged": {path.name: reference.file_sha256(path) for path in artifact.iterdir()} == artifact_hashes,
            }
            checks = [value for value in restoration.values() if type(value) is bool]
            if not all(checks):
                raise AssertionError(f"Semantic study restoration failed: {restoration}")
        verify_implementation(expected_code)
        return {"nwl_version": __version__, "selection": selection, "selection_sha256": selection_hash,
                "semantic_result": result, "restoration": restoration,
                "artifact_manifest": manifest, "measurement_wall_seconds": time.monotonic() - started,
                "process_peak_rss_bytes": reference.peak_rss_bytes()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Download only missing immutable pinned files")
    args = parser.parse_args()
    if args.cache_dir.expanduser().is_symlink() or args.output.expanduser().is_symlink():
        parser.error("Cache and output must not be symbolic links")
    cache, output = args.cache_dir.expanduser().resolve(), args.output.expanduser().resolve()
    if cache == ROOT or ROOT in cache.parents:
        parser.error("Keep downloaded assets outside the checkout")
    if output == cache or any(output.is_relative_to(cache / folder) for folder in ("gpt2", "external-sae")):
        parser.error("Output must be separate from pinned source directories")
    protocol_path = output.with_name(output.stem + "-predeclared.json")
    selection_path = output.with_name(output.stem + "-selection.json")
    if any(path.exists() or path.is_symlink() for path in (output, protocol_path, selection_path)):
        parser.error("Summary and its predeclared/selection sidecars must all be new paths")
    os.environ.update(NWL_DEVICE="cpu", NWL_MAX_RUNTIME_PARAMETERS="160000000", NWL_MEMORY_BUDGET_MB="4096",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(ROOT))
    from neural_weight_lab import interpretability as ip
    sources, code = reference.prepare_inputs(cache, args.download), implementation_identity()
    protocol = predeclared_protocol()
    predeclared = {"schema": "nwl-semantic-reference-predeclared-v1", "protocol": protocol,
                  "protocol_sha256": ip._digest(protocol), "source_files": sources,
                  "implementation_files_sha256": code}
    reference.write_new_json(protocol_path, predeclared)
    report = {
        "schema": "nwl-semantic-reference-v1", "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "predeclared": predeclared, "model_repository": reference.MODEL_REPOSITORY,
        "model_revision": reference.MODEL_REVISION, "sae_repository": reference.SAE_REPOSITORY,
        "sae_revision": reference.SAE_REVISION,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {name: importlib.metadata.version(name)
                                     for name in ("torch", "transformers", "safetensors", "numpy")},
                        "device": "cpu", "dtype": "float32", "torch_threads": 2,
                        "planning_memory_budget_mib": 4096},
        "limitations": [
            "Author-supplied valence labels and selected adjectives are not randomized or representative population samples.",
            "The input embedding-stream feature may discriminate final tokens, subwords, or positions rather than sentiment.",
            "Punctuation continuation log probabilities do not measure sentiment accuracy or a separate preserved ability.",
            "The raw Hugging Face mapping and absence of prepended BOS are explicit; original SAE training execution is unverified.",
            "Numerical framework alignment in a separate experiment does not establish this artifact's original training loader.",
            "Both SAE and base-model pretraining overlap are unknown; the holdout is separate from this discovery selection only.",
            "One random direction is a comparison control, not a null distribution for causal specificity.",
            "All outcomes and candidate summaries are retained; there is no holdout-based feature or dose search.",
            "Pretrained weights and source configurations are not redistributed; source attribution is recorded in the external-SAE reference.",
        ],
    }
    try:
        report["measurement"] = run_measurement(cache, sources, code, protocol, selection_path)
        verify_implementation(code)
        report.update(status="completed", implementation_files_unchanged=True)
    except (ValueError, RuntimeError, AssertionError, MemoryError, OSError) as exc:
        report.update(status="blocked", error={"type": type(exc).__name__, "message": str(exc)},
                      holdout_exposure_status="Unknown or partial after failure; these inputs are not certified fresh for a retry")
        if selection_path.is_file():
            report["completed_discovery_selection"] = json.loads(selection_path.read_text(encoding="utf-8"))
        reference.write_new_json(output, report)
        print(f"Blocked semantic study recorded at {output}: {exc}", file=sys.stderr)
        return 1
    reference.write_new_json(output, report)
    print(f"Completed semantic study written to {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
