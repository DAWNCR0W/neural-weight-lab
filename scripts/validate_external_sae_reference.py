"""Bounded, reproducible GPT-2 + external SAE integration measurement.

Downloads require --download. Every input is pinned by revision, size and
SHA-256; model loading is always local-only. This validates conversion and the
observed effects of a declared hook mapping, not TransformerLens equivalence,
feature meaning, SAE training-data independence, or an ability improvement.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
import urllib.request
import uuid


ROOT = Path(__file__).resolve().parents[1]
MODEL_REPOSITORY = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SAE_REPOSITORY = "chanind/sae-lens-upload-demo"
SAE_REVISION = "6544cd0850f3da0c0e57a746b815fec922acebe2"
SAE_SUBDIRECTORY = "blocks.0.hook_resid_pre"
ORIGINAL_SAE_REPOSITORY = "jbloom/GPT2-Small-SAEs-Reformatted"
ORIGINAL_SAE_REVISION = "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9"
SOURCE_IMPLEMENTATION_REVISION = "16f5346208e084f518d362de2804f1918735d87e"
MODULE = "transformer.drop"
IMPLEMENTATION_FILES = (
    "neural_weight_lab/runtime.py", "neural_weight_lab/tensors.py",
    "neural_weight_lab/interpretability.py", "neural_weight_lab/sae_adapters.py",
    "scripts/validate_external_sae_reference.py",
)

# Sizes and hashes were verified against the pinned public files. For large
# files, SHA-256 also matches the official Hugging Face API's LFS object ID.
MODEL_FILES = {
    "model.safetensors": (548105171, "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"),
    "config.json": (665, "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4"),
    "generation_config.json": (124, "ed0b32ac72c0f5f44a719abb2d7786ea5146c871f83717b7f2018065954de02b"),
    "tokenizer.json": (1355256, "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"),
    "tokenizer_config.json": (26, "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f"),
    "vocab.json": (1042301, "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"),
    "merges.txt": (456318, "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"),
}
SAE_FILES = {
    "cfg.json": (520, "da2bd812bc9d9b5aeed5a2f13027b1aa3a012d411e98c6540abbdde8d6057a3a"),
    "sae_weights.safetensors": (151096640, "0f59f9b8baa40b8ae042b731f801b41115e3aea38bb12d9ec304fd323e32c0a5"),
}

# Authored for this integration check. No external benchmark text is copied.
# These were not used to fit or select this SAE, but its training overlap is
# unknown, so they must not be called an independently established holdout.
EXAMPLES = [
    {"prompt": "The ceramic cup was placed beside the", "target": " plate."},
    {"prompt": "A small rover stopped when its battery became", "target": " empty."},
    {"prompt": "The librarian sorted the returned books by", "target": " title."},
    {"prompt": "After the rain, the narrow path was covered in", "target": " mud."},
]


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def implementation_identity():
    return {name: file_sha256(ROOT / name) for name in IMPLEMENTATION_FILES}


def verify_implementation(expected):
    try:
        current = implementation_identity()
    except OSError as exc:
        raise ValueError("Relevant source code became unreadable during execution; this is not a fixed-code run") from exc
    if current != expected:
        raise ValueError("Relevant source code changed during execution; this is not a fixed-code run")


def verify(path, size, sha256):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing, nonregular, or incorrectly sized pinned file: {path}")
    observed = file_sha256(path)
    if observed != sha256:
        raise ValueError(f"SHA-256 mismatch for {path}; cached files are never overwritten")
    return {"bytes": size, "sha256": observed}


def download_file(url, target, size, sha256):
    """Stream one explicitly authorized fixed URL; atomically publish new only."""
    if target.exists() or target.is_symlink():
        return verify(target, size, sha256)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".download-", delete=False) as stream:
            temporary = Path(stream.name)
            digest, length = hashlib.sha256(), 0
            with urllib.request.urlopen(url, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    length += len(chunk)
                    if length > size:
                        raise ValueError("Download exceeds pinned file size")
                    stream.write(chunk)
                    digest.update(chunk)
            if length != size or digest.hexdigest() != sha256:
                raise ValueError("Downloaded content does not match the immutable pin")
        # Hard-link publication cannot replace a file created by another process.
        os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return verify(target, size, sha256)


def prepare_inputs(cache, download):
    fingerprints = {}
    groups = (("gpt2", MODEL_REPOSITORY, MODEL_REVISION, "", MODEL_FILES),
              ("external-sae", SAE_REPOSITORY, SAE_REVISION, SAE_SUBDIRECTORY + "/", SAE_FILES))
    for folder, repository, revision, prefix, files in groups:
        directory = cache / folder
        if directory.is_symlink():
            raise ValueError("Source cache directories must not be symbolic links")
        directory.mkdir(parents=True, exist_ok=True)
        fingerprints[folder] = {}
        for name, (size, sha256) in files.items():
            target = directory / name
            if download and not target.exists():
                print(f"Downloading pinned {repository}/{prefix}{name}", flush=True)
                url = f"https://huggingface.co/{repository}/resolve/{revision}/{prefix}{name}"
                item = download_file(url, target, size, sha256)
            else:
                item = verify(target, size, sha256)
            fingerprints[folder][name] = item
        # Extra model files can change tokenizer/checkpoint loading semantics.
        extras = {path.name for path in directory.iterdir()} - set(files)
        if extras:
            raise ValueError(f"Pinned source directory contains unexpected files: {sorted(extras)}")
    return fingerprints


def model_state_sha256(model):
    """Fingerprint all parameters/buffers without allocating a model-sized copy."""
    import torch
    digest = hashlib.sha256()
    tensors = list(model.named_parameters(remove_duplicate=False))
    tensors.extend(model.named_buffers(remove_duplicate=False))
    for name, tensor in sorted(tensors):
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        view = memoryview(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
        for offset in range(0, len(view), 1024 * 1024):
            digest.update(view[offset:offset + 1024 * 1024])
    return digest.hexdigest()


def hook_state(model):
    return {name: [list(module._forward_hooks), list(module._forward_pre_hooks), list(module._backward_hooks)]
            for name, module in model.named_modules()}


def patch_state(workspace):
    state = workspace.patch()
    state.pop("created_at", None)
    return state


def peak_rss_bytes():
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except ImportError:
        return None


def run_measurement(cache, source_hashes):
    import torch
    from safetensors.torch import load_file
    from torch.nn import functional as functional
    from neural_weight_lab import __version__
    from neural_weight_lab import interpretability as ip
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.sae_adapters import import_saelens
    from neural_weight_lab.tensors import TensorWorkspace

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.manual_seed(0)
    started = time.monotonic()
    with TensorWorkspace(cache / "gpt2") as workspace:
        runtime = ResearchRuntime(workspace)
        model = runtime._ensure_model()
        before = {"model_state_sha256": model_state_sha256(model), "hooks": hook_state(model),
                  "revision": runtime.revision, "history": workspace.history(), "patch": patch_state(workspace)}
        probe_ids = torch.tensor([ip._prompt_ids(runtime, "hello")], dtype=torch.long)
        with torch.no_grad():
            before_logits = runtime._logits(probe_ids).detach().clone()
        artifact = cache / "external-sae-imports" / uuid.uuid4().hex
        imported = import_saelens(
            runtime, cache / "external-sae", artifact, MODULE,
            f"https://huggingface.co/{SAE_REPOSITORY}", SAE_REVISION,
            # The modern config repository has no declared license. The weights
            # match the MIT-labelled original byte for byte, recorded separately.
            "unknown", probe_prompt="hello",
        )
        artifact_before = {path.name: file_sha256(path) for path in artifact.iterdir()}
        try:
            manifest, converted, layer = ip.load_sae(runtime, artifact)
            values = torch.cat([ip._capture_prompt(runtime, layer, row["prompt"])[0] for row in EXAMPLES])
            source = load_file(str(cache / "external-sae" / "sae_weights.safetensors"), device="cpu")
            with torch.no_grad():
                # Independent implementation of the pinned source formula;
                # neither call uses the adapter's conversion or forward helper.
                expected_features = functional.relu(functional.linear(
                    values - source["b_dec"], source["W_enc"].T, source["b_enc"]))
                expected_reconstruction = functional.linear(
                    expected_features, source["W_dec"].T, source["b_dec"])
                actual_features, actual_reconstruction = ip._sae_forward(converted, values)
                torch.testing.assert_close(actual_features, expected_features, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(actual_reconstruction, expected_reconstruction, rtol=1e-5, atol=1e-5)
            parity = {
                "reference": "Independent torch.nn.functional.linear implementation of pinned SAELens formula",
                "upstream_package_executed": False,
                "activation_shape": list(values.shape), "features_shape": list(actual_features.shape),
                "feature_max_absolute_error": float((actual_features - expected_features).abs().max()),
                "reconstruction_max_absolute_error": float((actual_reconstruction - expected_reconstruction).abs().max()),
                "comparison_rtol": 1e-5, "comparison_atol": 1e-5,
                "feature_index": 0, "feature_zero_activations": actual_features[:, 0].tolist(),
            }
            # Both scale values are prespecified; no feature was selected by its
            # observed effect. Each run replaces only the last prompt position.
            scale_one = ip.evaluate_sae(runtime, artifact, EXAMPLES, feature_index=0, feature_scale=1)
            scale_zero = ip.evaluate_sae(runtime, artifact, EXAMPLES, feature_index=0, feature_scale=0)
            if any(row["feature_score_change"] != 0 for row in scale_one["behavior"]["examples"]):
                raise AssertionError("Scale one did not preserve the baseline score exactly")
            independent_scale_zero_scores = []
            for row in EXAMPLES:
                position = len(ip._prompt_ids(runtime, row["prompt"])) - 1

                def source_component_ablation(value):
                    features = functional.relu(functional.linear(
                        value[0, position] - source["b_dec"], source["W_enc"].T, source["b_enc"]))
                    changed = value.clone()
                    changed[0, position] = value[0, position] - features[0] * source["W_dec"][0]
                    return changed

                independent_scale_zero_scores.append(ip._score_with(runtime, layer, row, source_component_ablation))
            imported_scale_zero_scores = [row["feature_score"] for row in scale_zero["behavior"]["examples"]]
            torch.testing.assert_close(torch.tensor(imported_scale_zero_scores),
                                       torch.tensor(independent_scale_zero_scores), rtol=1e-5, atol=1e-5)
            parity["residual_preserving_ablation_score_max_absolute_error"] = max(
                abs(left - right) for left, right in zip(imported_scale_zero_scores, independent_scale_zero_scores))
            exact_no_op_logits = []
            for row in EXAMPLES:
                ids = torch.tensor([ip._prompt_ids(runtime, row["prompt"])], dtype=torch.long)

                def scale_one_transform(value):
                    features, _ = ip._sae_forward(converted, value[0, -1])
                    changed = value.clone()
                    changed[0, -1] = value[0, -1] + (1.0 - 1.0) * features[0] * converted["W_dec"][0]
                    return changed

                with torch.no_grad():
                    baseline = runtime._logits(ids)
                    intervened = ip._hooked(runtime, layer, lambda: runtime._logits(ids), scale_one_transform)
                exact_no_op_logits.append(bool(torch.equal(baseline, intervened)))
            if not all(exact_no_op_logits):
                raise AssertionError("Scale one changed prompt logits")
            reconstruction = {key: value for key, value in scale_zero["reconstruction"].items()
                              if key not in {"feature_activation_fraction", "feature_mean_activation"}}
        finally:
            after_state = model_state_sha256(model)
            with torch.no_grad():
                after_logits = runtime._logits(probe_ids)
            restoration = {
                "model_state_sha256_before": before["model_state_sha256"],
                "model_state_sha256_after": after_state,
                "model_parameters_and_buffers_identical": after_state == before["model_state_sha256"],
                "hooks_restored": hook_state(model) == before["hooks"],
                "remaining_forward_hooks": sum(len(module._forward_hooks) for module in model.modules()),
                "revision_before": before["revision"], "revision_after": runtime.revision,
                "revision_unchanged": runtime.revision == before["revision"],
                "history_unchanged": workspace.history() == before["history"],
                "workspace_patch_unchanged": patch_state(workspace) == before["patch"],
                "probe_logits_identical": bool(torch.equal(before_logits, after_logits)),
                "source_files_unchanged": prepare_inputs(cache, False) == source_hashes,
                "imported_artifact_files_unchanged": artifact_before == {
                    path.name: file_sha256(path) for path in artifact.iterdir()},
            }
            required = ("model_parameters_and_buffers_identical", "hooks_restored", "revision_unchanged",
                        "history_unchanged", "workspace_patch_unchanged", "probe_logits_identical",
                        "source_files_unchanged", "imported_artifact_files_unchanged")
            if not all(restoration[key] for key in required):
                raise AssertionError(f"Restoration check failed: {restoration}")
        if scale_zero["is_sae_holdout"] is not None or scale_one["is_sae_holdout"] is not None:
            raise AssertionError("External training overlap must remain unknown")
        print(f"Imported artifact: {artifact}", flush=True)
        return {
            "nwl_version": __version__,
            "executable_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "checkpoint_tensor_elements": workspace.summary()["parameters"],
            "runtime_provenance": runtime.provenance(),
            "artifact_manifest": manifest, "import_resource_estimate": imported["resource_estimate"],
            "numerical_parity": parity, "reconstruction": reconstruction,
            "feature_scale_one": scale_one["behavior"], "feature_scale_zero": scale_zero["behavior"],
            "feature_scale_one_prompt_logits_exact": exact_no_op_logits,
            "is_sae_holdout": scale_zero["is_sae_holdout"],
            "training_overlap_status": scale_zero["training_overlap_status"],
            "restoration": restoration, "measurement_wall_seconds": time.monotonic() - started,
            "process_peak_rss_bytes": peak_rss_bytes(),
        }


def write_new_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".summary-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Pinned files outside the git checkout")
    parser.add_argument("--output", type=Path, required=True, help="New JSON summary path; never overwritten")
    parser.add_argument("--download", action="store_true", help="Explicitly download missing immutable public files")
    args = parser.parse_args()
    args.output = args.output.expanduser()
    args.cache_dir = args.cache_dir.expanduser()
    if args.output.exists() or args.output.is_symlink():
        parser.error("--output must be new")
    if args.cache_dir.is_symlink():
        parser.error("--cache-dir must not be a symbolic link")
    cache = args.cache_dir.expanduser().resolve()
    if cache == ROOT or ROOT in cache.parents:
        parser.error("Keep downloaded model/SAE assets outside the git checkout")
    args.output = args.output.resolve()
    if args.output == cache or any(args.output.is_relative_to(cache / folder) for folder in ("gpt2", "external-sae")):
        parser.error("--output must be separate from the cache root and pinned model/SAE source directories")
    # All execution uses local files even when explicit download was authorized.
    os.environ.update(NWL_DEVICE="cpu", NWL_MAX_RUNTIME_PARAMETERS="160000000",
                      NWL_MEMORY_BUDGET_MB="4096", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(ROOT))
    sources = prepare_inputs(cache, args.download)
    report = {
        "schema": "nwl-external-sae-reference-v1",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Real pretrained artifact integration and numerical conversion check; not an ability benchmark",
        "source_files": sources,
        "model": {"repository": MODEL_REPOSITORY, "revision": MODEL_REVISION, "declared_license": "MIT"},
        "sae": {
            "repository": SAE_REPOSITORY, "revision": SAE_REVISION, "subdirectory": SAE_SUBDIRECTORY,
            "original_weights_repository": ORIGINAL_SAE_REPOSITORY,
            "original_weights_revision": ORIGINAL_SAE_REVISION,
            "original_weights_declared_license": "MIT",
            "weights_attribution_basis": "Exact SHA-256 equality with the MIT-labelled original repository",
            "modern_config_license": "undocumented; no blanket MIT assertion for the config",
            "reference_implementation_revision": SOURCE_IMPLEMENTATION_REVISION,
        },
        "declared_binding": {"source_hook": "blocks.0.hook_resid_pre", "runtime_module": MODULE,
                             "status": "user_declared_shape_checked", "framework_equivalence_verified": False},
        "limitations": [
            "TransformerLens weight centering, folding and activation equivalence were not verified.",
            "Source config declares prepend_bos=true; this runtime does not prepend BOS to nonempty prompts.",
            "Four authored inputs have unknown overlap with external SAE and base-model training data.",
            "Feature zero is a prespecified coordinate with no verified semantic label.",
            "Behavior measures mean teacher-forced target-token log probability, not general capability.",
            "Replacement affects only the last prompt position, not subsequent target positions.",
            "No source configurations, pretrained weights or external dataset text are redistributed.",
        ],
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {name: importlib.metadata.version(name)
                                     for name in ("torch", "transformers", "safetensors", "numpy")},
                        "device": "cpu", "dtype": "float32", "torch_threads": 2,
                        "max_runtime_parameters": 160000000, "planning_memory_budget_mib": 4096},
        "implementation_files_sha256": implementation_identity(),
    }
    try:
        report["measurement"] = run_measurement(cache, sources)
        verify_implementation(report["implementation_files_sha256"])
        report["implementation_files_unchanged"] = True
        report["status"] = "completed"
    except (ValueError, RuntimeError, AssertionError, MemoryError) as exc:
        # A bounded incompatibility is evidence too; never change pins, input
        # definitions, semantics, or resource limits to obtain a favorable run.
        report.update(status="blocked", error={"type": type(exc).__name__, "message": str(exc)},
                      source_files_unchanged=prepare_inputs(cache, False) == sources)
        write_new_json(args.output, report)
        print(f"Blocked reference recorded at {args.output}: {exc}", file=sys.stderr)
        return 1
    write_new_json(args.output, report)
    print(f"Completed reference written to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
