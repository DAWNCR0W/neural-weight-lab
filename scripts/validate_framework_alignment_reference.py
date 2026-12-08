"""Run the prespecified offline GPT-2/TransformerLens coordinate protocol.

The input protocol is written before model inference. Existing reports and
protocols are never overwritten, including failed attempts. This execution
checks two named preprocessing profiles, not the unknown training coordinate
system of the externally trained SAE.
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
import time
import zipfile

from validate_external_sae_reference import (
    EXAMPLES, MODEL_REPOSITORY, MODEL_REVISION, ORIGINAL_SAE_REPOSITORY,
    ORIGINAL_SAE_REVISION, SAE_REPOSITORY, SAE_REVISION, SAE_SUBDIRECTORY,
    SOURCE_IMPLEMENTATION_REVISION, file_sha256, peak_rss_bytes, prepare_inputs,
    write_new_json,
)

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_WHEEL_SHA256 = "fd59ab8c08d864d93a48f4e40ad20f437fc903e037e320cfd28c8d3f7a1817ce"
REFERENCE_WHEEL_BYTES = 192023
IMPLEMENTATION_FILES = (
    "neural_weight_lab/framework_alignment.py", "neural_weight_lab/interpretability.py",
    "neural_weight_lab/runtime.py", "neural_weight_lab/tensors.py",
    "scripts/validate_external_sae_reference.py",
    "scripts/validate_framework_alignment_reference.py",
)


def implementation_identity():
    return {name: file_sha256(ROOT / name) for name in IMPLEMENTATION_FILES}


def verify_reference_wheel(wheel):
    import transformer_lens
    if (wheel.is_symlink() or not wheel.is_file() or wheel.stat().st_size != REFERENCE_WHEEL_BYTES
            or file_sha256(wheel) != REFERENCE_WHEEL_SHA256):
        raise ValueError("The reference wheel must match the immutable TransformerLens 2.16.1 pin")
    package = Path(transformer_lens.__file__).resolve().parent
    verified = {}
    with zipfile.ZipFile(wheel) as archive:
        members = [name for name in archive.namelist()
                   if name.startswith("transformer_lens/") and name.endswith(".py")]
        expected = {name.removeprefix("transformer_lens/") for name in members}
        actual = {str(path.relative_to(package)) for path in package.rglob("*.py")}
        if actual != expected:
            raise ValueError("Installed TransformerLens Python file set differs from the pinned wheel")
        for name in members:
            relative = name.removeprefix("transformer_lens/")
            installed = package / relative
            if installed.is_symlink():
                raise ValueError("Installed TransformerLens source must not be a symbolic link")
            sha256 = hashlib.sha256(archive.read(name)).hexdigest()
            if file_sha256(installed) != sha256:
                raise ValueError(f"Installed TransformerLens source differs from its pinned wheel: {relative}")
            verified[relative] = sha256
    return {"filename": "transformer_lens-2.16.1-py3-none-any.whl",
            "bytes": REFERENCE_WHEEL_BYTES, "sha256": REFERENCE_WHEEL_SHA256,
            "installed_python_files_verified": len(verified),
            "source_files_sha256": verified}


def protocol_definition(source_files, implementation_files, reference_wheel):
    from neural_weight_lab import framework_alignment as alignment
    return {
        "schema": "nwl-framework-alignment-reference-protocol-v1",
        "purpose": "Finite-input independent execution and coordinate-map measurement; not an ability benchmark",
        "examples": EXAMPLES,
        "example_provenance": "Four authored v0.3 engineering fixtures reused without outcome-based selection",
        "external_training_overlap": None,
        "source_files": source_files,
        "implementation_files_sha256": implementation_files,
        "reference_wheel_sha256": reference_wheel["sha256"],
        "profiles": alignment.PROFILES,
        "prepend_bos": True,
        "token_identity": "Exact independently produced prompt and target IDs, with separate encoding and no truncation",
        "activation_comparison": "All input positions: raw HF x versus raw TL; x - mean(x) versus centered TL",
        "output_comparison": "All vocabulary log probabilities at every input position, and mean target-token log probability",
        "tolerances": alignment.TOLERANCES,
        "intervention": alignment.INTERVENTION,
        "intervention_coordinate_map": "Raw delta=0.01*e_0; centered delta=delta-mean(delta)",
        "noop": "Identity-clone hooks must preserve raw logits exactly within each framework",
        "bounds": {"max_examples": alignment.MAX_EXAMPLES,
                   "max_tokens_per_example": alignment.MAX_TOKENS_PER_EXAMPLE,
                   "max_total_tokens": alignment.MAX_TOTAL_TOKENS,
                   "max_parameters": alignment.MAX_PARAMETERS, "device": "cpu", "dtype": "float32"},
        "sae_probe": {
            "formula": "features=relu((x-b_dec)@W_enc+b_enc); reconstruction=features@W_dec+b_dec",
            "scope": "All input positions in both explicit coordinate spaces; numerical observations without a fitted pass threshold",
            "comparison": "HF mapped activations versus actual TL activations, and raw versus centered inputs to identical SAE weights",
            "framework_saelens_executed": False,
            "training_space_verified": False,
        },
        "failure_policy": "Keep failed reports; never change fixtures or tolerances based on observed outcomes",
    }


def external_sae_probe(runtime, cache):
    import torch
    from safetensors.torch import load_file
    from neural_weight_lab import framework_alignment as alignment

    cfg = json.loads((cache / "external-sae" / "cfg.json").read_text(encoding="utf-8"))
    if (cfg["hook_name"] != alignment.REFERENCE_HOOK or cfg["prepend_bos"] is not True
            or cfg["normalize_activations"] != "none" or cfg["apply_b_dec_to_input"] is not True
            or cfg["architecture"] != "standard" or cfg["activation_fn_str"] != "relu"):
        raise ValueError("External SAE configuration differs from the prespecified standard ReLU contract")
    weights = load_file(str(cache / "external-sae" / "sae_weights.safetensors"), device="cpu")
    if set(weights) != {"W_enc", "W_dec", "b_enc", "b_dec"}:
        raise ValueError("External SAE weights differ from the four-tensor standard ReLU contract")

    def encode_decode(values):
        features = torch.relu((values - weights["b_dec"]) @ weights["W_enc"] + weights["b_enc"])
        reconstruction = features @ weights["W_dec"] + weights["b_dec"]
        if not torch.isfinite(features).all() or not torch.isfinite(reconstruction).all():
            raise ValueError("External SAE probe produced non-finite values")
        return features, reconstruction

    dependencies = alignment._dependencies()
    encoded = alignment._encode_examples(runtime, EXAMPLES, True)
    before = alignment._state(runtime)
    records = []
    rng_before = torch.random.get_rng_state().clone()
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            for profile in alignment.PROFILES:
                reference, ownership = alignment._build_reference(runtime, profile, True, dependencies)
                try:
                    alignment._check_token_identity(reference, EXAMPLES, encoded, True)
                    rows = []
                    for index, tokens in enumerate(encoded):
                        _, hf_raw = alignment._hf_forward(runtime, tokens, "baseline", None)
                        _, tl_values = alignment._reference_forward(reference, tokens, profile, "baseline", None)
                        hf_values = alignment._coordinate_map(hf_raw, profile)
                        hf_features, hf_reconstruction = encode_decode(hf_values)
                        tl_features, tl_reconstruction = encode_decode(tl_values)
                        raw_features, raw_reconstruction = encode_decode(hf_raw)
                        centered_features, centered_reconstruction = encode_decode(
                            alignment._coordinate_map(hf_raw, "legacy_centered"))
                        rows.append({
                            "example_index": index, "input_positions": len(tokens["input_ids"]),
                            "mapped_activation_max_absolute": alignment._max_absolute(hf_values, tl_values),
                            "hf_vs_reference_features_max_absolute": alignment._max_absolute(hf_features, tl_features),
                            "hf_vs_reference_reconstruction_max_absolute": alignment._max_absolute(hf_reconstruction, tl_reconstruction),
                            "hf_feature_l0_mean": float((hf_features != 0).float().sum(-1).mean()),
                            "reference_feature_l0_mean": float((tl_features != 0).float().sum(-1).mean()),
                            "hf_reconstruction_mse": float((hf_reconstruction - hf_values).square().mean()),
                            "reference_reconstruction_mse": float((tl_reconstruction - tl_values).square().mean()),
                            "raw_vs_centered_features_max_absolute": alignment._max_absolute(raw_features, centered_features),
                            "raw_vs_centered_feature_support_disagreement_fraction": float(
                                ((raw_features > 0) != (centered_features > 0)).float().mean()),
                            "raw_vs_centered_reconstruction_max_absolute": alignment._max_absolute(raw_reconstruction, centered_reconstruction),
                        })
                    records.append({"profile": profile, "ownership": ownership, "examples": rows})
                finally:
                    del reference
    finally:
        unchanged = before == alignment._state(runtime)
        if not unchanged or not torch.equal(rng_before, torch.random.get_rng_state()):
            raise RuntimeError("External SAE comparison did not preserve runtime/RNG state")
    return {"source_cfg": cfg, "formula_reference_revision": SOURCE_IMPLEMENTATION_REVISION,
            "actual_saelens_framework_executed": False,
            "formula_provenance": "Pinned SAELens standard ReLU formula; v0.3 separately measured importer/formula parity",
            "source_training_preprocessing": None,
            "sae_artifact_binding_promoted": False,
            "source_state_and_rng_preserved": unchanged,
            "profiles": records}


def run_measurement(cache):
    import torch
    from neural_weight_lab import framework_alignment as alignment
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    started = time.monotonic()
    with TensorWorkspace(cache / "gpt2") as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        before = alignment._state(runtime)
        result = alignment.verify_framework_alignment(runtime, EXAMPLES, profiles=["raw", "legacy_centered"], prepend_bos=True)
        external = external_sae_probe(runtime, cache)
        if before != alignment._state(runtime):
            raise RuntimeError("Complete reference measurement changed source runtime/workspace state")
        return {"framework_alignment": result, "external_sae_coordinate_probe": external,
                "executable_parameters": sum(value.numel() for value in runtime.model.parameters()),
                "source_state_preserved": True, "elapsed_seconds": time.monotonic() - started,
                "peak_rss_bytes": peak_rss_bytes()}


def previous_attempt(path, reason, current_protocol):
    """Keep an earlier outcome while requiring unchanged scientific choices."""
    from neural_weight_lab import framework_alignment as alignment
    if path is None:
        if reason is not None:
            raise ValueError("A repeat reason requires --previous-attempt")
        return None
    if not isinstance(reason, str) or not 1 <= len(reason) <= 240:
        raise ValueError("An explicit repeat reason is required, with 1 to 240 characters")
    path = path.expanduser()
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("The previous attempt must be a regular JSON report of at most 2 MiB")
    with path.open("rb") as stream:
        data = stream.read(2 * 1024 * 1024 + 1)
    if len(data) > 2 * 1024 * 1024:
        raise ValueError("The previous attempt exceeded its 2 MiB input bound")
    prior = json.loads(data)
    if not isinstance(prior, dict) or prior.get("schema") != "nwl-framework-alignment-reference-v1":
        raise ValueError("Unsupported previous framework alignment report")
    frozen = prior.get("prespecification", {})
    protocol = frozen.get("protocol") if isinstance(frozen, dict) else None
    if not isinstance(protocol, dict) or frozen.get("protocol_sha256") != alignment._json_digest(protocol):
        raise ValueError("Previous attempt protocol identity is inconsistent")
    ignored = {"implementation_files_sha256", "repetition"}
    def choices(value):
        return {key: item for key, item in value.items() if key not in ignored}

    if choices(protocol) != choices(current_protocol):
        raise ValueError("A current-source repetition must preserve all scientific input and tolerance choices")
    return {"reason": reason, "independent_samples_added": 0,
            "report_sha256": hashlib.sha256(data).hexdigest(), "report": prior}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Verified v0.3 model/SAE cache outside this checkout")
    parser.add_argument("--reference-wheel", type=Path, required=True, help="Pinned TransformerLens 2.16.1 wheel used to verify installed code")
    parser.add_argument("--output", type=Path, required=True, help="New report path; a sibling .protocol.json is frozen before inference")
    parser.add_argument("--previous-attempt", type=Path, help="Preserve an earlier report when rerunning after an implementation correction")
    parser.add_argument("--repeat-reason", help="Explicit reason for a current-source repetition; scientific choices must be unchanged")
    args = parser.parse_args()
    for path in (args.cache_dir, args.reference_wheel, args.output):
        if path.expanduser().is_symlink():
            parser.error("Input and output paths must not be symbolic links")
    cache, wheel, output = (path.expanduser().resolve() for path in (args.cache_dir, args.reference_wheel, args.output))
    protocol_path = output.with_suffix(".protocol.json")
    if output.exists() or protocol_path.exists() or output == protocol_path:
        parser.error("Both the report and its sibling protocol must be new")
    if cache == ROOT or ROOT in cache.parents:
        parser.error("Keep model/SAE assets outside the git checkout")
    if output == cache or any(output.is_relative_to(cache / folder) for folder in ("gpt2", "external-sae")):
        parser.error("Reports must be outside the pinned input directories")
    if protocol_path == wheel or output == wheel:
        parser.error("Report paths must be separate from the reference wheel")
    os.environ.update(NWL_DEVICE="cpu", NWL_MAX_RUNTIME_PARAMETERS="160000000",
                      NWL_MEMORY_BUDGET_MB="4096", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled", WANDB_SILENT="true")
    sys.path.insert(0, str(ROOT))
    from neural_weight_lab import framework_alignment as alignment
    source_files = prepare_inputs(cache, False)
    reference_wheel = verify_reference_wheel(wheel)
    code = implementation_identity()
    protocol = protocol_definition(source_files, code, reference_wheel)
    previous = previous_attempt(args.previous_attempt, args.repeat_reason, protocol)
    if previous is not None:
        protocol["repetition"] = {key: previous[key] for key in ("reason", "independent_samples_added", "report_sha256")}
    frozen_at = datetime.now(timezone.utc).isoformat()
    protocol_sha256 = alignment._json_digest(protocol)
    write_new_json(protocol_path, {"frozen_at_utc": frozen_at, "protocol_sha256": protocol_sha256, "protocol": protocol})
    print(f"Frozen protocol {protocol_sha256} at {protocol_path}", flush=True)
    report = {
        "schema": "nwl-framework-alignment-reference-v1",
        "frozen_at_utc": frozen_at,
        "inference_started_at_utc": datetime.now(timezone.utc).isoformat(),
        "prespecification": {"written_before_inference": True, "protocol_sha256": protocol_sha256,
                             "protocol_file_sha256": file_sha256(protocol_path), "protocol": protocol},
        "model": {"repository": MODEL_REPOSITORY, "revision": MODEL_REVISION, "declared_license": "MIT"},
        "sae": {"repository": SAE_REPOSITORY, "revision": SAE_REVISION, "subdirectory": SAE_SUBDIRECTORY,
                "original_weights_repository": ORIGINAL_SAE_REPOSITORY,
                "original_weights_revision": ORIGINAL_SAE_REVISION,
                "original_weights_declared_license": "MIT",
                "modern_config_license": "undocumented; no blanket MIT assertion",
                "external_training_overlap": None},
        "reference_wheel": reference_wheel,
        "previous_attempts": [previous] if previous is not None else [],
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {name: importlib.metadata.version(name) for name in
                                     ("torch", "transformers", "transformer-lens", "numpy", "scipy", "pyarrow",
                                      "tokenizers", "safetensors", "accelerate", "einops")},
                        "device": "cpu", "dtype": "float32", "torch_threads": 2},
        "limitations": [
            "Finite engineering fixtures, not a general model-ability benchmark or proof for every input.",
            "Legacy TransformerLens 2.16.1 is pinned to retain an independent model implementation; current v4 wraps HF.",
            "No external SAE source metadata identifies which weight processing profile was used during training.",
            "No SAE training-space, semantic-feature, training-independence, or universal-edit claim follows from passing.",
            "Raw and centered log probabilities can agree while SAE feature values differ materially.",
            "Actual SAELens execution is not part of this run; the SAE formula is evaluated explicitly.",
        ],
    }
    try:
        report["measurement"] = run_measurement(cache)
        report["implementation_files_unchanged"] = implementation_identity() == code
        report["source_files_unchanged"] = prepare_inputs(cache, False) == source_files
        report["reference_sources_unchanged"] = verify_reference_wheel(wheel) == reference_wheel
        report["prespecification_file_unchanged"] = file_sha256(protocol_path) == report["prespecification"]["protocol_file_sha256"]
        if not all(report[name] for name in ("implementation_files_unchanged", "source_files_unchanged",
                                            "reference_sources_unchanged", "prespecification_file_unchanged")):
            raise ValueError("Reference inputs, source code, or frozen protocol changed during execution")
        report["status"] = "completed" if report["measurement"]["framework_alignment"]["status"] == "passed" else "failed"
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="blocked", error={"type": type(exc).__name__, "message": str(exc)})
    write_new_json(output, report)
    print(f"{report['status'].capitalize()} reference written to {output}", flush=True)
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
