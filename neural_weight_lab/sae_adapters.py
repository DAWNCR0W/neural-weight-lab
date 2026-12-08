"""Explicit, bounded import of SAELens standard/ReLU inference checkpoints.

This adapter reads local JSON and SafeTensors only. It never guesses missing
legacy normalization settings, downloads weights, or executes source code.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
from urllib.parse import urlsplit
import uuid

from . import interpretability as ip
from .runtime import _torch

EXTERNAL_SAE_SCHEMA = "nwl-external-sae-v1"
ADAPTER = "saelens-standard-relu-v1"
MAX_SOURCE_CONFIG_BYTES = 1_048_576
MAX_EXTERNAL_WEIGHT_BYTES = 256 * 1024 * 1024
MAX_EXTERNAL_FEATURES = 65_536
MAX_EXTERNAL_COORDINATES = 32_000_000
NORMALIZATION = "explicit_source_center_and_unit_scale"
SOURCE_REFERENCE = "https://github.com/decoderesearch/SAELens/tree/16f5346208e084f518d362de2804f1918735d87e"
WARNINGS = [
    "External training examples are unavailable; overlap with evaluation inputs is unknown.",
    "The chosen model and module binding is user-declared. Shape and checkpoint identity checks do not prove equivalence to the source model, preprocessing, or hook.",
    "Feature coordinates are not verified semantic labels; measure reconstruction and behavioral effects on your data.",
]


def _text(value, name, maximum=2048):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum or any(ord(c) < 32 for c in value):
        raise ValueError(f"{name} must be a nonempty bounded single-line string")
    return value


def _source_metadata(source_url, source_revision, license_id):
    source_url = _text(source_url, "source_url")
    parsed = urlsplit(source_url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment):
        raise ValueError("source_url must be a credential-free HTTPS source URL without query or fragment")
    if not isinstance(source_revision, str) or re.fullmatch(r"(?:[a-fA-F0-9]{40}|[a-fA-F0-9]{64})", source_revision) is None:
        raise ValueError("source_revision must be an immutable 40- or 64-digit hexadecimal revision")
    if not isinstance(license_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+ ()-]{0,127}", license_id) is None:
        raise ValueError("license_id must be a bounded declared license identifier; use unknown when not established")
    return {"url": source_url, "revision": source_revision.lower(), "license_id": license_id,
            "metadata_status": "user_declared_not_independently_verified"}


def _read_regular(path, maximum):
    """Read a bounded regular file, refusing links and file changes during read."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("SAE source and artifact files must not be symbolic links")
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
        raise ValueError(f"SAE file must be regular and at most {maximum} bytes")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or opened.st_size > maximum:
            raise ValueError("SAE file changed or exceeds the size budget")
        data = stream.read(opened.st_size + 1)
        after = os.fstat(stream.fileno())
    def signature(value):
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    if (len(data) > maximum or signature(before) != signature(opened) or signature(opened) != signature(after)
            or path.is_symlink() or signature(path.stat()) != signature(after)):
        raise ValueError("SAE file changed while reading")
    return data


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate SAE configuration field: {key}")
        result[key] = value
    return result


def _invalid_number(value):
    raise ValueError(f"Non-finite SAE configuration number: {value}")


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1_048_576), b""):
            digest.update(block)
    return digest.hexdigest()


def _config(data):
    try:
        config = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_invalid_number)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError("Invalid SAE source configuration") from exc
    if not isinstance(config, dict) or config.get("architecture") != "standard":
        raise ValueError("Only an explicit SAELens standard/ReLU architecture is supported")
    if config.get("normalize_activations") != "none":
        raise ValueError("SAELens normalize_activations must explicitly be none; export already-normalized inference weights first")
    if type(config.get("apply_b_dec_to_input")) is not bool:
        raise ValueError("SAELens apply_b_dec_to_input must be an explicit boolean")
    if config.get("dtype") not in {"float32", "torch.float32"}:
        raise ValueError("The SAELens adapter requires explicit float32 source weights")
    if config.get("reshape_activations", "none") != "none":
        raise ValueError("SAE activation reshaping is unsupported")
    for key in ("activation_fn", "activation_fn_str"):
        if key in config and config[key] != "relu":
            raise ValueError("Only ReLU activation is supported")
    if config.get("activation_fn_kwargs", {}) != {}:
        raise ValueError("Parameterized SAE activation functions are unsupported")
    for key in ("finetuning_scaling_factor", "use_error_term"):
        if key in config and config[key] is not False:
            raise ValueError(f"Unsupported SAELens option: {key}")
    metadata = config.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("SAELens metadata must be an object")

    def declared(key):
        if key in config and key in metadata and config[key] != metadata[key]:
            raise ValueError(f"Conflicting SAELens metadata for {key}")
        return metadata.get(key, config.get(key))

    model_name = _text(declared("model_name"), "source model_name")
    hook_name = _text(declared("hook_name"), "source hook_name")
    if declared("hook_head_index") is not None or hook_name.endswith("hook_z"):
        raise ValueError("Head slicing and hook_z reshaping require a separate adapter")
    width = ip._integer(config.get("d_in"), "d_in", 1, ip.MAX_FEATURE_WIDTH)
    features = ip._integer(config.get("d_sae"), "d_sae", 2, MAX_EXTERNAL_FEATURES)
    if width * features > MAX_EXTERNAL_COORDINATES:
        raise ValueError("External SAE dictionary exceeds the coordinate budget")
    return config, {"width": width, "features": features, "apply_b_dec_to_input": config["apply_b_dec_to_input"],
                    "model_name": model_name, "hook_name": hook_name}


def _resources(runtime, width, features, source_bytes):
    base = runtime.resource_estimate()
    # Account for source bytes, two CPU weight copies, and a possible device copy.
    # The forward pass and allocator remain outside this partial planning estimate.
    tensor_bytes = 4 * (2 * width * features + features + 2 * width + 1)
    sample_bytes = 64 * (width + features) * 4
    extra = source_bytes + 3 * tensor_bytes + sample_bytes
    known = base["estimated_known_bytes"] + extra
    if base["budget_bytes"] is not None and known > base["budget_bytes"]:
        raise ValueError("Model and external SAE planning buffers exceed NWL_MEMORY_BUDGET_MB")
    return {"model_estimated_bytes": base["estimated_known_bytes"], "source_file_bytes": source_bytes,
            "converted_sae_tensor_bytes": tensor_bytes, "estimated_sae_buffers_bytes": extra,
            "estimated_known_bytes": known, "budget_bytes": base["budget_bytes"],
            "scope": "Model storage plus source bytes, CPU/conversion/device SAE copies, and bounded feature samples; not peak memory or a memory guarantee."}


def _weights(data, expected):
    from safetensors import SafetensorError
    from safetensors.torch import load
    torch = _torch()
    # Inspect the tiny header before tensor decoding, so unexpected tensors
    # cannot allocate buffers outside the declared dictionary plan.
    if len(data) < 10:
        raise ValueError("Invalid SAE SafeTensors header")
    header_size = int.from_bytes(data[:8], "little")
    if not 2 <= header_size <= min(MAX_SOURCE_CONFIG_BYTES, len(data) - 8):
        raise ValueError("Invalid or oversized SAE SafeTensors header")
    try:
        header = json.loads(data[8:8 + header_size], object_pairs_hook=_unique_object, parse_constant=_invalid_number)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError("Invalid SAE SafeTensors header") from exc
    if not isinstance(header, dict) or set(header) - {"__metadata__"} != set(expected):
        raise ValueError("SAE tensor names do not match the supported schema")
    for key, shape in expected.items():
        item = header[key]
        if (not isinstance(item, dict) or item.get("dtype") != "F32"
                or not isinstance(item.get("shape"), list) or any(type(x) is not int for x in item["shape"])
                or item["shape"] != list(shape)):
            raise ValueError(f"Invalid external SAE dtype or shape for {key}")
        offsets = item.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int or x < 0 for x in offsets)
                or offsets[1] - offsets[0] != math.prod(shape) * 4):
            raise ValueError("Invalid external SAE tensor byte range")
    try:
        weights = load(data)
    except (SafetensorError, ValueError) as exc:
        raise ValueError("Invalid SAE SafeTensors file") from exc
    if set(weights) != set(expected):
        raise ValueError("SAE tensor names do not match the supported schema")
    for key, shape in expected.items():
        value = weights[key]
        if tuple(value.shape) != shape:
            raise ValueError(f"Invalid external SAE shape for {key}")
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError("External SAE weights must be finite float32 tensors")
    return weights


def _float32_runtime(runtime):
    if runtime.provenance()["compute_dtype"] != "float32":
        raise ValueError("The external float32 SAE adapter requires a float32 research runtime")


def import_saelens(runtime, source_directory, destination, module, source_url, source_revision, license_id,
                   *, probe_prompt="", cancel=None):
    """Import explicit standard/ReLU SAELens files and bind them to this workspace.

    An observed module-width match is a structural check. Matching the original
    model, preprocessing, and hook remains the user's declared mapping.
    """
    torch = _torch()
    from safetensors.torch import save_file
    source, destination = Path(source_directory), Path(destination)
    metadata = _source_metadata(source_url, source_revision, license_id)
    if source.is_symlink() or not source.is_dir() or destination.is_symlink() or destination.exists():
        raise ValueError("SAE source must be a real directory and destination must be new")
    ip._check(cancel)
    config_bytes = _read_regular(source / "cfg.json", MAX_SOURCE_CONFIG_BYTES)
    _raw_config, config = _config(config_bytes)
    width, features = config["width"], config["features"]
    weight_path = source / "sae_weights.safetensors"
    if weight_path.is_symlink():
        raise ValueError("SAE source files must not be symbolic links")
    size = weight_path.stat().st_size
    if size > MAX_EXTERNAL_WEIGHT_BYTES:
        raise ValueError("SAE source weights exceed the size budget")
    resources = _resources(runtime, width, features, size)
    layer = ip._module(runtime, module)
    _float32_runtime(runtime)
    identity, revision = ip._identity(runtime), runtime.revision
    # Validate the selected output using the actual model and a prompt-only pass.
    activation, _positions, _length = ip._capture_prompt(runtime, layer, probe_prompt, cancel=cancel)
    if activation.shape[-1] != width:
        raise ValueError("External SAE width does not match the selected module output")
    data = _read_regular(weight_path, size)
    if len(data) != size:
        raise ValueError("SAE source weights changed after resource planning")
    source_hash = hashlib.sha256(data).hexdigest()
    original = _weights(data, {"W_enc": (width, features), "b_enc": (features,),
                               "W_dec": (features, width), "b_dec": (width,)})
    ip._check(cancel)
    centered = config["apply_b_dec_to_input"]
    converted = {"W_enc": original["W_enc"], "b_enc": original["b_enc"], "W_dec": original["W_dec"],
                 "center": original["b_dec"].clone() if centered else torch.zeros(width),
                 "b_dec": torch.zeros(width) if centered else original["b_dec"].clone(),
                 "scale": torch.ones(1)}
    manifest = {
        "schema": EXTERNAL_SAE_SCHEMA, "architecture": "linear_relu", "origin": "external",
        "module": module, "input_width": width, "n_features": features, "model_identity": identity,
        "bound_revision": revision, "normalization": NORMALIZATION, "activation_scope": "last_prompt_token",
        "training": None, "training_overlap_status": "unknown_external_training_data",
        "semantic_status": "unverified_dictionary_features", "warnings": list(WARNINGS),
        "source": {**metadata, "adapter": ADAPTER, "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                   "weights_sha256": source_hash, "config_file": "source_cfg.json",
                   "model_name": config["model_name"], "hook_name": config["hook_name"],
                   "apply_b_dec_to_input": centered, "reference_implementation": SOURCE_REFERENCE},
        "binding": {"status": "user_declared_shape_checked", "probe_prompt_sha256": ip._prompt_fingerprint(runtime, probe_prompt),
                    "measured_module_width": int(activation.shape[-1])},
        "versions": {"torch": torch.__version__},
    }
    if license_id.lower() == "unknown":
        manifest["warnings"].append("The source license has not been established; the declared identifier is unknown.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        staging.mkdir()
        save_file(converted, str(staging / "sae.safetensors"))
        if (staging / "sae.safetensors").stat().st_size > MAX_EXTERNAL_WEIGHT_BYTES:
            raise ValueError("Converted SAE weights exceed the size budget")
        manifest["weights_sha256"] = _file_sha256(staging / "sae.safetensors")
        (staging / "source_cfg.json").write_bytes(config_bytes)
        (staging / "nwl_sae.json").write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        ip._check(cancel)
        if runtime.revision != revision or ip._identity(runtime) != identity:
            raise ValueError("Model changed while importing SAE")
        if destination.exists() or destination.is_symlink():
            raise ValueError("SAE destination appeared during import")
        os.rename(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"artifact_directory": str(destination), "manifest": manifest, "revision": revision,
            "resource_estimate": resources, "warnings": manifest["warnings"],
            "training_overlap_indices": None, "is_sae_holdout": None,
            "interpretation": "Converted a standard ReLU SAE with an explicit user-declared model/module mapping. Numerical conversion and shape checks do not establish semantic validity or training-data independence."}


def load_external_sae(runtime, directory, manifest):
    """Validate the imported schema and its preserved source configuration."""
    directory = Path(directory)
    if directory.is_symlink() or manifest.get("schema") != EXTERNAL_SAE_SCHEMA:
        raise ValueError("Invalid external SAE artifact directory or schema")
    if (manifest.get("origin") != "external" or manifest.get("architecture") != "linear_relu"
            or manifest.get("normalization") != NORMALIZATION or manifest.get("activation_scope") != "last_prompt_token"
            or manifest.get("training") is not None or manifest.get("training_overlap_status") != "unknown_external_training_data"):
        raise ValueError("Unsupported external SAE contract")
    source = manifest.get("source")
    if not isinstance(source, dict) or source.get("adapter") != ADAPTER or source.get("config_file") != "source_cfg.json":
        raise ValueError("Invalid external SAE source provenance")
    _source_metadata(source.get("url"), source.get("revision"), source.get("license_id"))
    for key in ("config_sha256", "weights_sha256"):
        if not isinstance(source.get(key), str) or re.fullmatch(r"[a-f0-9]{64}", source[key]) is None:
            raise ValueError("Invalid external SAE source fingerprint")
    config_bytes = _read_regular(directory / "source_cfg.json", MAX_SOURCE_CONFIG_BYTES)
    if hashlib.sha256(config_bytes).hexdigest() != source["config_sha256"]:
        raise ValueError("External SAE source configuration fingerprint mismatch")
    _raw_config, config = _config(config_bytes)
    width, features = config["width"], config["features"]
    if (type(manifest.get("input_width")) is not int or type(manifest.get("n_features")) is not int
            or manifest.get("input_width") != width or manifest.get("n_features") != features
            or source.get("apply_b_dec_to_input") is not config["apply_b_dec_to_input"]
            or source.get("model_name") != config["model_name"] or source.get("hook_name") != config["hook_name"]):
        raise ValueError("External SAE manifest disagrees with its source configuration")
    if type(manifest.get("bound_revision")) is not int or manifest["bound_revision"] < 0:
        raise ValueError("External SAE needs a nonnegative bound_revision")
    binding = manifest.get("binding")
    if (not isinstance(binding, dict) or binding.get("status") != "user_declared_shape_checked"
            or type(binding.get("measured_module_width")) is not int or binding.get("measured_module_width") != width
            or not isinstance(binding.get("probe_prompt_sha256"), str)
            or re.fullmatch(r"[a-f0-9]{64}", binding["probe_prompt_sha256"]) is None):
        raise ValueError("External SAE binding metadata is invalid")
    path = directory / "sae.safetensors"
    size = path.stat().st_size
    if size > MAX_EXTERNAL_WEIGHT_BYTES:
        raise ValueError("External SAE weights exceed the size budget")
    _resources(runtime, width, features, size)
    layer = ip._module(runtime, manifest.get("module"))
    _float32_runtime(runtime)
    if manifest.get("model_identity") != ip._identity(runtime) or manifest["bound_revision"] != runtime.revision:
        raise ValueError("SAE model, tokenizer, precision, or revision does not match the active checkpoint")
    data = _read_regular(path, size)
    if len(data) != size:
        raise ValueError("External SAE weights changed after resource planning")
    if hashlib.sha256(data).hexdigest() != manifest.get("weights_sha256"):
        raise ValueError("SAE weight fingerprint mismatch")
    weights = _weights(data, {"W_enc": (width, features), "b_enc": (features,), "W_dec": (features, width),
                              "b_dec": (width,), "center": (width,), "scale": (1,)})
    zero_name = "b_dec" if config["apply_b_dec_to_input"] else "center"
    if weights["scale"].item() != 1.0 or bool(weights[zero_name].count_nonzero()):
        raise ValueError("Imported SAE must preserve its explicit centering and unit scale")
    return manifest, weights, layer
