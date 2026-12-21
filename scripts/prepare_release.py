"""Verify built distributions against this checkout and prepare release assets.

Run with Python 3.11+ after python -m build. No project imports or downloads.
"""
from __future__ import annotations

import argparse
import ast
import base64
import binascii
from email.parser import BytesParser
import hashlib
import importlib.util
from pathlib import Path
import re
import sys
import tarfile
import tomllib
import zipfile
import zlib


_BUNDLE_SPEC = importlib.util.spec_from_file_location(
    "nwl_release_evidence", Path(__file__).with_name("publish_reference_evidence.py"))
_BUNDLE_MODULE = importlib.util.module_from_spec(_BUNDLE_SPEC)
_BUNDLE_SPEC.loader.exec_module(_BUNDLE_MODULE)

_ARCHIVE_SPEC = importlib.util.spec_from_file_location(
    "nwl_release_raw_archival", Path(__file__).with_name("archive_reference_artifacts.py"))
_ARCHIVE_MODULE = importlib.util.module_from_spec(_ARCHIVE_SPEC)
_ARCHIVE_SPEC.loader.exec_module(_ARCHIVE_MODULE)

# Resolve sibling scripts for both direct CLI execution and isolated imports.
_SCRIPT_DIRECTORY = str(Path(__file__).resolve().parent)
sys.path.insert(0, _SCRIPT_DIRECTORY)
try:
    from package_workbench_evidence import build_evidence, LOCALES
    import v08_reference_contract as _V08_CONTRACT
    import v09_reference_contract as _V09_CONTRACT
    from runtime_reference_contract import RuntimeReferenceContract

    _LINKED_SPEC = importlib.util.spec_from_file_location(
        "nwl_release_linked_evidence", Path(__file__).with_name("publish_linked_evidence.py"))
    _LINKED_MODULE = importlib.util.module_from_spec(_LINKED_SPEC)
    _LINKED_SPEC.loader.exec_module(_LINKED_MODULE)
finally:
    sys.path.remove(_SCRIPT_DIRECTORY)


V08_SOURCE_ARCHIVE = "docs/evidence/v0.8.0-runtime-source-archive.json"
V08_SOURCE_ARCHIVE_SHA256 = "11a357d3bbee985a106c69b0630dfe03d9a0fa06b18a200835c13a5ab17878b5"
V08_SOURCE_ARCHIVE_BYTES = 940_864
V08_SOURCE_PART_BYTES = 128_000
LAST_PROTOCOL_RELEASE = "0.9.0"


def _read_source_archive(root, manifest_path, version, source_ref, expected_bytes, expected_hash):
    """Reconstruct the exact historical archive from bounded transport parts."""
    root = Path(root)
    manifest = _BUNDLE_MODULE._json(_BUNDLE_MODULE.read_regular(root / manifest_path, 16_384))
    if (not isinstance(manifest, dict) or manifest.get("schema") != "nwl-source-archive-transport-v1"
            or manifest.get("version") != version or manifest.get("source_ref") != source_ref
            or manifest.get("encoding") != "gzip-base64-parts"
            or manifest.get("archive") != {"bytes": expected_bytes, "sha256": expected_hash}):
        raise ValueError(f"The immutable v{version} source archive identity changed")
    entries, compressed = manifest.get("parts"), bytearray()
    if not isinstance(entries, list) or not 1 <= len(entries) <= 16:
        raise ValueError("Historical source transport requires bounded ordered parts")
    required = {manifest_path}
    for index, entry in enumerate(entries, 1):
        expected_name = manifest_path.removesuffix(".json") + f".part{index:02d}.json"
        if (not isinstance(entry, dict) or entry.get("path") != expected_name
                or type(entry.get("bytes")) is not int or not 1 <= entry["bytes"] <= V08_SOURCE_PART_BYTES):
            raise ValueError("Invalid historical source transport part")
        content = _BUNDLE_MODULE.read_regular(_BUNDLE_MODULE.safe_child(root, expected_name), V08_SOURCE_PART_BYTES)
        if len(content) != entry["bytes"] or _BUNDLE_MODULE.digest(content) != entry.get("sha256"):
            raise ValueError(f"An immutable v{version} source archive part changed")
        part = _BUNDLE_MODULE._json(content)
        if (not isinstance(part, dict) or part.get("schema") != "nwl-source-archive-gzip-part-v1"
                or type(part.get("index")) is not int or part["index"] != index
                or not isinstance(part.get("data"), str) or len(part["data"]) > 120_000):
            raise ValueError("Invalid historical source transport encoding")
        try:
            decoded = base64.b64decode(part["data"], validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Invalid historical source transport base64") from exc
        if not decoded or len(decoded) > 90_000:
            raise ValueError("Historical source transport chunk exceeds its bound")
        compressed.extend(decoded)
        required.add(expected_name)
    if manifest.get("compressed") != {"bytes": len(compressed), "sha256": _BUNDLE_MODULE.digest(compressed)}:
        raise ValueError("Historical source transport compressed identity changed")
    decoder = zlib.decompressobj(wbits=31)
    try:
        archive_bytes = decoder.decompress(compressed, expected_bytes + 1)
    except zlib.error as exc:
        raise ValueError("Invalid historical source transport gzip") from exc
    if (len(archive_bytes) != expected_bytes or not decoder.eof
            or decoder.unconsumed_tail or decoder.unused_data
            or _BUNDLE_MODULE.digest(archive_bytes) != expected_hash):
        raise ValueError(f"The immutable v{version} source archive changed")
    return archive_bytes, required



def read_v08_source_archive(root):
    return _read_source_archive(root, V08_SOURCE_ARCHIVE, "0.8.0", "v0.8.0",
                                V08_SOURCE_ARCHIVE_BYTES, V08_SOURCE_ARCHIVE_SHA256)


V09_ATTEMPT01_ARCHIVE = "docs/evidence/v0.9.0-attempt01-source-archive.json"
V09_ATTEMPT01_COMMIT = "8bf3b2125268f0a3b0a5d3fe9a1af65660454804"
V09_ATTEMPT01_BYTES = 1_020_407
V09_ATTEMPT01_SHA256 = "9908057f56539fdf5a603f6720926282ac166a7acfa870386b443740f1db7a92"


def verify_v09_attempt01_history(root):
    """Verify the exact earlier source freeze and immutable observed records."""
    root = Path(root)
    content, required = _read_source_archive(root, V09_ATTEMPT01_ARCHIVE, "0.9.0",
        V09_ATTEMPT01_COMMIT, V09_ATTEMPT01_BYTES, V09_ATTEMPT01_SHA256)
    archive = _BUNDLE_MODULE._json(content)
    if (archive.get("schema") != "nwl-retained-runtime-source-v1"
            or archive.get("version") != "0.9.0" or archive.get("source_ref") != V09_ATTEMPT01_COMMIT):
        raise ValueError("Historical v0.9 attempt01 source identity is invalid")
    for name, expected in archive["records"].items():
        retained = _BUNDLE_MODULE.read_regular(_BUNDLE_MODULE.safe_child(root, name))
        if len(retained) != expected["bytes"] or _BUNDLE_MODULE.digest(retained) != expected["sha256"]:
            raise ValueError("An immutable v0.9 attempt01 observation changed: " + name)
        required.add(name)
    sources = {}
    for name, entry in archive["files"].items():
        value = entry["content"].encode("utf-8")
        if len(value) != entry["bytes"] or _BUNDLE_MODULE.digest(value) != entry["sha256"]:
            raise ValueError("A retained v0.9 attempt01 source changed: " + name)
        sources[name] = entry["sha256"]
    if len(sources) != 45:
        raise ValueError("The complete v0.9 attempt01 inventory must remain available")
    historical = RuntimeReferenceContract("0.9.0", "v09",
        str(root / "docs/evidence/v0.9.0-attempt01-runtime-predeclaration.json"), _V09_CONTRACT.SCRIPT_FILES,
        attempt="runtime-reference-attempt01")
    for model in _V09_CONTRACT.MODELS:
        name = f"docs/evidence/v0.9.0-attempt01-runtime-{model}.json"
        record = _BUNDLE_MODULE._json(_BUNDLE_MODULE.read_regular(root / name))
        if record.get("model_key") != model or record.get("plan", {}).get("source_code_sha256") != sources:
            raise ValueError("A historical v0.9 record differs from its original complete source freeze")
        historical.verify_record(record, None)
    manifest, _ = _ARCHIVE_MODULE.validate_manifest(
        root / "docs/evidence/v0.9.0-attempt01-workflow-artifacts.json", "0.9.0")
    _ARCHIVE_MODULE.validate_source_recovery(
        root / "docs/evidence/v0.9.0-attempt01-runtime-source-recovery.json", manifest, sources)
    return required


V09_ATTEMPT02_ARCHIVE = "docs/evidence/v0.9.0-attempt02-source-archive.json"
V09_RELEASE_COMMIT = "28da4e5f24a8ef1b5c3ca42c99f14decbac82078"
V09_ATTEMPT02_BYTES = 1_040_906
V09_ATTEMPT02_SHA256 = "bad8d25528d9674b9e68f1c3017951d46f99d3805b4d8e23c0a66d1e7e57b2a6"


def verify_v09_attempt02_history(root):
    """Verify the published v0.9.0 run against its frozen sources and records."""
    root = Path(root)
    content, required = _read_source_archive(root, V09_ATTEMPT02_ARCHIVE, "0.9.0",
        V09_RELEASE_COMMIT, V09_ATTEMPT02_BYTES, V09_ATTEMPT02_SHA256)
    archive = _BUNDLE_MODULE._json(content)
    if (archive.get("schema") != "nwl-retained-runtime-source-v1"
            or archive.get("version") != "0.9.0" or archive.get("source_ref") != V09_RELEASE_COMMIT):
        raise ValueError("Historical v0.9 attempt02 source identity is invalid")
    for name, expected in archive["records"].items():
        retained = _BUNDLE_MODULE.read_regular(_BUNDLE_MODULE.safe_child(root, name))
        if len(retained) != expected["bytes"] or _BUNDLE_MODULE.digest(retained) != expected["sha256"]:
            raise ValueError("An immutable v0.9 attempt02 observation changed: " + name)
        required.add(name)
    sources = {}
    for name, entry in archive["files"].items():
        value = entry["content"].encode("utf-8")
        actual = _BUNDLE_MODULE.digest(value)
        if len(value) != entry["bytes"] or actual != entry["sha256"]:
            raise ValueError("A retained v0.9 attempt02 source changed: " + name)
        sources[name] = actual
    if len(sources) != 45:
        raise ValueError("The complete v0.9 attempt02 inventory must remain available")
    historical = RuntimeReferenceContract("0.9.0", "v09",
        str(root / _V09_CONTRACT.DECLARATION), _V09_CONTRACT.SCRIPT_FILES,
        attempt=_V09_CONTRACT.ATTEMPT)
    for model in _V09_CONTRACT.MODELS:
        name = f"docs/evidence/v0.9.0-runtime-{model}.json"
        record = _BUNDLE_MODULE._json(_BUNDLE_MODULE.read_regular(root / name))
        if record.get("model_key") != model or record.get("plan", {}).get("source_code_sha256") != sources:
            raise ValueError("A v0.9 attempt02 record differs from its original complete source freeze")
        historical.verify_record(record)
    return required


def verify_v08_history(root, *, archived=False):
    """Keep completed and failed v0.8 provenance valid without relabeling it."""
    root = Path(root)
    evidence_root = root / "docs" / "evidence"
    required, preserved = set(), None
    if archived:
        archive_bytes, transport_files = read_v08_source_archive(root)
        archive = _BUNDLE_MODULE._json(archive_bytes)
        if (archive.get("schema") != "nwl-retained-runtime-source-v1"
                or archive.get("version") != "0.8.0" or archive.get("source_ref") != "v0.8.0"):
            raise ValueError("Historical v0.8 source identity is invalid")
        required.update(transport_files)
        for name, expected in archive["records"].items():
            content = _BUNDLE_MODULE.read_regular(_BUNDLE_MODULE.safe_child(root, name))
            if len(content) != expected["bytes"] or _BUNDLE_MODULE.digest(content) != expected["sha256"]:
                raise ValueError("An immutable v0.8 evidence record changed: " + name)
            required.add(name)
        preserved = {}
        for name, entry in archive["files"].items():
            content = entry["content"].encode("utf-8")
            if len(content) != entry["bytes"] or _BUNDLE_MODULE.digest(content) != entry["sha256"]:
                raise ValueError("An archived v0.8 source file changed: " + name)
            preserved[name] = content

    retained_bytes = _BUNDLE_MODULE.read_regular(evidence_root / "v0.8.0-local-attempt01-gpt2.json")
    retained = _BUNDLE_MODULE._json(retained_bytes)
    differences = _BUNDLE_MODULE._json(_BUNDLE_MODULE.read_regular(
        evidence_root / "v0.8.0-local-attempt01-source-differences.json"))
    if (retained.get("status") != "failed" or differences.get("status") != "failed"
            or differences.get("summary_sha256") != _BUNDLE_MODULE.digest(retained_bytes)):
        raise ValueError("The original failed local validation record must remain intact")
    prior_sources, earlier = retained["plan"]["source_code_sha256"], differences["changed_sources"]
    if set(earlier) - set(prior_sources):
        raise ValueError("Retained failed source archive contains unknown paths")
    if preserved is not None and set(preserved) != set(prior_sources):
        raise ValueError("The failed validation source inventory differs from its archive")
    for name, expected_hash in prior_sources.items():
        if name in earlier:
            content = earlier[name]["content"].encode("utf-8")
            if earlier[name].get("sha256") != expected_hash:
                raise ValueError("The failed validation source declaration differs: " + name)
        else:
            content = (preserved[name] if preserved is not None else
                       _BUNDLE_MODULE.read_regular(_BUNDLE_MODULE.safe_child(root, name)))
        if _BUNDLE_MODULE.digest(content) != expected_hash:
            raise ValueError("The failed validation source cannot be reconstructed: " + name)
    for model in _V08_CONTRACT.MODELS:
        name = f"docs/evidence/v0.8.0-runtime-{model}.json"
        record = _BUNDLE_MODULE._json(_BUNDLE_MODULE.read_regular(root / name))
        if record.get("model_key") != model:
            raise ValueError("The v0.8 reference file has a mismatched model identity")
        if preserved is not None:
            expected_sources = {name: _BUNDLE_MODULE.digest(content) for name, content in preserved.items()}
            if record.get("plan", {}).get("source_code_sha256") != expected_sources:
                raise ValueError("The historical v0.8 reference differs from its complete source archive")
        _V08_CONTRACT.verify_record(record, None if archived else root)
        required.add(name)
    return required


def main(*, allow_development=False):
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    development = allow_development and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+\.dev[0-9]+", version) is not None
    if not development and not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Release automation requires a stable numeric version.")
    # Workbench releases verify the archived research protocol under its real
    # identity. Their own notes and measurements belong to the software version.
    workbench = tuple(map(int, version.split(".")[:3])) >= (0, 10, 0)
    reference_version = LAST_PROTOCOL_RELEASE if workbench or development else version
    notes_version = reference_version if development else version
    module = ast.parse((root / "neural_weight_lab/__init__.py").read_text(encoding="utf-8"))
    declared = [ast.literal_eval(node.value) for node in module.body
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets)]
    if declared != [version]:
        raise ValueError("Package and runtime versions disagree.")
    notes = root / "docs" / "releases" / f"v{notes_version}.md"
    if not notes.is_file() or len(notes.read_text(encoding="utf-8").strip()) < 100:
        raise ValueError("Concrete versioned release notes are required.")
    dist = root / "dist"
    if development and any((dist / name).exists() or (dist / name).is_symlink()
                           for name in ("release-version.txt", "SHA256SUMS.txt")):
        raise ValueError("Verify development builds in a dist directory without stable release metadata.")
    wheel = dist / f"neural_weight_lab-{version}-py3-none-any.whl"
    source = dist / f"neural_weight_lab-{version}.tar.gz"
    binaries = set(dist.glob("*.whl")) | set(dist.glob("*.tar.gz"))
    if binaries != {wheel, source} or not all(path.is_file() for path in binaries):
        raise ValueError("Expected exactly one matching wheel and source distribution.")
    with zipfile.ZipFile(wheel) as archive:
        metadata = BytesParser().parsebytes(archive.read(f"neural_weight_lab-{version}.dist-info/METADATA"))
        if metadata["Version"] != version or metadata["Name"] != project["name"]:
            raise ValueError("Wheel metadata does not match the project.")
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Wheel contains duplicate member names.")
        if any(name.lower().endswith((".safetensors", ".pt", ".pth", ".bin", ".gguf")) for name in archive.namelist()):
            raise ValueError("Model weights must not be bundled.")
        actual = {name for name in archive.namelist() if name.startswith("neural_weight_lab/")}
        expected = {path.relative_to(root).as_posix() for path in (root / "neural_weight_lab").rglob("*")
                    if path.is_file() and path.suffix in {".py", ".html", ".css", ".js", ".svg"}}
        if actual != expected:
            raise ValueError("Wheel package files do not match this checkout.")
        for name in actual:
            if archive.read(name) != (root / name).read_bytes():
                raise ValueError(f"Wheel file differs from this checkout: {name}")
    prefix = f"neural_weight_lab-{version}/"
    required = {prefix + "docs/releases/v" + notes_version + ".md",
                prefix + "pyproject.toml", prefix + "MANIFEST.in", prefix + "README.md", prefix + "LICENSE",
                prefix + "docs/real-model-validation.md",
                prefix + "docs/validation-v0.3.md",
                prefix + "docs/arc-reference-validation.md",
                prefix + "docs/external-sae-reference-validation.md",
                prefix + "docs/evidence/v0.3.0-arc-summary.json",
                prefix + "docs/evidence/v0.3.0-external-sae-summary.json",
                prefix + "docs/validation-v0.4.md",
                prefix + "docs/replication.md",
                prefix + "docs/replication-reference-validation.md",
                prefix + "docs/semantic-validation.md",
                prefix + "docs/semantic-reference-validation.md",
                prefix + "docs/framework-alignment.md",
                prefix + "docs/framework-alignment-reference-validation.md",
                prefix + "docs/evidence/v0.4.0-replication-summary.json",
                prefix + "docs/evidence/v0.4.0-semantic-summary.json",
                prefix + "docs/evidence/v0.4.0-framework-alignment-summary.json",
                prefix + "docs/validation-v0.5.md",
                prefix + "docs/model-compatibility.md",
                prefix + "docs/ui-workflows.md",
                prefix + "docs/multimodel-reference-validation.md",
                prefix + "docs/v0.5-research-sources.md",
                prefix + "docs/evidence/v0.5.0-scientific-predeclaration.json",
                prefix + "docs/evidence/v0.5.0-multimodel-attempt01-summary.json",
                prefix + "docs/evidence/v0.5.0-multimodel-summary.json",
                prefix + "docs/evidence/v0.5.0-qwen-arc-summary.json",
                prefix + "docs/validation-v0.6.md",
                prefix + "docs/evaluation-suites.md",
                prefix + "docs/prompt-formats.md",
                prefix + "docs/generation-suite-reference-validation.md",
                prefix + "docs/v0.6-research-sources.md",
                prefix + "docs/v0.6-recovery.md",
                prefix + "docs/evidence/v0.6.0-scientific-predeclaration.json",
                prefix + "docs/evidence/v0.6.0-recovery-declaration.json",
                prefix + "docs/evidence/v0.6.0-recovery-attempt03-declaration.json",
                prefix + "docs/evidence/v0.6.0-generation-recovery-attempt02-partial.json",
                prefix + "docs/evidence/v0.6.0-multimodel-attempt01-summary.json",
                prefix + "docs/evidence/v0.6.0-multimodel-summary.json",
                prefix + "docs/evidence/v0.6.0-generation-suite-summary.json",
                prefix + "docs/validation-v0.7.md",
                prefix + "docs/linked-evaluation.md",
                prefix + "docs/linked-reference-validation.md",
                prefix + "docs/v0.7-research-sources.md",
                prefix + "docs/evidence/v0.7.0-scientific-predeclaration.json",
                prefix + "docs/evidence/v0.7.0-source-recovery-amendment.json",
                prefix + "docs/evidence/v0.7.0-linked-reference-summary.json",
                prefix + "examples/holdout-demo.jsonl",
                prefix + "examples/multiple-choice-demo.json",
                prefix + "examples/edit-campaign-demo.json",
                prefix + "examples/replication-demo.json",
                prefix + "examples/semantic-validation-demo.json",
                prefix + "examples/evaluation-suite-demo.json",
                prefix + "examples/linked-evaluation-demo.json",
                prefix + "tests/ui/smoke.mjs",
                prefix + "tests/ui/make_external_sae.py",
                prefix + "tests/ui/make_chat_model.py",
                prefix + "scripts/validate_arc_reference.py",
                prefix + "scripts/validate_external_sae_reference.py",
                prefix + "scripts/validate_replication_reference.py",
                prefix + "scripts/validate_semantic_reference.py",
                prefix + "scripts/validate_framework_alignment_reference.py",
                prefix + "scripts/validate_multimodel_reference.py",
                prefix + "scripts/validate_generation_suite_reference.py",
                prefix + "scripts/publish_reference_evidence.py",
                prefix + "scripts/run_reference_recovery.py",
                prefix + ".github/workflows/reference-recovery.yml",
                prefix + "scripts/validate_linked_reference.py",
                prefix + "scripts/publish_linked_evidence.py",
                prefix + "scripts/assemble_linked_prior.py",
                prefix + "scripts/run_linked_reference.py",
                prefix + ".github/workflows/linked-reference.yml",
                prefix + "scripts/archive_reference_artifacts.py",
                prefix + f"docs/evidence/v{reference_version}-workflow-artifacts.json",
                prefix + "scripts/check_repository_language.py",
                prefix + "AGENTS.md",
                prefix + "scripts/prepare_release.py"}
    if workbench:
        required.update(prefix + name for name in (
            "scripts/package_workbench_evidence.py", "scripts/check_git_flow.py",
            ".github/workflows/ci.yml", "docs/releases/v0.9.0.md"))
        if tuple(map(int, version.split(".")[:3])) >= (0, 11, 0):
            required.update(prefix + name for name in (
                "scripts/verify_published_release.py", "scripts/verify_workbench_examples.py",
                "docs/why-edit-this-weight.md", "docs/releasing.md", "CONTRIBUTING.md",
                "tests/ui/package.json", "tests/ui/package-lock.json", "tests/ui/studio-smoke.mjs"))
            required.update(prefix + f"README.{loc}.md" for loc in LOCALES if loc != "en")
        for locale in LOCALES:
            suffix = "" if locale == "en" else f"-{locale}"
            required.add(prefix + f"docs/evidence/qwen-week{suffix}.json")
    evidence_root = root / "docs" / "evidence"
    if reference_version in {"0.8.0", "0.9.0"}:
        required.update(prefix + name for name in (
            "docs/evidence/v0.8.0-runtime-predeclaration.json", "docs/validation-v0.8.md",
            "docs/v0.8-runtime-reference.md", "docs/v0.8-research-sources.md",
            "scripts/v08_reference_contract.py", "scripts/validate_v08_reference.py",
            ".github/workflows/runtime-reference.yml", ".github/workflows/browser.yml",
            "tests/ui/browser_smoke.py", "tests/ui/generation-diagnostics.mjs",
            "docs/evidence/v0.8.0-local-attempt01-gpt2.json",
            "docs/evidence/v0.8.0-local-attempt01-source-differences.json"))
        required.update(prefix + name for name in verify_v08_history(root, archived=reference_version == "0.9.0"))
    if reference_version == "0.9.0":
        required.update(prefix + name for name in verify_v09_attempt01_history(root))
        required.update(prefix + name for name in (
            "docs/evidence/v0.9.0-runtime-predeclaration.json", "docs/validation-v0.9.md",
            "docs/v0.9-runtime-reference.md", "scripts/v09_reference_contract.py",
            "scripts/validate_v09_reference.py", "scripts/runtime_reference_contract.py",
            "scripts/runtime_reference_runner.py", ".github/workflows/runtime-reference-v09.yml",
            "tests/expert_fixtures.py", "tests/ui/make_expert_model.py", "tests/ui/manual-weights.mjs",
            "scripts/publish_v09_reference_records.py", ".github/workflows/publish-v09-reference.yml"))
        if development or workbench:
            required.update(prefix + name for name in verify_v09_attempt02_history(root))
            required.update(prefix + name for name in (
                "scripts/archive_v09_sources.py", "docs/development-verification.md",
                "scripts/validate_development_reference.py", "docs/evidence/development-runtime-predeclaration.json"))
        else:
            for model in _V09_CONTRACT.MODELS:
                name = f"docs/evidence/v0.9.0-runtime-{model}.json"
                record = _BUNDLE_MODULE._json(_BUNDLE_MODULE.read_regular(root / name))
                if record.get("model_key") != model:
                    raise ValueError("The current reference file has a mismatched model identity")
                _V09_CONTRACT.verify_record(record, root)
                required.add(prefix + name)
        runtime_manifest, _ = _ARCHIVE_MODULE.validate_manifest(
            evidence_root / "v0.9.0-workflow-artifacts.json", reference_version)
        if runtime_manifest["run_id"] == _ARCHIVE_MODULE.V09_RECOVERY_RUN:
            raise ValueError("Current v0.9 packaging requires the new attempt02 source reference")
    try:
        payload, evidence_files = _BUNDLE_MODULE.verify_bundle(evidence_root / "v0.6.0-generation-suite-summary.json")
        declaration_bytes = _BUNDLE_MODULE.read_regular(root / _BUNDLE_MODULE.HOSTED_DECLARATION)
        if (_BUNDLE_MODULE.digest(declaration_bytes) != _BUNDLE_MODULE.HOSTED_DECLARATION_SHA256
                or payload.get("schema") != _BUNDLE_MODULE.PAYLOAD_SCHEMA or payload.get("status") != "completed"
                or payload.get("attempt_id") != "recovery-attempt03"
                or payload.get("recovery_declaration") != _BUNDLE_MODULE._json(declaration_bytes)):
            raise ValueError("The release requires completed attempt03 and its immutable declaration")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Source evidence bundle is incomplete or invalid: {exc}") from exc
    required.update(prefix + "docs/evidence/" + name for name in evidence_files)
    try:
        linked, linked_files = _LINKED_MODULE.verify_bundle(evidence_root / "v0.7.0-linked-reference-summary.json")
        if (linked.get("schema") != _LINKED_MODULE.PAYLOAD_SCHEMA or linked.get("status") != "completed"
                or linked.get("attempt_id") != _LINKED_MODULE.ATTEMPT
                or linked.get("app_version") != ("0.7.0" if reference_version in {"0.8.0", "0.9.0"} else version)):
            raise ValueError("The release requires a completed linked reference for this package version")
        sources = linked.get("source_code_sha256")
        expected_sources = (set(_LINKED_MODULE.reference.CODE_FILES)
                            | set(_LINKED_MODULE.reference.source_contract()["record_files_sha256"]))
        if not isinstance(sources, dict) or set(sources) != expected_sources:
            raise ValueError("The linked reference must identify the complete scientific source set")
        if reference_version not in {"0.8.0", "0.9.0"}:
            for name, expected_hash in sources.items():
                content = _BUNDLE_MODULE.read_regular(_BUNDLE_MODULE.safe_child(root, name))
                if _BUNDLE_MODULE.digest(content) != expected_hash:
                    raise ValueError("The linked reference predates a current source change: " + name)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Source linked evidence is incomplete, stale or invalid: {exc}") from exc
    required.update(prefix + "docs/evidence/" + name for name in linked_files)
    with tarfile.open(source) as archive:
        listed = archive.getmembers()
        members = {member.name: member for member in listed}
        if len(members) != len(listed):
            raise ValueError("Source distribution contains duplicate member names.")
        source_package = {name for name, member in members.items()
                          if name.startswith(prefix + "neural_weight_lab/") and not member.isdir()}
        if source_package != {prefix + name for name in expected}:
            raise ValueError("Source distribution package files do not match this checkout.")
        required.update(source_package)
        if not required.issubset(members):
            raise ValueError("Source distribution lacks reproduction files.")
        for name in required:
            member = members[name]
            if not member.isfile() or archive.extractfile(member).read() != (root / name[len(prefix):]).read_bytes():
                raise ValueError(f"Source reproduction file differs: {name}")
        package_info = members.get(prefix + "PKG-INFO")
        if package_info is None or not package_info.isfile():
            raise ValueError("Source distribution lacks regular package metadata.")
        source_metadata = BytesParser().parsebytes(archive.extractfile(package_info).read())
        if source_metadata["Version"] != version or source_metadata["Name"] != project["name"]:
            raise ValueError("Source distribution metadata does not match the project.")
        if any(name.lower().endswith((".safetensors", ".pt", ".pth", ".bin", ".gguf")) for name in members):
            raise ValueError("Model weights must not be bundled.")
    if development:
        print(f"Verified development wheel/source for v{version} and historical evidence.")
        return
    assets = [wheel, source]
    if workbench:
        assets.append(build_evidence(root, version))
    checksums = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}" for path in assets]
    (dist / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8", newline="\n")
    (dist / "release-version.txt").write_text(version + "\n", encoding="utf-8", newline="\n")
    print(f"Verified wheel/source for v{version}; wrote SHA256SUMS.txt.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-development", action="store_true",
                        help="Verify development distributions without preparing a release")
    main(allow_development=parser.parse_args().allow_development)
