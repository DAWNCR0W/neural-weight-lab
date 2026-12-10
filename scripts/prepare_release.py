"""Verify built distributions against this checkout and prepare release assets.

Run with Python 3.11+ after python -m build. No project imports or downloads.
"""
from __future__ import annotations

import ast
from email.parser import BytesParser
import hashlib
import importlib.util
from pathlib import Path
import re
import sys
import tarfile
import tomllib
import zipfile


_BUNDLE_SPEC = importlib.util.spec_from_file_location(
    "nwl_release_evidence", Path(__file__).with_name("publish_reference_evidence.py"))
_BUNDLE_MODULE = importlib.util.module_from_spec(_BUNDLE_SPEC)
_BUNDLE_SPEC.loader.exec_module(_BUNDLE_MODULE)

# Resolve sibling scripts for both direct CLI execution and isolated imports.
_SCRIPT_DIRECTORY = str(Path(__file__).resolve().parent)
sys.path.insert(0, _SCRIPT_DIRECTORY)
try:
    import v08_reference_contract as _V08_CONTRACT

    _LINKED_SPEC = importlib.util.spec_from_file_location(
        "nwl_release_linked_evidence", Path(__file__).with_name("publish_linked_evidence.py"))
    _LINKED_MODULE = importlib.util.module_from_spec(_LINKED_SPEC)
    _LINKED_SPEC.loader.exec_module(_LINKED_MODULE)
finally:
    sys.path.remove(_SCRIPT_DIRECTORY)


def main():
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Release automation requires a stable numeric version.")
    module = ast.parse((root / "neural_weight_lab/__init__.py").read_text(encoding="utf-8"))
    declared = [ast.literal_eval(node.value) for node in module.body
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets)]
    if declared != [version]:
        raise ValueError("Package and runtime versions disagree.")
    notes = root / "docs" / "releases" / f"v{version}.md"
    if not notes.is_file() or len(notes.read_text(encoding="utf-8").strip()) < 100:
        raise ValueError("Concrete versioned release notes are required.")
    dist = root / "dist"
    wheel = dist / f"neural_weight_lab-{version}-py3-none-any.whl"
    source = dist / f"neural_weight_lab-{version}.tar.gz"
    binaries = set(dist.glob("*.whl")) | set(dist.glob("*.tar.gz"))
    if binaries != {wheel, source} or not all(path.is_file() for path in binaries):
        raise ValueError("Expected exactly one matching wheel and source distribution.")
    with zipfile.ZipFile(wheel) as archive:
        metadata = BytesParser().parsebytes(archive.read(f"neural_weight_lab-{version}.dist-info/METADATA"))
        if metadata["Version"] != version or metadata["Name"] != project["name"]:
            raise ValueError("Wheel metadata does not match the project.")
        actual = {name for name in archive.namelist() if name.startswith("neural_weight_lab/")}
        expected = {path.relative_to(root).as_posix() for path in (root / "neural_weight_lab").rglob("*")
                    if path.is_file() and path.suffix in {".py", ".html", ".css", ".js", ".svg"}}
        if actual != expected:
            raise ValueError("Wheel package files do not match this checkout.")
        for name in actual:
            if archive.read(name) != (root / name).read_bytes():
                raise ValueError(f"Wheel file differs from this checkout: {name}")
    prefix = f"neural_weight_lab-{version}/"
    required = {prefix + "docs/releases/v" + version + ".md",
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
                prefix + f"docs/evidence/v{version}-workflow-artifacts.json",
                prefix + "scripts/check_repository_language.py",
                prefix + "AGENTS.md",
                prefix + "scripts/prepare_release.py"}
    evidence_root = root / "docs" / "evidence"
    if version == "0.8.0":
        required.update(prefix + name for name in (
            "docs/evidence/v0.8.0-runtime-predeclaration.json", "docs/validation-v0.8.md",
            "docs/v0.8-runtime-reference.md", "docs/v0.8-research-sources.md",
            "scripts/v08_reference_contract.py", "scripts/validate_v08_reference.py",
            ".github/workflows/runtime-reference.yml", ".github/workflows/browser.yml",
            "tests/ui/browser_smoke.py", "tests/ui/generation-diagnostics.mjs",
            "docs/evidence/v0.8.0-local-attempt01-gpt2.json",
            "docs/evidence/v0.8.0-local-attempt01-source-differences.json"))
        retained_bytes = _BUNDLE_MODULE.read_regular(evidence_root / "v0.8.0-local-attempt01-gpt2.json")
        retained = _BUNDLE_MODULE._json(retained_bytes)
        differences = _BUNDLE_MODULE._json(_BUNDLE_MODULE.read_regular(
            evidence_root / "v0.8.0-local-attempt01-source-differences.json"))
        if (retained.get("status") != "failed" or differences.get("status") != "failed"
                or differences.get("summary_sha256") != _BUNDLE_MODULE.digest(retained_bytes)):
            raise ValueError("The original failed local validation record must remain intact")
        prior_sources = retained["plan"]["source_code_sha256"]
        earlier = differences["changed_sources"]
        if set(earlier) - set(prior_sources):
            raise ValueError("Retained failed source archive contains unknown paths")
        for name, expected_hash in prior_sources.items():
            content = (earlier[name]["content"].encode("utf-8") if name in earlier else
                       _BUNDLE_MODULE.read_regular(_BUNDLE_MODULE.safe_child(root, name)))
            if _BUNDLE_MODULE.digest(content) != expected_hash:
                raise ValueError("The failed validation source cannot be reconstructed: " + name)
        for model in _V08_CONTRACT.MODELS:
            name = f"docs/evidence/v0.8.0-runtime-{model}.json"
            record = _BUNDLE_MODULE._json(_BUNDLE_MODULE.read_regular(root / name))
            if record.get("model_key") != model:
                raise ValueError("The current reference file has a mismatched model identity")
            _V08_CONTRACT.verify_record(record, root)
            required.add(prefix + name)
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
                or linked.get("app_version") != ("0.7.0" if version == "0.8.0" else version)):
            raise ValueError("The release requires a completed linked reference for this package version")
        sources = linked.get("source_code_sha256")
        expected_sources = (set(_LINKED_MODULE.reference.CODE_FILES)
                            | set(_LINKED_MODULE.reference.source_contract()["record_files_sha256"]))
        if not isinstance(sources, dict) or set(sources) != expected_sources:
            raise ValueError("The linked reference must identify the complete scientific source set")
        if version != "0.8.0":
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
        if any(name.endswith((".safetensors", ".pt", ".pth", ".bin", ".gguf")) for name in members):
            raise ValueError("Model weights must not be bundled.")
    checksums = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}" for path in (wheel, source)]
    (dist / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    (dist / "release-version.txt").write_text(version + "\n", encoding="utf-8")
    print(f"Verified wheel/source for v{version}; wrote SHA256SUMS.txt.")


if __name__ == "__main__":
    main()
