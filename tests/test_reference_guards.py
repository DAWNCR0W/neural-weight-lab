"""Offline checks for pinned-input and distributable-source boundaries."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location("nwl_reference_guard_" + name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _arc_cache(module, cache):
    # Only directory membership is under test. No model/data content is loaded.
    for _, path in module.asset_specs(cache):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"offline layout fixture")


@pytest.mark.parametrize("extra", ["model.safetensors.index.json", "alternate.safetensors", "added_tokens.json"])
def test_arc_cache_rejects_unpinned_loading_overrides_even_when_pinned_names_exist(tmp_path, extra):
    module, cache = _script("validate_arc_reference"), tmp_path / "cache"
    _arc_cache(module, cache)
    module.verify_cache_layout(cache, complete=True)
    (cache / "SmolLM2-135M-Instruct" / extra).write_text("{}", encoding="utf-8")
    for complete in (False, True):
        with pytest.raises(ValueError, match="unexpected files"):
            module.verify_cache_layout(cache, complete=complete)


def test_arc_cache_accepts_missing_download_inputs_only_before_completion(tmp_path):
    module, cache = _script("validate_arc_reference"), tmp_path / "cache"
    module.verify_cache_layout(cache, complete=False)
    with pytest.raises(ValueError, match="Missing pinned"):
        module.verify_cache_layout(cache, complete=True)
    _arc_cache(module, cache)
    source = cache / "ai2_arc" / "ARC-Easy" / "train-00000-of-00001.parquet"
    source.unlink()
    module.verify_cache_layout(cache, complete=False)
    with pytest.raises(ValueError, match="incomplete"):
        module.verify_cache_layout(cache, complete=True)
    source.write_bytes(b"restored layout fixture")
    module.verify_cache_layout(cache, complete=True)
    (source.parent / "unselected.parquet").write_bytes(b"untracked data")
    with pytest.raises(ValueError, match="unexpected files"):
        module.verify_cache_layout(cache, complete=True)


@pytest.mark.parametrize("relative", ["SmolLM2-135M-Instruct", "ai2_arc/ARC-Easy"])
def test_arc_cache_rejects_symbolic_source_directories_before_traversal(tmp_path, relative):
    module, cache = _script("validate_arc_reference"), tmp_path / "cache"
    directory = cache / relative
    directory.parent.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        directory.symlink_to(outside, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"Directory symlinks are unavailable on this filesystem: {exc}")
    with pytest.raises(ValueError, match="regular type|non-symlink"):
        module.verify_cache_layout(cache, complete=False)
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("relative", ["gpt2/summary.json", "external-sae/nested/summary.json", "."])
def test_sae_summary_cannot_be_written_into_immutable_source_groups(tmp_path, monkeypatch, capsys, relative):
    module, cache = _script("validate_external_sae_reference"), tmp_path / "cache"

    def forbidden_sources(*args, **kwargs):
        raise AssertionError("Output separation must reject before downloads or source reads")

    monkeypatch.setattr(module, "prepare_inputs", forbidden_sources)
    monkeypatch.setattr(sys, "argv", ["validate_external_sae_reference", "--cache-dir", str(cache),
                                      "--output", str(cache / relative)])
    with pytest.raises(SystemExit) as caught:
        module.main()
    assert caught.value.code == 2
    assert "must be separate" in capsys.readouterr().err
    assert not cache.exists()


@pytest.mark.parametrize("change", ["unchanged", "modified", "deleted"])
def test_sae_reference_refuses_completed_status_when_measured_source_changes(tmp_path, monkeypatch, capsys, change):
    module = _script("validate_external_sae_reference")
    checkout, cache, output = tmp_path / "checkout", tmp_path / "cache", tmp_path / "summary.json"
    checkout.mkdir()
    code = checkout / "measured.py"
    code.write_bytes(b"frozen source bytes\n")
    expected = hashlib.sha256(code.read_bytes()).hexdigest()
    monkeypatch.setattr(module, "ROOT", checkout)
    monkeypatch.setattr(module, "IMPLEMENTATION_FILES", ("measured.py",))
    monkeypatch.setattr(module, "prepare_inputs", lambda *args: {"verified_fixture": True})
    monkeypatch.setattr(module.importlib.metadata, "version", lambda name: "offline-fixture")
    monkeypatch.setattr(module.os, "environ", module.os.environ.copy())

    def measurement_without_a_model(*args):
        if change == "modified":
            code.write_bytes(b"different source after measurement\n")
        elif change == "deleted":
            code.unlink()
        return {"offline_guard_fixture": True}

    monkeypatch.setattr(module, "run_measurement", measurement_without_a_model)
    monkeypatch.setattr(sys, "argv", ["validate_external_sae_reference", "--cache-dir", str(cache), "--output", str(output)])
    status = module.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["implementation_files_sha256"] == {"measured.py": expected}
    if change == "unchanged":
        assert status == 0 and result["status"] == "completed"
        assert result["implementation_files_unchanged"] is True
    else:
        assert status == 1 and result["status"] == "blocked"
        assert "not a fixed-code run" in result["error"]["message"]
        assert result.get("implementation_files_unchanged") is not True
    capsys.readouterr()


def _release_checkout(root):
    contents = {
        "pyproject.toml": '[project]\nname = "neural-weight-lab"\nversion = "0.3.0"\nlicense = "LicenseRef-Proprietary"\n',
        "MANIFEST.in": "include LICENSE\n", "LICENSE": "Authored offline license fixture\n", "README.md": "Authored offline readme\n",
        "neural_weight_lab/__init__.py": '__version__ = "0.3.0"\n',
        "neural_weight_lab/runtime.py": "SOURCE_IDENTITY = 'current'\n",
        "neural_weight_lab/static/app.js": "window.releaseFixture = true;\n",
    }
    for name in (
        "docs/releases/v0.3.0.md", "docs/real-model-validation.md", "docs/validation-v0.3.md",
        "docs/arc-reference-validation.md", "docs/external-sae-reference-validation.md",
        "docs/evidence/v0.3.0-arc-summary.json", "docs/evidence/v0.3.0-external-sae-summary.json",
        "docs/validation-v0.4.md", "docs/replication.md", "docs/replication-reference-validation.md",
        "docs/semantic-validation.md", "docs/semantic-reference-validation.md",
        "docs/framework-alignment.md", "docs/framework-alignment-reference-validation.md",
        "docs/evidence/v0.4.0-replication-summary.json", "docs/evidence/v0.4.0-semantic-summary.json",
        "docs/evidence/v0.4.0-framework-alignment-summary.json",
        "docs/validation-v0.5.md", "docs/model-compatibility.md", "docs/ui-workflows.md",
        "docs/multimodel-reference-validation.md", "docs/v0.5-research-sources.md",
        "docs/evidence/v0.5.0-scientific-predeclaration.json",
        "docs/evidence/v0.5.0-multimodel-attempt01-summary.json",
        "docs/evidence/v0.5.0-multimodel-summary.json", "docs/evidence/v0.5.0-qwen-arc-summary.json",
        "docs/validation-v0.6.md", "docs/evaluation-suites.md", "docs/prompt-formats.md",
        "docs/generation-suite-reference-validation.md", "docs/v0.6-research-sources.md", "docs/v0.6-recovery.md",
        "docs/evidence/v0.6.0-scientific-predeclaration.json", "docs/evidence/v0.6.0-multimodel-summary.json",
        "docs/evidence/v0.6.0-multimodel-attempt01-summary.json",
        "examples/holdout-demo.jsonl", "examples/multiple-choice-demo.json", "examples/edit-campaign-demo.json",
        "examples/replication-demo.json", "examples/semantic-validation-demo.json",
        "examples/evaluation-suite-demo.json",
        "tests/ui/smoke.mjs", "tests/ui/make_external_sae.py",
        "tests/ui/make_chat_model.py",
        "scripts/validate_arc_reference.py", "scripts/validate_external_sae_reference.py", "scripts/prepare_release.py",
        "scripts/validate_replication_reference.py", "scripts/validate_semantic_reference.py",
        "scripts/validate_framework_alignment_reference.py", "scripts/check_repository_language.py", "AGENTS.md",
        "scripts/validate_multimodel_reference.py",
        "scripts/validate_generation_suite_reference.py",
        "scripts/publish_reference_evidence.py",
        "scripts/run_reference_recovery.py", ".github/workflows/reference-recovery.yml",
        "scripts/archive_reference_artifacts.py", "docs/evidence/v0.3.0-workflow-artifacts.json",
    ):
        contents[name] = "Authored offline release boundary fixture.\n" * 4
    for name, value in contents.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        # Match the archive payload exactly, including LF on Windows.
        path.write_bytes(value.encode("utf-8"))
    files = {name: value.encode("utf-8") for name, value in contents.items()}
    publication = _script("publish_reference_evidence")
    aggregate = {"status": "complete", "primary_metric": "normalized_exact_match", "examples": 2,
                 "baseline": 0.0, "current": 0.0, "mean_delta": 0.0,
                 "primary_confidence_interval": {"interval": [0.0, 0.0]}, "regressed_examples": 0,
                 "improved_examples": 0, "worst_task_delta": 0.0, "worst_example_delta": 0.0}
    hosted_content = (ROOT / publication.HOSTED_DECLARATION).read_bytes()
    payload = {"schema": publication.PAYLOAD_SCHEMA, "status": "completed", "attempt_id": "recovery-attempt03",
               "protocol_sha256": "a" * 64, "scope": "Authored offline package fixture; no measured model.",
               "recovery_declaration": json.loads(hosted_content),
               "models": {key: {"status": "completed", "model": {"repository": "authored/offline-fixture"},
                                "cost": {"elapsed_seconds": 0.0},
                                "result": {"conditions": {name: {"status": "completed", "aggregate": aggregate}
                                                          for name in publication.CONDITIONS}}}
                          for key in publication.MODEL_KEYS}}
    evidence = root / "docs" / "evidence"
    prior_path = ROOT / "docs/evidence/v0.6.0-generation-recovery-attempt02-partial.json"
    _, prior_files = publication.verify_bundle(prior_path)
    for name in prior_files:
        destination = evidence / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((prior_path.parent / name).read_bytes())
    declaration = evidence / Path(publication.HOSTED_DECLARATION).name
    declaration.write_bytes(hosted_content)
    manifest = evidence / "v0.6.0-generation-suite-summary.json"
    publication.write_bundle(payload, manifest, declaration)
    _, names = publication.verify_bundle(manifest)
    files.update({"docs/evidence/" + name: (evidence / name).read_bytes() for name in names})
    return files


def _distributions(root, files, mutation=None):
    dist = root / "dist"
    dist.mkdir()
    metadata = b"Metadata-Version: 2.4\nName: neural-weight-lab\nVersion: 0.3.0\n\n"
    with zipfile.ZipFile(dist / "neural_weight_lab-0.3.0-py3-none-any.whl", "w") as archive:
        for name, value in files.items():
            if name.startswith("neural_weight_lab/"):
                archive.writestr(name, value)
        archive.writestr("neural_weight_lab-0.3.0.dist-info/METADATA", metadata)
    source = {**files, "PKG-INFO": metadata}
    if mutation == "stale_code":
        source["neural_weight_lab/runtime.py"] = b"SOURCE_IDENTITY = 'stale'\n"
    elif mutation == "extra_code":
        source["neural_weight_lab/obsolete.py"] = b"UNTRACKED = True\n"
    elif mutation == "missing_code":
        del source["neural_weight_lab/runtime.py"]
    elif mutation == "build_metadata":
        source["pyproject.toml"] = files["pyproject.toml"].replace(b"0.3.0", b"0.2.0")
    elif mutation == "license":
        source["LICENSE"] = b"Different distribution terms\n"
    elif mutation == "package_metadata":
        source["PKG-INFO"] = metadata.replace(b"0.3.0", b"0.2.0")
    elif mutation == "missing_evidence_part":
        del source[next(name for name in source if ".parts/" in name)]
    elif mutation == "changed_evidence_part":
        source[next(name for name in source if ".parts/" in name)] = b"{}\n"
    elif mutation == "missing_retained_attempt02_part":
        del source[next(name for name in source if "attempt02-partial.parts/" in name)]
    elif mutation == "changed_attempt03_declaration":
        source["docs/evidence/v0.6.0-recovery-attempt03-declaration.json"] = b"{}\n"
    elif mutation == "missing_workflow_manifest":
        del source["docs/evidence/v0.3.0-workflow-artifacts.json"]
    elif mutation == "changed_workflow_manifest":
        source["docs/evidence/v0.3.0-workflow-artifacts.json"] = b"{}\n"
    with tarfile.open(dist / "neural_weight_lab-0.3.0.tar.gz", "w:gz") as archive:
        for name, value in source.items():
            info = tarfile.TarInfo("neural_weight_lab-0.3.0/" + name)
            if ((mutation == "symlink_code" and name == "neural_weight_lab/runtime.py")
                    or (mutation == "symlink_evidence_part" and ".parts/" in name)):
                info.type, info.linkname = tarfile.SYMTYPE, "../unverified.py"
                archive.addfile(info)
            else:
                info.size = len(value)
                archive.addfile(info, io.BytesIO(value))
        if mutation == "duplicate_code":
            name = "neural_weight_lab/runtime.py"
            info = tarfile.TarInfo("neural_weight_lab-0.3.0/" + name)
            info.size = len(source[name])
            archive.addfile(info, io.BytesIO(source[name]))


@pytest.mark.parametrize("mutation", ["stale_code", "extra_code", "missing_code", "build_metadata", "license",
                                     "package_metadata", "symlink_code", "duplicate_code", "missing_evidence_part",
                                     "changed_evidence_part", "symlink_evidence_part", "missing_retained_attempt02_part",
                                     "missing_workflow_manifest", "changed_workflow_manifest",
                                     "changed_attempt03_declaration"])
def test_release_gate_rejects_mismatched_sdist_even_with_correct_wheel(tmp_path, monkeypatch, mutation):
    module = _script("prepare_release")
    files = _release_checkout(tmp_path)
    _distributions(tmp_path, files, mutation)
    monkeypatch.setattr(module, "__file__", str(tmp_path / "scripts" / "prepare_release.py"))
    with pytest.raises(ValueError, match="Source"):
        module.main()
    assert not (tmp_path / "dist" / "SHA256SUMS.txt").exists()


def test_release_gate_accepts_matching_source_and_records_both_distribution_hashes(tmp_path, monkeypatch, capsys):
    module = _script("prepare_release")
    files = _release_checkout(tmp_path)
    _distributions(tmp_path, files)
    monkeypatch.setattr(module, "__file__", str(tmp_path / "scripts" / "prepare_release.py"))
    module.main()
    dist = tmp_path / "dist"
    expected = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}" for path in (
        dist / "neural_weight_lab-0.3.0-py3-none-any.whl", dist / "neural_weight_lab-0.3.0.tar.gz")]
    assert (dist / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() == expected
    assert (dist / "release-version.txt").read_text(encoding="utf-8") == "0.3.0\n"
    assert "Verified wheel/source" in capsys.readouterr().out
