"""Current release evidence cannot replace or rewrite historical source identity."""
from __future__ import annotations

import importlib.util
import base64
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    directory = str(ROOT / "scripts")
    sys.path.insert(0, directory)
    try:
        spec = importlib.util.spec_from_file_location("history_fixture_" + name, ROOT / "scripts" / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(directory)


@pytest.fixture
def history(tmp_path):
    release = load_script("prepare_release")
    archive_bytes, transport = release.read_v08_source_archive(ROOT)
    archive = json.loads(archive_bytes)
    names = set(archive["records"]) | transport
    for name in names:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return release, tmp_path, names


def replace_transport(release, root, compressed, manifest_name=None):
    """Rewrite all transport hashes so the original payload pin is challenged."""
    manifest_name = manifest_name or release.V08_SOURCE_ARCHIVE
    path = root / manifest_name
    manifest = json.loads(path.read_bytes())
    manifest["compressed"] = {"bytes": len(compressed), "sha256": hashlib.sha256(compressed).hexdigest()}
    manifest["parts"] = []
    for index, start in enumerate(range(0, len(compressed), 90_000), 1):
        name = manifest_name.removesuffix(".json") + f".part{index:02d}.json"
        part = {"schema": "nwl-source-archive-gzip-part-v1", "index": index,
                "data": base64.b64encode(compressed[start:start + 90_000]).decode("ascii")}
        content = (json.dumps(part, separators=(",", ":")) + "\n").encode()
        (root / name).write_bytes(content)
        manifest["parts"].append({"path": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
    path.write_text(json.dumps(manifest), encoding="utf-8")


def read_v09_attempt01_archive(release, root):
    return release._read_source_archive(root, release.V09_ATTEMPT01_ARCHIVE, "0.9.0",
        release.V09_ATTEMPT01_COMMIT, release.V09_ATTEMPT01_BYTES, release.V09_ATTEMPT01_SHA256)


def read_v09_attempt02_archive(release, root):
    return release._read_source_archive(root, release.V09_ATTEMPT02_ARCHIVE, "0.9.0",
        release.V09_RELEASE_COMMIT, release.V09_ATTEMPT02_BYTES, release.V09_ATTEMPT02_SHA256)


@pytest.fixture
def v09_history(tmp_path):
    release = load_script("prepare_release")
    archive_bytes, transport = read_v09_attempt01_archive(release, ROOT)
    archive = json.loads(archive_bytes)
    names = set(archive["records"]) | transport
    for name in names:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return release, tmp_path, names


def test_v09_attempt01_transport_retains_all_exact_sources_and_observation_records(v09_history):
    release, root, names = v09_history
    content, transport = read_v09_attempt01_archive(release, root)
    assert len(content) == 1_020_407
    assert hashlib.sha256(content).hexdigest() == "9908057f56539fdf5a603f6720926282ac166a7acfa870386b443740f1db7a92"
    archive = json.loads(content)
    assert len(archive["files"]) == 45 and len(archive["records"]) == 10
    assert len(transport) == 4
    assert all(len(base64.b64encode((root / name).read_bytes())) < 200_000 for name in transport)
    assert release.verify_v09_attempt01_history(root) == names


def test_v09_attempt01_verification_uses_its_own_declaration_and_sources(v09_history):
    release, root, names = v09_history
    source = root / "neural_weight_lab/static/app.js"
    source.parent.mkdir(parents=True)
    source.write_text("// A different current implementation.\n", encoding="utf-8")
    current = root / "docs/evidence/v0.9.0-runtime-gpt2.json"
    current.write_text('{"attempt":"runtime-reference-attempt02","status":"not-yet-observed"}\n', encoding="utf-8")
    assert release.verify_v09_attempt01_history(root) == names


@pytest.mark.parametrize("name", [
    "docs/evidence/v0.9.0-attempt01-browser-artifact.json",
    "docs/evidence/v0.9.0-attempt01-browser-report.json",
    "docs/evidence/v0.9.0-attempt01-runtime-gpt2.json",
    "docs/evidence/v0.9.0-attempt01-runtime-smollm2.json",
    "docs/evidence/v0.9.0-attempt01-runtime-qwen2.5.json",
    "docs/evidence/v0.9.0-attempt01-runtime-predeclaration.json",
    "docs/evidence/v0.9.0-attempt01-runtime-source-recovery.json",
    "docs/evidence/v0.9.0-attempt01-workflow-artifacts.json",
    "docs/v0.9-attempt01-runtime-reference.md",
    "docs/validation-v0.9-attempt01.md",
])
def test_v09_attempt01_observations_cannot_be_rewritten(v09_history, name):
    release, root, _ = v09_history
    path = root / name
    path.write_bytes(path.read_bytes() + b"\nRewritten historical observation.\n")
    with pytest.raises(ValueError, match="immutable v0.9 attempt01 observation changed"):
        release.verify_v09_attempt01_history(root)


@pytest.mark.parametrize("change", ["source", "record"])
def test_v09_attempt01_original_pin_rejects_rewritten_sources_and_record_hashes(v09_history, change):
    release, root, _ = v09_history
    archive = json.loads(read_v09_attempt01_archive(release, root)[0])
    if change == "source":
        entry = archive["files"]["neural_weight_lab/static/app.js"]
        content = "// Replaced historical source.\n"
        entry.update(content=content, bytes=len(content.encode()), sha256=hashlib.sha256(content.encode()).hexdigest())
    else:
        name = "docs/evidence/v0.9.0-attempt01-runtime-gpt2.json"
        content = (root / name).read_bytes() + b" "
        (root / name).write_bytes(content)
        archive["records"][name].update(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
    replace_transport(release, root, gzip.compress(json.dumps(archive).encode(), mtime=0), release.V09_ATTEMPT01_ARCHIVE)
    with pytest.raises(ValueError, match="immutable v0.9.0 source archive changed"):
        release.verify_v09_attempt01_history(root)


@pytest.mark.parametrize("index", [1, 2, 3])
def test_v09_attempt01_requires_every_original_transport_part(v09_history, index):
    release, root, _ = v09_history
    (root / f"docs/evidence/v0.9.0-attempt01-source-archive.part{index:02d}.json").unlink()
    with pytest.raises(FileNotFoundError):
        release.verify_v09_attempt01_history(root)


def test_v09_attempt01_rejects_changed_transport_parts(v09_history):
    release, root, _ = v09_history
    path = root / "docs/evidence/v0.9.0-attempt01-source-archive.part01.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="archive part changed"):
        release.verify_v09_attempt01_history(root)


@pytest.mark.parametrize("change", ["oversized", "trailing"])
def test_v09_attempt01_decompression_stays_bounded_and_single_stream(v09_history, change):
    release, root, _ = v09_history
    original = read_v09_attempt01_archive(release, root)[0]
    compressed = (gzip.compress(b"x" * (release.V09_ATTEMPT01_BYTES + 100_000), mtime=0) if change == "oversized"
                  else gzip.compress(original, mtime=0) + gzip.compress(b"second stream", mtime=0))
    replace_transport(release, root, compressed, release.V09_ATTEMPT01_ARCHIVE)
    with pytest.raises(ValueError, match="archive changed"):
        release.verify_v09_attempt01_history(root)


@pytest.fixture
def v09_published_history(tmp_path):
    release = load_script("prepare_release")
    content, transport = read_v09_attempt02_archive(release, ROOT)
    names = set(json.loads(content)["records"]) | transport
    for name in names:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return release, tmp_path, names


def test_v09_published_archive_validates_without_its_original_checkout(v09_published_history):
    release, root, names = v09_published_history
    source = root / "neural_weight_lab/static/styles.css"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"/* Deliberately different development source. */\n")
    assert release.verify_v09_attempt02_history(root) == names


@pytest.mark.parametrize("name", [
    "docs/evidence/v0.9.0-runtime-gpt2.json",
    "docs/evidence/v0.9.0-browser-report.json",
    "docs/evidence/v0.9.0-workflow-artifacts.json",
    "docs/v0.9-runtime-reference.md",
])
def test_v09_published_records_remain_immutable(v09_published_history, name):
    release, root, _ = v09_published_history
    path = root / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="immutable v0.9 attempt02 observation changed"):
        release.verify_v09_attempt02_history(root)


def test_v09_published_archive_rejects_missing_transport_part(v09_published_history):
    release, root, _ = v09_published_history
    (root / release.V09_ATTEMPT02_ARCHIVE).with_suffix(".part01.json").unlink()
    with pytest.raises(FileNotFoundError):
        release.verify_v09_attempt02_history(root)


@pytest.mark.parametrize("version", ["0.10.0.dev0", "0.11.0.dev0", "1.0.0.dev2"])
def test_development_version_cannot_produce_a_release_marker(tmp_path, monkeypatch, version):
    release = load_script("prepare_release")
    monkeypatch.setattr(release, "__file__", str(tmp_path / "scripts/prepare_release.py"))
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nversion = "{version}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="stable numeric version"):
        release.main()
    archive = tmp_path / "dist/release-version.txt"
    assert not archive.exists()
    archive.parent.mkdir()
    archive.write_text("0.9.0\n", encoding="utf-8")
    module = tmp_path / "neural_weight_lab/__init__.py"
    module.parent.mkdir()
    module.write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    notes = tmp_path / "docs/releases/v0.9.0.md"
    notes.parent.mkdir(parents=True)
    notes.write_bytes((ROOT / "docs/releases/v0.9.0.md").read_bytes())
    with pytest.raises(ValueError, match="without stable release metadata"):
        release.main(allow_development=True)
    assert archive.read_text(encoding="utf-8") == "0.9.0\n"


def test_transport_reconstructs_exact_historical_bytes_below_publication_chunk_limit(history):
    release, root, _ = history
    content, names = release.read_v08_source_archive(root)
    assert len(content) == 940_864
    assert hashlib.sha256(content).hexdigest() == "11a357d3bbee985a106c69b0630dfe03d9a0fa06b18a200835c13a5ab17878b5"
    assert len(json.loads(content)["files"]) == 39
    assert len(names) == 4
    assert all(len(base64.b64encode((root / name).read_bytes())) < 200_000 for name in names)


def test_v08_history_is_reconstructable_without_using_current_implementation(history):
    release, root, names = history
    source = root / "neural_weight_lab/runtime.py"
    source.parent.mkdir(parents=True)
    source.write_text("# A different current implementation.\n", encoding="utf-8")
    assert release.verify_v08_history(root, archived=True) == names


@pytest.mark.parametrize("name", [
    "v0.8.0-runtime-gpt2.json", "v0.8.0-runtime-smollm2.json", "v0.8.0-runtime-qwen2.5.json",
    "v0.8.0-local-attempt01-gpt2.json", "v0.8.0-local-attempt01-source-differences.json",
    "v0.8.0-runtime-predeclaration.json", "v0.8.0-workflow-artifacts.json",
])
def test_historical_records_cannot_be_rewritten_or_relabelled(history, name):
    release, root, _ = history
    path = root / "docs/evidence" / name
    value = json.loads(path.read_bytes())
    value["status"] = "promoted-to-new-release"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="immutable v0.8 evidence record changed"):
        release.verify_v08_history(root, archived=True)


def test_historical_source_archive_is_immutable_even_if_internal_hashes_are_rewritten(history):
    release, root, _ = history
    value = json.loads(release.read_v08_source_archive(root)[0])
    entry = value["files"]["neural_weight_lab/runtime.py"]
    entry["content"] = "# Replacement historical source.\n"
    entry["bytes"] = len(entry["content"].encode())
    entry["sha256"] = release._BUNDLE_MODULE.digest(entry["content"].encode())
    replace_transport(release, root, gzip.compress(json.dumps(value).encode(), mtime=0))
    with pytest.raises(ValueError, match="immutable v0.8.0 source archive changed"):
        release.verify_v08_history(root, archived=True)


@pytest.mark.parametrize("index", [1, 2, 3])
def test_missing_archive_part_blocks_historical_reconstruction(history, index):
    release, root, _ = history
    (root / f"docs/evidence/v0.8.0-runtime-source-archive.part{index:02d}.json").unlink()
    with pytest.raises(FileNotFoundError):
        release.verify_v08_history(root, archived=True)


def test_changed_archive_part_blocks_historical_reconstruction(history):
    release, root, _ = history
    path = root / "docs/evidence/v0.8.0-runtime-source-archive.part01.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="archive part changed"):
        release.verify_v08_history(root, archived=True)


@pytest.mark.parametrize("mutation", ["traversal", "reorder", "count", "size", "identity"])
def test_invalid_transport_manifest_blocks_historical_reconstruction(history, mutation):
    release, root, _ = history
    path = root / release.V08_SOURCE_ARCHIVE
    manifest = json.loads(path.read_bytes())
    if mutation == "traversal":
        manifest["parts"][0]["path"] = "../outside.json"
    elif mutation == "reorder":
        manifest["parts"].reverse()
    elif mutation == "count":
        manifest["parts"] *= 6
    elif mutation == "size":
        manifest["parts"][0]["bytes"] = 1_000_000
    else:
        manifest["archive"]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        release.verify_v08_history(root, archived=True)


def test_invalid_base64_cannot_be_hidden_by_rewritten_part_hashes(history):
    release, root, _ = history
    manifest_path = root / release.V08_SOURCE_ARCHIVE
    manifest = json.loads(manifest_path.read_bytes())
    path = root / manifest["parts"][0]["path"]
    part = json.loads(path.read_bytes())
    part["data"] = "!" + part["data"][1:]
    content = json.dumps(part).encode()
    path.write_bytes(content)
    manifest["parts"][0].update(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="base64"):
        release.read_v08_source_archive(root)


@pytest.mark.parametrize("kind", ["truncated", "trailing", "oversized", "malformed"])
def test_gzip_transport_is_bounded_complete_and_single_stream(history, kind):
    release, root, _ = history
    original = release.read_v08_source_archive(root)[0]
    compressed = gzip.compress(original, mtime=0)
    if kind == "truncated":
        compressed = compressed[:-10]
    elif kind == "trailing":
        compressed += gzip.compress(b"unrelated", mtime=0)
    elif kind == "oversized":
        compressed = gzip.compress(b"x" * (release.V08_SOURCE_ARCHIVE_BYTES + 100_000), mtime=0)
    else:
        compressed = b"not a gzip stream"
    replace_transport(release, root, compressed)
    with pytest.raises(ValueError, match="archive changed|transport gzip"):
        release.read_v08_source_archive(root)


def test_incomplete_historical_source_bundle_blocks_release(history):
    release, root, _ = history
    (root / "docs/evidence/v0.8.0-local-attempt01-source-differences.json").unlink()
    with pytest.raises(FileNotFoundError):
        release.verify_v08_history(root, archived=True)


def test_current_source_identity_automatically_includes_new_package_and_static_files(tmp_path):
    contract = load_script("v09_reference_contract")
    for name in (*contract.SCRIPT_FILES, contract.DECLARATION, "pyproject.toml"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Authored identity fixture.\n", encoding="utf-8")
    for name in ("neural_weight_lab/new_module.py", "neural_weight_lab/static/new_workflow.js"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// Newly shipped fixture.\n", encoding="utf-8")
    identities = contract.source_identity(tmp_path)
    assert "neural_weight_lab/new_module.py" in identities
    assert "neural_weight_lab/static/new_workflow.js" in identities
    changed = tmp_path / "neural_weight_lab/static/new_workflow.js"
    changed.write_text("// Changed after freezing.\n", encoding="utf-8")
    assert contract.source_identity(tmp_path) != identities


def test_v08_observations_cannot_be_promoted_by_changing_version_and_attempt_labels():
    contract = load_script("v09_reference_contract")
    record = json.loads((ROOT / "docs/evidence/v0.8.0-runtime-gpt2.json").read_bytes())
    record.update(schema=contract.SCHEMA, version=contract.VERSION, attempt=contract.ATTEMPT)
    record["plan"].update(schema=contract.PLAN_SCHEMA, version=contract.VERSION,
                          declaration=json.loads((ROOT / contract.DECLARATION).read_bytes()))
    record["plan_sha256"] = contract.digest(contract.canonical(record["plan"]))
    with pytest.raises(ValueError, match="predates the current implementation"):
        contract.verify_record(record, ROOT)


def test_shared_runner_rng_observation_does_not_change_rng_state():
    torch = pytest.importorskip("torch")
    runner = load_script("validate_v09_reference").runner
    state = torch.random.get_rng_state().clone()
    first = runner.rng_state()
    second = runner.rng_state()
    assert first == second
    assert torch.equal(torch.random.get_rng_state(), state)
