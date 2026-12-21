"""Offline archive integrity fixtures, with no model execution or real downloads."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import stat
import struct
import warnings
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def archival(monkeypatch):
    spec = importlib.util.spec_from_file_location("nwl_archive_fixture", ROOT / "scripts/archive_reference_artifacts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    return module


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(value, sort_keys=True, indent=2).encode() + b"\n")


def _zip(path, entries, compression=zipfile.ZIP_DEFLATED):
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(path, "w", compression=compression) as archive:
            for name, value in entries:
                archive.writestr(name, value)


def _fixture(module, monkeypatch, root, version="0.6.0", *, source_recovery=False, source_note=""):
    root.mkdir()
    monkeypatch.setattr(module, "ROOT", root)
    (root / "pyproject.toml").write_text(f'[project]\nname = "neural-weight-lab"\nversion = "{version}"\n', encoding="utf-8")
    local = root / "original-artifacts"
    local.mkdir()
    run_id = module.V09_RECOVERY_RUN if source_recovery else "123456"
    commit = (module.V09_RECOVERY_COMMIT if source_recovery else
              hashlib.sha1(b"Authored offline source identity; no workflow was executed.").hexdigest())
    manifest = {"schema": module.SCHEMA, "version": version, "repository": module.REPOSITORY, "run_id": run_id,
                "source_commit": commit, "artifact_set_complete": True, "current_run_verified": True, "artifacts": []}
    job = {"schema": "nwl-hosted-job-observation-v1" if version == "0.6.0" else "nwl-linked-hosted-job-observation-v1",
           "attempt": "recovery-attempt03" if version == "0.6.0" else "linked-reference-attempt01",
           "repository": module.REPOSITORY, "run_id": run_id, "source_commit": commit, "run_attempt": "1",
           "ref": "refs/heads/research/v06-recovery-attempt03" if version == "0.6.0"
                  else "refs/heads/research/v07-linked-reference-attempt01",
           "job_status": "success", "fixture_scope": "Authored offline archive verification only."}
    if version in {"0.8.0", "0.9.0"}:
        slug = "v08" if version == "0.8.0" else "v09"
        attempt = module.runtime_attempt(version, run_id)
        job.update(schema=f"nwl-{slug}-hosted-job-observation-v1", attempt="runtime-reference-attempt" + attempt,
                   ref=f"refs/heads/research/{slug}-runtime-reference-attempt{attempt}")
    if version == "0.9.0":
        frozen_sources = {f"neural_weight_lab/frozen_{index:02d}.py": f"# Authored frozen source {index}{source_note}.\n".encode()
                          for index in range(44)}
        frozen_sources[module.V09_RECOVERY_PATH] = f"# Authored hidden workflow fixture{source_note}; no workflow executed.\n".encode()
    for index, name in enumerate(sorted(module.expected_artifacts(version, run_id)), 1):
        artifact = local / (name + ".zip")
        job_name = "shared-freeze" if "-shared-freeze-" in name else "generation" if "-generation-" in name else "integration"
        model = next((key for key in ("gpt2", "smollm2", "qwen2.5") if f"-{key}-" in name), None)
        observation = {**job, "job": job_name}
        record_path = (f"attempt/{model}/fixed-candidates.json" if job_name == "generation" else
                       f"integration/{model}/raw-result.json" if job_name == "integration" else "attempt/frozen-plan.json")
        entries = [("NOTICE.md", "Authored fixture notice; no third-party benchmark data.\n"),
                   ("workflow-job-observation.json", module.canonical(observation)),
                   (record_path, module.canonical({"changes": [{"tensor": "authored", "indices": [0],
                                                                "old_value": 1.0, "new_value": 1.125}]}))]
        if job_name == "integration":
            entries.append((f"integration/{model}/recovery-freeze-observation.json", module.canonical({
                **observation, "schema": "nwl-integration-recovery-freeze-observation-v1", "model": model})))
        if version == "0.9.0":
            plan = {"schema": "nwl-v09-runtime-plan-v1", "version": version, "model_key": model,
                    "source_code_sha256": {key: module.digest(value) for key, value in frozen_sources.items()}}
            summary = {"schema": "nwl-v09-runtime-reference-v1", "version": version, "model_key": model,
                       "status": "completed", "plan": plan, "plan_sha256": module.digest(module.canonical(plan))}
            entries.extend([(f"integration/{model}/frozen-plan.json", module.canonical(plan)),
                            (f"integration/{model}/summary.json", module.canonical(summary))])
            entries.extend((f"integration/{model}/sources/{key}", value) for key, value in frozen_sources.items()
                           if not source_recovery or key != module.V09_RECOVERY_PATH)
            _write_json(root / f"docs/evidence/v0.9.0-runtime-{model}.json", summary)
        _zip(artifact, entries)
        content = artifact.read_bytes()
        manifest["artifacts"].append({"id": index, "name": name, "bytes": len(content), "sha256": module.digest(content)})
    if source_recovery:
        value = frozen_sources[module.V09_RECOVERY_PATH]
        recovery = {"schema": "nwl-runtime-source-recovery-v1", "version": version, "repository": module.REPOSITORY,
                    "run_id": run_id, "source_commit": commit, "path": module.V09_RECOVERY_PATH,
                    "bytes": len(value), "sha256": module.digest(value), "content": value.decode(),
                    "source_url": f"https://raw.githubusercontent.com/{module.REPOSITORY}/{commit}/{module.V09_RECOVERY_PATH}",
                    "reason": "Authored transport fixture for the declared hidden-file omission; no workflow executed."}
        _write_json(root / module.V09_SOURCE_RECOVERY, recovery)
    path = root / f"docs/evidence/v{version}-workflow-artifacts.json"
    _write_json(path, manifest)
    dist = root / "dist"
    dist.mkdir()
    checksums = []
    # This helper assumes prepare_release has validated actual distributions.
    # These files exercise only its independent checksum-preservation boundary.
    for name in (f"neural_weight_lab-{version}-py3-none-any.whl", f"neural_weight_lab-{version}.tar.gz"):
        content = ("Authored preverified distribution checksum fixture: " + name).encode()
        (dist / name).write_bytes(content)
        checksums.append(f"{module.digest(content)}  {name}\n")
    (dist / "SHA256SUMS.txt").write_text("".join(checksums), encoding="ascii")
    (dist / "release-version.txt").write_text(version + "\n", encoding="ascii")
    output = dist / f"neural_weight_lab-{version}-reference-evidence.zip"
    return path, local, output, manifest


def _rewrite_artifact(module, manifest_path, local, manifest, entries, compression=zipfile.ZIP_DEFLATED):
    entry = manifest["artifacts"][0]
    path = local / (entry["name"] + ".zip")
    _zip(path, entries, compression)
    content = path.read_bytes()
    entry.update(bytes=len(content), sha256=module.digest(content))
    _write_json(manifest_path, manifest)
    return path


@pytest.mark.parametrize("version,count", [("0.6.0", 6), ("0.7.0", 3), ("0.8.0", 3), ("0.9.0", 3)])
def test_original_archives_are_preserved_deterministically_and_checksums_extended(archival, monkeypatch, tmp_path, version, count):
    path, local, output, manifest = _fixture(archival, monkeypatch, tmp_path / "first", version)
    initial_checksums = (output.parent / "SHA256SUMS.txt").read_bytes()
    originals = {entry["name"]: (local / (entry["name"] + ".zip")).read_bytes() for entry in manifest["artifacts"]}
    monkeypatch.setattr(archival, "download_artifact", lambda *_args: pytest.fail("Offline archival must not download"))
    monkeypatch.setattr(zipfile.ZipFile, "extract", lambda *_args, **_kwargs: pytest.fail("Archives must never be extracted"))
    monkeypatch.setattr(zipfile.ZipFile, "extractall", lambda *_args, **_kwargs: pytest.fail("Archives must never be extracted"))
    result = archival.archive_artifacts(path, version, output, local)
    assert result["artifacts"] == count and result["original_archives_unchanged"] is True
    assert result["inference_executed"] is False
    with zipfile.ZipFile(output) as outer:
        assert len(outer.namelist()) == count + 4
        assert outer.read("workflow-artifacts.json") == path.read_bytes()
        verification = json.loads(outer.read("archive-verification.json"))
        assert verification["archives_extracted"] is False
        assert verification["original_manifest_sha256"] == archival.digest(path.read_bytes())
        assert len(verification["artifacts"]) == count
        assert b"historical" in outer.read("README.md") and b"30-day" in outer.read("README.md")
        assert b"Attribution-ShareAlike 3.0" in outer.read("ATTRIBUTION.md")
        for name, content in originals.items():
            assert outer.read("artifacts/" + name + ".zip") == content
            assert (local / (name + ".zip")).read_bytes() == content
        assert all(info.date_time == (1980, 1, 1, 0, 0, 0) for info in outer.infolist())
    assert (output.parent / "SHA256SUMS.txt").read_bytes() == initial_checksums + f"{result['sha256']}  {output.name}\n".encode()
    assert archival.digest(output.read_bytes()) == result["sha256"]
    second = tmp_path / "second-dist"
    second.mkdir()
    for name in (f"neural_weight_lab-{version}-py3-none-any.whl", f"neural_weight_lab-{version}.tar.gz", "release-version.txt"):
        shutil.copyfile(output.parent / name, second / name)
    (second / "SHA256SUMS.txt").write_bytes(initial_checksums)
    repeated = archival.archive_artifacts(path, version, second / output.name, local)
    assert repeated["sha256"] == result["sha256"]
    with pytest.raises(FileExistsError, match="overwritten"):
        archival.archive_artifacts(path, version, output, local)


def test_v08_frozen_static_sources_are_verified_and_preserved_exactly(archival, monkeypatch, tmp_path):
    path, local, output, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture", "0.8.0")
    entry = manifest["artifacts"][0]
    original_path = local / (entry["name"] + ".zip")
    with zipfile.ZipFile(original_path) as archive:
        entries = [(name, archive.read(name)) for name in archive.namelist()]
    prefix = "integration/gpt2/sources/neural_weight_lab/static/"
    sources = {prefix + "app.js": b'export const label = "Frozen source";\n',
               prefix + "styles.css": b"body { color: #111; }\n",
               prefix + "index.html": b"<!doctype html><title>Frozen source</title>\n",
               prefix + "mark.svg": b'<svg xmlns="http://www.w3.org/2000/svg"><title>Frozen source</title></svg>\n'}
    _rewrite_artifact(archival, path, local, manifest, entries + list(sources.items()))
    original = original_path.read_bytes()
    result = archival.archive_artifacts(path, "0.8.0", output, local)
    assert result["original_archives_unchanged"] is True and result["inference_executed"] is False
    with zipfile.ZipFile(output) as outer:
        assert outer.read("artifacts/" + entry["name"] + ".zip") == original
        verification = json.loads(outer.read("archive-verification.json"))
    observed = next(item for item in verification["artifacts"] if item["name"] == entry["name"])
    observed_files = {item["path"]: item for item in observed["files"]}
    for name, value in sources.items():
        assert observed_files[name] == {"path": name, "bytes": len(value), "sha256": archival.digest(value)}


@pytest.mark.parametrize("suffix", [".js", ".css", ".html", ".svg"])
@pytest.mark.parametrize("change", ["invalid_utf8", "nul", "member_size"])
def test_v08_static_sources_still_require_bounded_utf8_text(archival, monkeypatch, tmp_path, suffix, change):
    path, local, output, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture", "0.8.0")
    entry = manifest["artifacts"][0]
    with zipfile.ZipFile(local / (entry["name"] + ".zip")) as archive:
        entries = [(name, archive.read(name)) for name in archive.namelist()]
    value = {"invalid_utf8": b"source\xff", "nul": b"source\x00", "member_size": b"a" * 4097}[change]
    if change == "member_size":
        monkeypatch.setattr(archival, "MAX_MEMBER_BYTES", 4096)
    name = "integration/gpt2/sources/neural_weight_lab/static/fixture" + suffix
    _rewrite_artifact(archival, path, local, manifest, entries + [(name, value)])
    original_checksums = (output.parent / "SHA256SUMS.txt").read_bytes()
    reason = {"invalid_utf8": "text records", "nul": "Binary content", "member_size": "expanded size"}[change]
    with pytest.raises(ValueError, match=reason):
        archival.archive_artifacts(path, "0.8.0", output, local)
    assert not output.exists()
    assert (output.parent / "SHA256SUMS.txt").read_bytes() == original_checksums


@pytest.mark.parametrize("version", ["0.6.0", "0.7.0", "0.8.0", "0.9.0"])
def test_windows_crlf_markers_preserve_original_checksum_prefix_and_artifact_bytes(archival, monkeypatch, tmp_path, version):
    path, local, output, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture", version)
    marker = (version + "\r\n").encode("ascii")
    (output.parent / "release-version.txt").write_bytes(marker)
    checksums_path = output.parent / "SHA256SUMS.txt"
    original_checksums = b"\r\n".join(checksums_path.read_bytes().splitlines()) + b"\r\n"
    checksums_path.write_bytes(original_checksums)
    originals = {entry["name"]: (local / (entry["name"] + ".zip")).read_bytes() for entry in manifest["artifacts"]}
    monkeypatch.setattr(archival, "download_artifact", lambda *_args: pytest.fail("CRLF verification must remain offline"))
    result = archival.archive_artifacts(path, version, output, local)
    assert (output.parent / "release-version.txt").read_bytes() == marker
    assert checksums_path.read_bytes() == original_checksums + f"{result['sha256']}  {output.name}\n".encode()
    with zipfile.ZipFile(output) as archive:
        for name, content in originals.items():
            assert archive.read("artifacts/" + name + ".zip") == content
            assert (local / (name + ".zip")).read_bytes() == content
    assert result["original_archives_unchanged"] is True and result["inference_executed"] is False


@pytest.mark.parametrize("marker", [b"0.6.0", b"0.6.0\r", b"0.6.0 \r\n", b"0.6.0\r\n\r\n", b"0.6.0\nignored\n"])
def test_version_marker_rejects_every_form_except_exact_lf_or_crlf(archival, monkeypatch, tmp_path, marker):
    _, _, output, _ = _fixture(archival, monkeypatch, tmp_path / "fixture")
    (output.parent / "release-version.txt").write_bytes(marker)
    with pytest.raises(ValueError, match="Prepared distribution version"):
        archival.verify_distributions(output.parent, "0.6.0")


@pytest.mark.parametrize("change", ["version", "repository", "run", "commit", "complete", "verified", "missing", "duplicate_id",
                                    "duplicate_name", "wrong_name", "oversize", "bool_id", "wrong_hash"])
def test_manifest_requires_exact_account_version_run_and_complete_artifact_set(archival, monkeypatch, tmp_path, change):
    path, local, output, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture")
    if change in {"version", "repository", "run", "commit"}:
        name, value = {"version": ("version", "0.7.0"), "repository": ("repository", "another-owner/neural-weight-lab"),
                       "run": ("run_id", "../123"), "commit": ("source_commit", "invalid")}[change]
        manifest[name] = value
    elif change in {"complete", "verified"}:
        manifest["artifact_set_complete" if change == "complete" else "current_run_verified"] = 1
    elif change == "missing":
        manifest["artifacts"].pop()
    elif change == "duplicate_id":
        manifest["artifacts"][1]["id"] = manifest["artifacts"][0]["id"]
    elif change == "duplicate_name":
        manifest["artifacts"][1]["name"] = manifest["artifacts"][0]["name"]
    elif change == "wrong_name":
        manifest["artifacts"][0]["name"] = "../../unexpected"
    elif change == "oversize":
        manifest["artifacts"][0]["bytes"] = archival.MAX_ARTIFACT_BYTES + 1
    elif change == "bool_id":
        manifest["artifacts"][0]["id"] = True
    else:
        manifest["artifacts"][0]["sha256"] = "0" * 64
    _write_json(path, manifest)
    original_checksums = (output.parent / "SHA256SUMS.txt").read_bytes()
    with pytest.raises(ValueError):
        archival.archive_artifacts(path, "0.6.0", output, local)
    assert not output.exists() and (output.parent / "SHA256SUMS.txt").read_bytes() == original_checksums


@pytest.mark.parametrize("change", ["wrong_account_environment", "project_version", "marker_version", "checksum", "extra_checksum",
                                    "duplicate_checksum", "missing_source", "output_version"])
def test_prepared_distributions_and_release_account_must_match_before_archival(archival, monkeypatch, tmp_path, change):
    path, local, output, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture")
    if change == "wrong_account_environment":
        monkeypatch.setenv("GITHUB_REPOSITORY", "another-owner/neural-weight-lab")
    elif change == "project_version":
        (archival.ROOT / "pyproject.toml").write_text('[project]\nname="neural-weight-lab"\nversion="0.7.0"\n', encoding="utf-8")
    elif change == "marker_version":
        (output.parent / "release-version.txt").write_bytes(b"0.7.0\n")
    elif change == "checksum":
        (output.parent / "neural_weight_lab-0.6.0-py3-none-any.whl").write_bytes(b"Changed distribution")
    elif change in {"extra_checksum", "duplicate_checksum"}:
        checksums = output.parent / "SHA256SUMS.txt"
        first = checksums.read_bytes().splitlines(keepends=True)[0]
        with checksums.open("ab") as stream:
            stream.write(first if change == "duplicate_checksum" else b"0" * 64 + b"  unexpected.zip\n")
    elif change == "missing_source":
        (output.parent / "neural_weight_lab-0.6.0.tar.gz").unlink()
    else:
        output = output.with_name("neural_weight_lab-0.7.0-reference-evidence.zip")
    monkeypatch.setattr(archival, "download_artifact", lambda *_args: pytest.fail("Identity checks must precede downloads"))
    with pytest.raises((ValueError, OSError)):
        archival.archive_artifacts(path, "0.6.0", output, local)
    assert not output.exists()


@pytest.mark.parametrize("change", ["traversal", "absolute", "backslash", "drive", "windows_device", "duplicate", "case_collision", "symlink",
                                    "parent_collision", "weights", "weights_case", "cache", "tokenizer", "nested_zip", "binary",
                                    "member_size", "total_size", "member_count", "compression_ratio", "encrypted", "crc",
                                    "missing_notice", "different_run", "different_commit", "different_repository"])
def test_original_zip_safety_and_identity_are_validated_without_extraction(archival, monkeypatch, tmp_path, change):
    path, local, output, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture")
    entry = manifest["artifacts"][0]
    original_path = local / (entry["name"] + ".zip")
    with zipfile.ZipFile(original_path) as archive:
        entries = [(name, archive.read(name)) for name in archive.namelist()]
    names = {"traversal": "../escape.json", "absolute": "/escape.json", "backslash": "..\\escape.json",
             "drive": "C:/escape.json", "windows_device": "NUL.json", "weights": "model.safetensors", "weights_case": "model.SAFETENSORS",
             "cache": "hub/models--fixture/snapshots/config.json", "tokenizer": "tokenizer.json", "nested_zip": "other.zip"}
    if change in names:
        entries.append((names[change], b"authored fixture"))
    elif change == "duplicate":
        entries.append(entries[-1])
    elif change == "case_collision":
        entries.extend([("Extra.json", b"{}"), ("extra.json", b"{}")])
    elif change == "symlink":
        info = zipfile.ZipInfo("outside.json")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        entries.append((info, b"../outside.json"))
    elif change == "parent_collision":
        entries.extend([("collision.json", b"{}"), ("collision.json/child.json", b"{}")])
    elif change == "binary":
        entries.append(("binary.json", b"\x00\xff\x00"))
    elif change == "member_size":
        monkeypatch.setattr(archival, "MAX_MEMBER_BYTES", 10)
    elif change == "total_size":
        monkeypatch.setattr(archival, "MAX_UNCOMPRESSED_BYTES", 10)
    elif change == "member_count":
        monkeypatch.setattr(archival, "MAX_MEMBERS", 2)
    elif change == "compression_ratio":
        entries.append(("oversized-compression.json", b"a" * (2 * 1024 * 1024)))
    elif change == "missing_notice":
        entries = [item for item in entries if item[0] != "NOTICE.md"]
    elif change.startswith("different_"):
        job = json.loads(dict(entries)["workflow-job-observation.json"])
        field, value = {"different_run": ("run_id", "654321"), "different_commit": ("source_commit", "b" * 40),
                        "different_repository": ("repository", "another-owner/neural-weight-lab")}[change]
        job[field] = value
        entries = [(name, archival.canonical(job) if name == "workflow-job-observation.json" else value) for name, value in entries]
    original_path = _rewrite_artifact(archival, path, local, manifest, entries,
                                     zipfile.ZIP_STORED if change == "crc" else zipfile.ZIP_DEFLATED)
    if change in {"encrypted", "crc"}:
        content = bytearray(original_path.read_bytes())
        if change == "encrypted":
            local_offset, central_offset = content.index(b"PK\x03\x04"), content.index(b"PK\x01\x02")
            for offset in (local_offset + 6, central_offset + 8):
                struct.pack_into("<H", content, offset, struct.unpack_from("<H", content, offset)[0] | 1)
        else:
            offset = content.index(b"Authored fixture notice")
            content[offset] = ord("X")
        original_path.write_bytes(content)
        manifest["artifacts"][0].update(bytes=len(content), sha256=archival.digest(content))
        _write_json(path, manifest)
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        archival.archive_artifacts(path, "0.6.0", output, local)
    assert not output.exists()
    assert len((output.parent / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()) == 2


@pytest.mark.parametrize("target", ["manifest", "artifact", "local_directory", "checksum", "wheel", "output"])
def test_archival_rejects_symbolic_link_inputs_and_outputs(archival, monkeypatch, tmp_path, target):
    path, local, output, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture")
    original = {"manifest": path, "artifact": local / (manifest["artifacts"][0]["name"] + ".zip"),
                "local_directory": local, "checksum": output.parent / "SHA256SUMS.txt",
                "wheel": output.parent / "neural_weight_lab-0.6.0-py3-none-any.whl", "output": output}[target]
    moved = tmp_path / ("moved-" + original.name)
    if original.exists():
        original.rename(moved)
    else:
        moved.write_bytes(b"Existing unrelated bytes must not change")
    try:
        original.symlink_to(moved, target_is_directory=target == "local_directory")
    except OSError:
        pytest.skip("Symbolic links are unavailable for this operating-system account")
    with pytest.raises((ValueError, OSError)):
        archival.archive_artifacts(path, "0.6.0", output, local)
    if target == "output":
        assert moved.read_bytes() == b"Existing unrelated bytes must not change"


def test_online_download_uses_fixed_github_read_endpoint_and_never_prints_credentials(archival, monkeypatch, tmp_path, capsys):
    data = b"Authored original archive byte stream"
    entry = {"id": 123, "bytes": len(data)}
    monkeypatch.setenv("GH_TOKEN", "secret-authored-token-never-print")
    captured = {}

    class Process:
        def __init__(self, command, **kwargs):
            captured.update(command=command, **kwargs)
            self.stdout = io.BytesIO(data)
            self.returncode = 0

        def poll(self):
            return self.returncode

        def wait(self):
            return self.returncode

        def kill(self):
            self.returncode = -1

    monkeypatch.setattr(archival.subprocess, "Popen", Process)
    destination = tmp_path / "original.zip"
    archival.download_artifact(entry, archival.REPOSITORY, destination)
    assert destination.read_bytes() == data
    assert captured["command"] == ["gh", "api", "--hostname", "github.com", "repos/DAWNCR0W/neural-weight-lab/actions/artifacts/123/zip"]
    assert captured["stderr"] is archival.subprocess.DEVNULL
    assert captured["env"]["GH_TOKEN"] == "secret-authored-token-never-print"
    assert "secret-authored-token" not in " ".join(captured["command"])
    assert "secret-authored-token" not in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["oversized", "truncated", "failed", "missing_token"])
def test_online_download_failure_is_bounded_and_never_reported_as_complete(archival, monkeypatch, tmp_path, mode):
    monkeypatch.setenv("GH_TOKEN", "authored-token")
    data = b"too many bytes" if mode == "oversized" else b"no" if mode == "truncated" else b"four"
    if mode == "missing_token":
        monkeypatch.delenv("GH_TOKEN")
    created = []

    class Process:
        def __init__(self, *_args, **_kwargs):
            created.append(self)
            self.stdout = io.BytesIO(data)
            self.returncode = 1 if mode == "failed" else 0

        def poll(self):
            return self.returncode

        def wait(self):
            return self.returncode

        def kill(self):
            self.returncode = -1

    monkeypatch.setattr(archival.subprocess, "Popen", Process)
    with pytest.raises((ValueError, PermissionError)):
        archival.download_artifact({"id": 123, "bytes": 4}, archival.REPOSITORY, tmp_path / "download.zip")
    if mode == "missing_token":
        assert created == []


def test_distribution_changes_during_preparation_block_archive_and_checksum_publication(archival, monkeypatch, tmp_path):
    path, local, output, _ = _fixture(archival, monkeypatch, tmp_path / "fixture")
    original_checksums = (output.parent / "SHA256SUMS.txt").read_bytes()
    validate = archival.validate_zip

    def change_distribution_after_zip_verification(*args):
        result = validate(*args)
        (output.parent / "neural_weight_lab-0.6.0-py3-none-any.whl").write_bytes(b"Changed during archival")
        return result

    monkeypatch.setattr(archival, "validate_zip", change_distribution_after_zip_verification)
    with pytest.raises(ValueError, match="checksum"):
        archival.archive_artifacts(path, "0.6.0", output, local)
    assert not output.exists()
    assert (output.parent / "SHA256SUMS.txt").read_bytes() == original_checksums


@pytest.mark.parametrize("version,source_role,target_role", [
    ("0.6.0", "shared-freeze", "generation-qwen2.5"),
    ("0.6.0", "generation-qwen2.5", "generation-smollm2"),
    ("0.6.0", "integration-gpt2", "integration-smollm2"),
    ("0.7.0", "shared-freeze", "generation-qwen2.5"),
    ("0.7.0", "generation-qwen2.5", "generation-smollm2"),
])
def test_original_zip_cannot_be_relabeled_as_another_job_or_model_role(archival, monkeypatch, tmp_path, version, source_role, target_role):
    _, local, _, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture", version)
    source = next(item for item in manifest["artifacts"] if f"-{source_role}-" in item["name"])
    target = next(item for item in manifest["artifacts"] if f"-{target_role}-" in item["name"])
    relabeled = {**source, "name": target["name"]}
    with pytest.raises(ValueError, match="role"):
        archival.validate_zip(local / (source["name"] + ".zip"), relabeled, manifest)


@pytest.mark.parametrize("version", ["0.6.0", "0.7.0"])
def test_inner_job_ref_must_match_the_named_reference_workflow(archival, monkeypatch, tmp_path, version):
    path, local, _, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture", version)
    entry = manifest["artifacts"][0]
    with zipfile.ZipFile(local / (entry["name"] + ".zip")) as archive:
        entries = [(name, archive.read(name)) for name in archive.namelist()]
    observation = json.loads(dict(entries)["workflow-job-observation.json"])
    observation["ref"] = "refs/heads/main"
    entries = [(name, archival.canonical(observation) if name == "workflow-job-observation.json" else value) for name, value in entries]
    archive_path = _rewrite_artifact(archival, path, local, manifest, entries)
    with pytest.raises(ValueError, match="ref"):
        archival.validate_zip(archive_path, entry, manifest)


@pytest.mark.parametrize("version", ["0.6.0", "0.7.0"])
def test_failed_model_attempt_without_completed_records_remains_preservable(archival, monkeypatch, tmp_path, version):
    path, local, _, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture", version)
    entry = manifest["artifacts"][0]
    with zipfile.ZipFile(local / (entry["name"] + ".zip")) as archive:
        observation = json.loads(archive.read("workflow-job-observation.json"))
        notice = archive.read("NOTICE.md")
    observation["job_status"] = "failure"
    archive_path = _rewrite_artifact(archival, path, local, manifest, [
        ("workflow-job-observation.json", archival.canonical(observation)), ("NOTICE.md", notice),
        ("operational/failure.json", b'{"status":"failed","aggregate":null}')])
    result = archival.validate_zip(archive_path, entry, manifest)
    assert any(item["path"] == "operational/failure.json" for item in result["files"])


def test_integration_freeze_model_must_match_its_artifact_role(archival, monkeypatch, tmp_path):
    _, local, _, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture")
    entry = next(item for item in manifest["artifacts"] if "-integration-gpt2-" in item["name"])
    path = local / (entry["name"] + ".zip")
    with zipfile.ZipFile(path) as archive:
        entries = [(name, archive.read(name)) for name in archive.namelist()]
    freeze_path = "integration/gpt2/recovery-freeze-observation.json"
    freeze = json.loads(dict(entries)[freeze_path])
    freeze["model"] = "smollm2"
    _zip(path, [(name, archival.canonical(freeze) if name == freeze_path else value) for name, value in entries])
    content = path.read_bytes()
    entry.update(bytes=len(content), sha256=archival.digest(content))
    with pytest.raises(ValueError, match="role"):
        archival.validate_zip(path, entry, manifest)


def test_manifest_rejects_duplicate_keys_and_unverified_flags(archival, monkeypatch, tmp_path):
    path, _, _, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture")
    content = path.read_bytes()
    path.write_bytes(content.replace(b'"artifact_set_complete": true', b'"artifact_set_complete": true, "artifact_set_complete": false'))
    with pytest.raises(ValueError, match="Duplicate"):
        archival.validate_manifest(path, "0.6.0")
    manifest = copy.deepcopy(manifest)
    manifest["current_run_verified"] = False
    _write_json(path, manifest)
    with pytest.raises(ValueError):
        archival.validate_manifest(path, "0.6.0")


def test_release_checks_packaged_evidence_and_existing_four_asset_release_before_publication():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    release = workflow.split("  release:\n", 1)[1]
    assert "actions: read" in release
    assert '([$wheel, $source, $evidence, "SHA256SUMS.txt"] | sort)' in release
    publish = release.index('gh release create "$tag"')
    assert release.index('sha256sum "$evidence"') < release.index("sha256sum --check --strict SHA256SUMS.txt") < publish
    assert release.index('gh release view "$tag"') < release.index("refusing to overwrite it") < publish
    assert release.index('git/ref/tags/$tag') < release.index("refusing to reuse it") < publish
    assert '"dist/neural_weight_lab-$version-reference-evidence.zip"' in release[publish:]
    # A retry after publication must reach the same commit and build checks.
    assert "exit 0" not in release
    assert release.count("scripts/verify_published_release.py") == 1
    verification = release.index("scripts/verify_published_release.py")
    assert publish < release.rindex("\n          fi\n") < verification
    assert '--commit "$GITHUB_SHA" --built dist' in release[verification:]
    # The measured walkthroughs travel with the distributions. Publication
    # cannot fetch artifacts from a historical protocol run.
    assert "archive_reference_artifacts.py" not in workflow


def test_v09_single_missing_hidden_source_has_auditable_separate_recovery(archival, monkeypatch, tmp_path):
    path, local, output, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture", "0.9.0", source_recovery=True)
    originals = {entry["name"]: (local / (entry["name"] + ".zip")).read_bytes() for entry in manifest["artifacts"]}
    recovery_path = archival.ROOT / archival.V09_SOURCE_RECOVERY
    recovery = json.loads(recovery_path.read_bytes())
    result = archival.archive_artifacts(path, "0.9.0", output, local)
    assert result["original_archives_unchanged"] is True and result["inference_executed"] is False
    with zipfile.ZipFile(output) as archive:
        assert archive.read("runtime-source-recovery.json") == recovery_path.read_bytes()
        assert archive.read("recovered-sources/" + archival.V09_RECOVERY_PATH) == recovery["content"].encode()
        verified = json.loads(archive.read("archive-verification.json"))
        assert verified["source_recovery"]["original_zip_members_unchanged"] is True
        assert verified["source_recovery"]["sha256"] == archival.digest(recovery_path.read_bytes())
        identities = set()
        for entry in verified["artifacts"]:
            assert archive.read("artifacts/" + entry["name"] + ".zip") == originals[entry["name"]]
            sources = entry["source_verification"]
            assert sources["declared_files"] == 45 and sources["original_files"] == 44
            assert sources["all_source_hashes_verified"] is True
            assert len(sources["recovered_files"]) == 1
            assert sources["recovered_files"][0]["path"] == archival.V09_RECOVERY_PATH
            identities.add(sources["source_inventory_sha256"])
        assert len(identities) == 1


@pytest.mark.parametrize("change", ["missing_other", "tampered_present", "override_present", "override_changed_present",
                                    "undeclared_source", "missing_plan", "mismatched_plan", "shrunk_inventory",
                                    "different_inventory", "retained_record"])
def test_v09_recovery_cannot_conceal_missing_changed_or_overridden_original_sources(archival, monkeypatch, tmp_path, change):
    path, local, output, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture", "0.9.0", source_recovery=True)
    entry = manifest["artifacts"][0]
    original_path = local / (entry["name"] + ".zip")
    with zipfile.ZipFile(original_path) as archive:
        entries = [(name, archive.read(name)) for name in archive.namelist()]
    model = next(key for key in ("gpt2", "smollm2", "qwen2.5") if f"-{key}-" in entry["name"])
    prefix = f"integration/{model}/"
    source_name = prefix + "sources/neural_weight_lab/frozen_00.py"
    original = dict(entries)
    if change == "missing_other":
        entries = [(name, value) for name, value in entries if name != source_name]
    elif change == "tampered_present":
        entries = [(name, b"# Changed original source.\n" if name == source_name else value) for name, value in entries]
    elif change in {"override_present", "override_changed_present"}:
        recovery = json.loads((archival.ROOT / archival.V09_SOURCE_RECOVERY).read_bytes())
        value = recovery["content"].encode() if change == "override_present" else b"# Wrong present workflow.\n"
        entries.append((prefix + "sources/" + archival.V09_RECOVERY_PATH, value))
    elif change == "undeclared_source":
        entries.append((prefix + "sources/neural_weight_lab/undeclared.py", b"# Additional source.\n"))
    elif change == "missing_plan":
        entries = [(name, value) for name, value in entries if name != prefix + "frozen-plan.json"]
    elif change in {"mismatched_plan", "shrunk_inventory", "different_inventory"}:
        plan = json.loads(original[prefix + "frozen-plan.json"])
        if change == "shrunk_inventory":
            plan["source_code_sha256"].pop(archival.V09_RECOVERY_PATH)
        else:
            plan["source_code_sha256"]["neural_weight_lab/frozen_00.py"] = archival.digest(b"# Changed source and plan.\n")
        entries = [(name, archival.canonical(plan) if name == prefix + "frozen-plan.json" else value) for name, value in entries]
        if change != "mismatched_plan":
            summary = json.loads(original[prefix + "summary.json"])
            summary.update(plan=plan, plan_sha256=archival.digest(archival.canonical(plan)))
            entries = [(name, archival.canonical(summary) if name == prefix + "summary.json" else value) for name, value in entries]
            _write_json(archival.ROOT / f"docs/evidence/v0.9.0-runtime-{model}.json", summary)
            if change == "different_inventory":
                entries = [(name, b"# Changed source and plan.\n" if name == source_name else value) for name, value in entries]
    else:
        retained_path = archival.ROOT / f"docs/evidence/v0.9.0-runtime-{model}.json"
        retained = json.loads(retained_path.read_bytes())
        retained["changed_after_archival"] = True
        _write_json(retained_path, retained)
    _rewrite_artifact(archival, path, local, manifest, entries)
    checksums = (output.parent / "SHA256SUMS.txt").read_bytes()
    with pytest.raises(ValueError):
        archival.archive_artifacts(path, "0.9.0", output, local)
    assert not output.exists() and (output.parent / "SHA256SUMS.txt").read_bytes() == checksums


@pytest.mark.parametrize("change", ["missing", "run", "commit", "path", "url", "bytes", "hash", "content", "reason", "extra"])
def test_v09_source_recovery_requires_exact_identity_and_disclosure(archival, monkeypatch, tmp_path, change):
    path, local, output, _ = _fixture(archival, monkeypatch, tmp_path / "fixture", "0.9.0", source_recovery=True)
    recovery_path = archival.ROOT / archival.V09_SOURCE_RECOVERY
    value = json.loads(recovery_path.read_bytes())
    if change == "missing":
        recovery_path.unlink()
    else:
        key, replacement = {"run": ("run_id", "123"), "commit": ("source_commit", "0" * 40),
            "path": ("path", ".github/workflows/unrelated.yml"), "url": ("source_url", "https://example.invalid/source"),
            "bytes": ("bytes", value["bytes"] + 1), "hash": ("sha256", "0" * 64),
            "content": ("content", value["content"] + "# Changed.\n"), "reason": ("reason", ""),
            "extra": ("unverified_override", True)}[change]
        value[key] = replacement
        _write_json(recovery_path, value)
    checksums = (output.parent / "SHA256SUMS.txt").read_bytes()
    with pytest.raises((ValueError, FileNotFoundError)):
        archival.archive_artifacts(path, "0.9.0", output, local)
    assert not output.exists() and (output.parent / "SHA256SUMS.txt").read_bytes() == checksums


def test_v09_source_recovery_must_match_the_current_full_source_inventory(archival, monkeypatch, tmp_path):
    _, _, _, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture", "0.9.0", source_recovery=True)
    recovery_path = archival.ROOT / archival.V09_SOURCE_RECOVERY
    recovery = json.loads(recovery_path.read_bytes())
    archival.validate_source_recovery(recovery_path, manifest, {archival.V09_RECOVERY_PATH: recovery["sha256"]})
    with pytest.raises(ValueError, match="complete frozen implementation"):
        archival.validate_source_recovery(recovery_path, manifest, {archival.V09_RECOVERY_PATH: "0" * 64})


def test_v09_hidden_omission_is_not_repaired_for_another_workflow_run(archival, monkeypatch, tmp_path):
    path, local, output, manifest = _fixture(archival, monkeypatch, tmp_path / "fixture", "0.9.0")
    entry = manifest["artifacts"][0]
    with zipfile.ZipFile(local / (entry["name"] + ".zip")) as archive:
        entries = [(name, archive.read(name)) for name in archive.namelist()
                   if not name.endswith("/sources/" + archival.V09_RECOVERY_PATH)]
    _rewrite_artifact(archival, path, local, manifest, entries)
    with pytest.raises(ValueError, match="missing without the declared recovery"):
        archival.archive_artifacts(path, "0.9.0", output, local)
    assert not output.exists()


def _v09_two_attempt_fixture(module, monkeypatch, temporary):
    prior_root, current_root = temporary / "prior", temporary / "current"
    prior_path, prior_local, _, prior = _fixture(module, monkeypatch, prior_root, "0.9.0",
                                               source_recovery=True, source_note=" from attempt01")
    path, local, output, manifest = _fixture(module, monkeypatch, current_root, "0.9.0",
                                           source_note=" from attempt02")
    for source in (prior_root / "docs/evidence").iterdir():
        target = current_root / "docs/evidence" / source.name.replace("v0.9.0-", "v0.9.0-attempt01-", 1)
        shutil.copyfile(source, target)
    for source in prior_local.iterdir():
        shutil.copyfile(source, local / source.name)
    prior_path = current_root / "docs/evidence/v0.9.0-attempt01-workflow-artifacts.json"
    return path, local, output, manifest, prior_path, prior


def test_v09_current_and_historical_original_zips_keep_their_distinct_source_freezes(archival, monkeypatch, tmp_path):
    path, local, output, current, prior_path, prior = _v09_two_attempt_fixture(archival, monkeypatch, tmp_path)
    prefix = "history/v0.9.0-attempt01/"
    checksums = (output.parent / "SHA256SUMS.txt").read_bytes()
    originals = {item["name"] + ".zip": (local / (item["name"] + ".zip")).read_bytes()
                 for item in current["artifacts"] + prior["artifacts"]}
    assert all(item["name"].startswith("v09-runtime-attempt02-") for item in current["artifacts"])
    assert all(item["name"].startswith("v09-runtime-attempt01-") for item in prior["artifacts"])
    monkeypatch.setattr(archival, "download_artifact", lambda *_args: pytest.fail("Local archival must remain offline"))
    monkeypatch.setattr(zipfile.ZipFile, "extract", lambda *_args, **_kwargs: pytest.fail("Original ZIPs must not be extracted"))
    monkeypatch.setattr(zipfile.ZipFile, "extractall", lambda *_args, **_kwargs: pytest.fail("Original ZIPs must not be extracted"))
    result = archival.archive_artifacts(path, "0.9.0", output, local)
    assert result["artifacts"] == 3 and result["historical_artifacts"] == 3
    assert result["original_archives_unchanged"] is True and result["inference_executed"] is False
    with zipfile.ZipFile(output) as archive:
        expected = {"README.md", "ATTRIBUTION.md", "workflow-artifacts.json", "archive-verification.json",
                    prefix + "workflow-artifacts.json", prefix + "runtime-source-recovery.json",
                    prefix + "recovered-sources/" + archival.V09_RECOVERY_PATH}
        for manifest, outer_prefix in ((current, ""), (prior, prefix)):
            for entry in manifest["artifacts"]:
                name = entry["name"] + ".zip"
                expected.add(outer_prefix + "artifacts/" + name)
                assert archive.read(outer_prefix + "artifacts/" + name) == originals[name]
                assert (local / name).read_bytes() == originals[name]
        assert set(archive.namelist()) == expected
        assert archive.read("workflow-artifacts.json") == path.read_bytes()
        assert archive.read(prefix + "workflow-artifacts.json") == prior_path.read_bytes()
        recovery_path = archival.ROOT / "docs/evidence/v0.9.0-attempt01-runtime-source-recovery.json"
        assert archive.read(prefix + "runtime-source-recovery.json") == recovery_path.read_bytes()
        assert archive.read(prefix + "recovered-sources/" + archival.V09_RECOVERY_PATH) == json.loads(recovery_path.read_bytes())["content"].encode()
        verification = json.loads(archive.read("archive-verification.json"))
    historical = verification["historical_runs"]
    assert len(historical) == 1 and historical[0]["run_id"] == archival.V09_RECOVERY_RUN
    assert historical[0]["source_commit"] == archival.V09_RECOVERY_COMMIT
    assert historical[0]["original_manifest_sha256"] == archival.digest(prior_path.read_bytes())
    assert historical[0]["original_archives_unchanged"] is True
    current_sources = [item["source_verification"] for item in verification["artifacts"]]
    prior_sources = [item["source_verification"] for item in historical[0]["artifacts"]]
    assert all(item["declared_files"] == item["original_files"] == 45 and item["recovered_files"] == [] for item in current_sources)
    assert all(item["declared_files"] == 45 and item["original_files"] == 44 and len(item["recovered_files"]) == 1 for item in prior_sources)
    current_identity = {item["source_inventory_sha256"] for item in current_sources}
    prior_identity = {item["source_inventory_sha256"] for item in prior_sources}
    assert len(current_identity) == len(prior_identity) == 1 and current_identity != prior_identity
    assert (output.parent / "SHA256SUMS.txt").read_bytes() == checksums + f"{result['sha256']}  {output.name}\n".encode()


@pytest.mark.parametrize("change", ["current_zip", "historical_zip", "current_source", "historical_source",
                                    "historical_record", "historical_inventory", "historical_recovery",
                                    "missing_historical_zip", "historical_manifest_identity"])
def test_v09_either_attempt_tampering_blocks_archive_and_checksum_publication(archival, monkeypatch, tmp_path, change):
    path, local, output, current, prior_path, prior = _v09_two_attempt_fixture(archival, monkeypatch, tmp_path)
    manifest = current if change.startswith("current_") else prior
    manifest_path = path if change.startswith("current_") else prior_path
    entry = manifest["artifacts"][0]
    original = local / (entry["name"] + ".zip")
    if change in {"current_zip", "historical_zip"}:
        original.write_bytes(original.read_bytes() + b"\n")
    elif change == "missing_historical_zip":
        original.unlink()
    elif change == "historical_manifest_identity":
        prior["source_commit"] = "0" * 40
        _write_json(prior_path, prior)
    elif change == "historical_recovery":
        recovery_path = archival.ROOT / "docs/evidence/v0.9.0-attempt01-runtime-source-recovery.json"
        recovery = json.loads(recovery_path.read_bytes())
        recovery["content"] += "# Rewritten recovery.\n"
        _write_json(recovery_path, recovery)
    elif change == "historical_record":
        retained_path = archival.ROOT / "docs/evidence/v0.9.0-attempt01-runtime-gpt2.json"
        retained = json.loads(retained_path.read_bytes())
        retained["relabelled_as_current"] = True
        _write_json(retained_path, retained)
    else:
        with zipfile.ZipFile(original) as archive:
            entries = [(name, archive.read(name)) for name in archive.namelist()]
        model = next(key for key in ("gpt2", "smollm2", "qwen2.5") if f"-{key}-" in entry["name"])
        prefix = f"integration/{model}/"
        source_name = prefix + "sources/neural_weight_lab/frozen_00.py"
        replacement = b"# Consistently rewritten source from only one model.\n"
        replacements = {source_name: replacement}
        if change == "historical_inventory":
            plan = json.loads(dict(entries)[prefix + "frozen-plan.json"])
            plan["source_code_sha256"]["neural_weight_lab/frozen_00.py"] = archival.digest(replacement)
            summary = json.loads(dict(entries)[prefix + "summary.json"])
            summary.update(plan=plan, plan_sha256=archival.digest(archival.canonical(plan)))
            replacements.update({prefix + "frozen-plan.json": archival.canonical(plan),
                                 prefix + "summary.json": archival.canonical(summary)})
            _write_json(archival.ROOT / f"docs/evidence/v0.9.0-attempt01-runtime-{model}.json", summary)
        _rewrite_artifact(archival, manifest_path, local, manifest,
                          [(name, replacements.get(name, value)) for name, value in entries])
    checksums = (output.parent / "SHA256SUMS.txt").read_bytes()
    with pytest.raises((ValueError, FileNotFoundError)):
        archival.archive_artifacts(path, "0.9.0", output, local)
    assert not output.exists()
    assert (output.parent / "SHA256SUMS.txt").read_bytes() == checksums


def test_v09_combined_history_budget_applies_even_when_each_run_individually_fits(archival, monkeypatch, tmp_path):
    path, local, output, current, _, prior = _v09_two_attempt_fixture(archival, monkeypatch, tmp_path)
    individual = max(sum(item["bytes"] for item in manifest["artifacts"]) for manifest in (current, prior))
    monkeypatch.setattr(archival, "MAX_TOTAL_ARTIFACT_BYTES", individual + 1)
    checksums = (output.parent / "SHA256SUMS.txt").read_bytes()
    with pytest.raises(ValueError, match="Combined current and historical artifacts exceed"):
        archival.archive_artifacts(path, "0.9.0", output, local)
    assert not output.exists() and (output.parent / "SHA256SUMS.txt").read_bytes() == checksums


@pytest.mark.parametrize("name", ["workflow-artifacts", "runtime-source-recovery"])
def test_v09_historical_metadata_changes_during_construction_are_rejected(archival, monkeypatch, tmp_path, name):
    path, local, output, _, _, _ = _v09_two_attempt_fixture(archival, monkeypatch, tmp_path)
    original_validate = archival.validate_zip
    changed = False

    def validate_then_change_metadata(*args, **kwargs):
        nonlocal changed
        result = original_validate(*args, **kwargs)
        if len(args) > 4 and args[4] and not changed:
            target = archival.ROOT / f"docs/evidence/v0.9.0-attempt01-{name}.json"
            target.write_bytes(target.read_bytes() + b" ")
            changed = True
        return result

    monkeypatch.setattr(archival, "validate_zip", validate_then_change_metadata)
    checksums = (output.parent / "SHA256SUMS.txt").read_bytes()
    with pytest.raises(ValueError, match="Historical evidence metadata changed"):
        archival.archive_artifacts(path, "0.9.0", output, local)
    assert changed and not output.exists()
    assert (output.parent / "SHA256SUMS.txt").read_bytes() == checksums
