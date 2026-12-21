"""Check publication identity independently of package construction."""
import hashlib
import json
from pathlib import Path
import shutil

import pytest


TAG = "v0.11.0"
COMMIT = "ab" * 20


@pytest.fixture
def verifier(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_published_release
    return verify_published_release


def asset(path):
    return {"name": path.name, "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
            "size": path.stat().st_size, "state": "uploaded"}


@pytest.fixture
def published(verifier, tmp_path):
    folder = tmp_path / "release"
    folder.mkdir()
    manifest = []
    for name in sorted(verifier.asset_names(TAG) - {verifier.CHECKSUMS}):
        path = folder / name
        path.write_bytes(name.encode("ascii"))
        manifest.append(f"{verifier.digest(path)}  {name}\n")
    (folder / verifier.CHECKSUMS).write_text("".join(manifest), encoding="ascii")
    release = {"tag_name": TAG, "target_commitish": COMMIT, "draft": False, "prerelease": False,
               "published_at": "2026-12-21T00:00:00Z", "assets": [asset(path) for path in sorted(folder.iterdir())]}
    reference = {"ref": "refs/tags/" + TAG, "object": {"type": "commit", "sha": COMMIT}}
    return folder, release, reference


def test_verifier_downloads_only_verified_public_release(verifier, published, monkeypatch, tmp_path):
    source, release, reference = published
    output = tmp_path / "saved"
    repo = "owner/repo"
    requests = []

    def gh(*args):
        requests.append(args)
        if args == ("api", f"repos/{repo}/releases/tags/{TAG}"):
            return json.dumps(release)
        if args == ("api", f"repos/{repo}/git/ref/tags/{TAG}"):
            return json.dumps(reference)
        assert args == ("release", "download", TAG, "--repo", repo, "--dir", str(output))
        shutil.copytree(source, output, dirs_exist_ok=True)

    monkeypatch.setattr(verifier, "gh", gh)
    verifier.verify(repo, TAG, output, commit=COMMIT, built=source)
    assert len(requests) == 3
    with pytest.raises(ValueError, match="empty"):
        verifier.verify(repo, TAG, output)
    assert len(requests) == 5
    with pytest.raises(ValueError, match="commit"):
        verifier.verify(repo, TAG, tmp_path / "unused", commit="cd" * 20)
    assert len(requests) == 7 and not (tmp_path / "unused").exists()


@pytest.mark.parametrize("field", [
    "tag_name", "target_commitish", "draft", "prerelease", "published_at", "ref", "type", "sha",
    "missing", "duplicate", "extra", "state", "size", "digest",
])
def test_invalid_release_metadata_is_rejected(verifier, published, field):
    _, release, ref = published
    assert verifier.check_metadata(TAG, release, ref, COMMIT) == COMMIT
    assets = release["assets"]
    if field in {"tag_name", "target_commitish", "published_at"}:
        release[field] = ""
    elif field in {"draft", "prerelease"}:
        release[field] = True
    elif field == "ref":
        ref[field] = "refs/heads/main"
    elif field in {"type", "sha"}:
        ref["object"][field] = "tag"
    elif field == "missing":
        assets.pop()
    elif field == "duplicate":
        assets[-1] = assets[0]
    elif field == "extra":
        assets.append(dict(assets[0], name="surprise"))
    elif field in {"state", "digest", "size"}:
        assets[0][field] = None
    with pytest.raises(ValueError):
        verifier.check_metadata(TAG, release, ref)


@pytest.mark.parametrize("problem", ["checksum", "digest", "size", "extra", "build", "duplicate", "missing"])
def test_incomplete_or_changed_download_fails_verification(verifier, published, tmp_path, problem):
    folder, release, _ = published
    built = tmp_path / "built"
    files = release["assets"]
    checksums = folder / verifier.CHECKSUMS
    wheel = next(folder.glob("*.whl"))
    if problem in {"checksum", "duplicate", "missing"}:
        lines = checksums.read_text(encoding="ascii").splitlines()
        if problem == "checksum":
            lines[1] = "0" * 64 + lines[1][64:]
        elif problem == "duplicate":
            lines.append(lines[0])
        else:
            lines.pop()
        checksums.write_text("\n".join(lines) + "\n", encoding="ascii")
        files = [asset(path) for path in folder.iterdir()]
    elif problem == "size":
        wheel.write_bytes(b"")
    elif problem == "digest":
        wheel.write_bytes(b"x" * wheel.stat().st_size)
    elif problem == "extra":
        (folder / "extra").write_bytes(b"unexpected")
    elif problem == "build":
        shutil.copytree(folder, built)
        (built / wheel.name).write_bytes(b"a different artifact")
    with pytest.raises(ValueError):
        verifier.check_files(TAG, files, folder, built if problem == "build" else None)
