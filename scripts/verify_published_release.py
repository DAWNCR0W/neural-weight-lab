"""Verify the published GitHub tag and download all four workbench assets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


CHECKSUMS = "SHA256SUMS.txt"


def asset_names(tag):
    if not re.fullmatch(r"v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", tag):
        raise ValueError("Expected a stable release tag such as v0.11.0")
    stem = "neural_weight_lab-" + tag[1:]
    return {stem + "-py3-none-any.whl", stem + ".tar.gz", stem + "-reference-evidence.zip", CHECKSUMS}


def check_metadata(tag, release, reference, commit=None):
    names = asset_names(tag)
    sha = release.get("target_commitish")
    if (release.get("tag_name") != tag or release.get("draft") is not False
            or release.get("prerelease") is not False or not release.get("published_at")):
        raise ValueError("Expected the published stable release for the requested tag")
    if (not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha)
            or (commit is not None and sha != commit) or reference.get("ref") != "refs/tags/" + tag
            or reference["object"].get("type") != "commit" or reference["object"].get("sha") != sha):
        raise ValueError("Release target and tag must point to the same verified commit")
    assets = release["assets"]
    if len(assets) != len(names) or {asset["name"] for asset in assets} != names:
        raise ValueError("Expected exactly four distinct workbench assets")
    for asset in assets:
        if (asset.get("state") != "uploaded" or type(asset.get("size")) is not int or asset["size"] <= 0
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", asset.get("digest") or "")):
            raise ValueError(f"Incomplete asset metadata for {asset['name']}")
    return sha


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(data)
    return result.hexdigest()


def check_files(tag, assets, folder, built=None):
    names = asset_names(tag)
    if {path.name for path in folder.iterdir()} != names:
        raise ValueError("Downloaded filenames differ from the expected release")
    checksums = set()
    for asset in assets:
        name = asset["name"]
        if name not in names:
            raise ValueError("Unexpected asset name")
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != asset["size"]:
            raise ValueError(f"Downloaded size or type mismatch for {name}")
        actual = digest(path)
        if "sha256:" + actual != asset["digest"]:
            raise ValueError(f"GitHub digest mismatch for {name}")
        if built is not None and digest(built / name) != actual:
            raise ValueError(f"Published bytes differ from the tested build for {name}")
        if name != CHECKSUMS:
            checksums.add(f"{actual}  {name}")
    lines = (folder / CHECKSUMS).read_text(encoding="ascii").splitlines()
    if len(lines) != len(names) - 1 or set(lines) != checksums:
        raise ValueError("Published checksums must identify the three downloaded artifacts exactly once")


def gh(*arguments):
    return subprocess.run(["gh", *arguments], check=True, stdout=subprocess.PIPE,
                          encoding="utf-8", timeout=120).stdout


def verify(repo, tag, folder, *, commit=None, built=None):
    asset_names(tag)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("Use an owner/repository name")
    release = json.loads(gh("api", f"repos/{repo}/releases/tags/{tag}"))
    ref = json.loads(gh("api", f"repos/{repo}/git/ref/tags/{tag}"))
    sha = check_metadata(tag, release, ref, commit)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Use a new or empty download directory")
    folder.mkdir(parents=True, exist_ok=True)
    gh("release", "download", tag, "--repo", repo, "--dir", str(folder))
    check_files(tag, release["assets"], folder, built)
    print(f"Verified {repo} {tag} at {sha}, all four asset digests and the three checksums.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--commit", help="Also require this full commit SHA")
    parser.add_argument("--built", type=Path, help="Compare with the original CI build artifacts")
    parser.add_argument("--output", type=Path, help="Keep verified downloads in this empty directory")
    args = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory() as directory:
            verify(args.repo, args.tag, args.output or Path(directory), commit=args.commit, built=args.built)
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
        print(f"Release verification failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
