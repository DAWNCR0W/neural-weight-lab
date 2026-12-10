#!/usr/bin/env python3
"""Preserve original verified Actions ZIPs as one durable release asset.

Python 3.11+, standard library only. No inference, archive extraction or remote
write occurs here. Online downloads use the existing GH_TOKEN with gh api.

The root-owned manifest has schema nwl-workflow-artifact-archive-v1 and exact
fields: version, repository, run_id (decimal string), source_commit (40 hex),
artifact_set_complete=true, current_run_verified=true, and artifacts. Each
artifact has id (positive integer), name, bytes (original ZIP byte length), and
sha256. Local mode reads DIR/<artifact-name>.zip under the same verification.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tempfile
import threading
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "DAWNCR0W/neural-weight-lab"
SCHEMA = "nwl-workflow-artifact-archive-v1"
RUNTIME_RELEASES = {"0.8.0": "v08", "0.9.0": "v09"}
MAX_MANIFEST_BYTES = 64 * 1024
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_TOTAL_ARTIFACT_BYTES = 256 * 1024 * 1024
MAX_MEMBER_BYTES = 32 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 128 * 1024 * 1024
MAX_MEMBERS = 4096
MAX_COMPRESSION_RATIO = 1000
DOWNLOAD_TIMEOUT_SECONDS = 60
# Frozen package sources include the shipped web UI. These extensions still
# pass the same bounded UTF-8, NUL, path and compression validation as records.
TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".txt", ".log", ".py", ".toml", ".yml", ".yaml", ".sha256", ".in",
                 ".js", ".css", ".html", ".svg"}
FORBIDDEN_SUFFIXES = {".safetensors", ".pt", ".pth", ".bin", ".gguf", ".onnx", ".ckpt", ".h5", ".hdf5",
                      ".npy", ".npz", ".pkl", ".pickle", ".parquet", ".arrow", ".zip", ".gz", ".tar"}
MODEL_ASSET_NAMES = {"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json", "generation_config.json"}

README = """# Durable raw reference evidence

This release asset preserves the original GitHub Actions artifact ZIP bytes
identified by workflow-artifacts.json. It includes every declared artifact,
including shared freezes, execution and infrastructure records, source archives,
and applicable integration records. No inner archive is rewritten or extracted.
archive-verification.json records the observed member identities and sizes.

The inner NOTICE.md files describe their original 30-day Actions retention.
Those statements are historical: this additional release copy retains the raw
outputs beyond that Actions expiration, subject to availability of this release.
Keep the original notices with the original ZIPs. Raw excerpts, native inputs,
generated completions and sparse numeric policies are intentionally preserved;
the repository's numerical summaries remain separately redacted. Model weights
and download caches are excluded. This archive creates no new observations,
model inference, independent samples, fitted edits or population-gain claims.

Use workflow-artifacts.json to verify each original ZIP by SHA-256 and exact byte
length. The release SHA256SUMS.txt also binds this complete outer ZIP. Read the
per-artifact job/status records and the published study's limitations: retaining
a file does not turn a partial, failed, neutral or negative observation into a
successful study. The unavailable original v0.6 attempt01 remains unavailable;
later recovery evidence must not be relabeled as that lost original execution.

The manifest is versioned release metadata supplied after the workflow finished.
Its complete/current-run assertions refer to the named workflow run, not to the
later release job's commit or job ID. No authentication token or download URL is
included in this archive. See ATTRIBUTION.md and the original notices for terms.
"""

ATTRIBUTION = """# Attribution and original material terms

ARC-Easy: Peter Clark and the Allen Institute for Artificial Intelligence,
Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge
(2018). https://huggingface.co/datasets/allenai/ai2_arc
Pinned revision: 210d026faf9955653af8916fad021475a3f00453.
Creative Commons Attribution-ShareAlike 4.0 International:
https://creativecommons.org/licenses/by-sa/4.0/

BoolQ: Christopher Clark and Google Research contributors, BoolQ: Exploring the
Surprising Difficulty of Natural Yes/No Questions (2019).
https://huggingface.co/datasets/google/boolq
Pinned revision: 35b264d03638db9f4ce671b711558bf7ff0f80d5.
Creative Commons Attribution-ShareAlike 3.0 Unported:
https://creativecommons.org/licenses/by-sa/3.0/

Selected source text is retained. Frozen drivers add English instructions and
native chat formatting, and convert source answers into declared labels. The
archived drivers document these transformations. Source material and adaptations
retain their applicable attribution and share-alike terms; no endorsement is
implied. The new v0.7 linked cases use BoolQ; ARC may occur in archived priors.

SmolLM2-135M-Instruct: Hugging Face, revision
12fd25f77366fa6b3b4b768ec3050bf629380bac; Apache-2.0.
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
Qwen2.5-0.5B-Instruct: Qwen, revision
7ae557604adf67be50417f59c2c2f167def9a775; Apache-2.0.
https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
Apache license: https://www.apache.org/licenses/LICENSE-2.0
GPT-2 (authored integration): OpenAI, revision
607a30d783dfa663caf39e06633721c8d4cfcd7e; MIT.
https://huggingface.co/openai-community/gpt2
No model weights or download caches are redistributed here.

Neural Weight Lab created the execution observations, numerical measurements
and generated outputs. Repository code and authored fixtures retain their
repository license. Generated text is not an assertion of correctness or an
override of third-party rights in reproduced text. Sparse numerical interventions
are experimental records, not endorsed model releases. Preserve original notices.
"""


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(content):
    return hashlib.sha256(content).hexdigest()


def _json(content):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("Duplicate archive metadata key")
            value[key] = item
        return value
    value = json.loads(content, object_pairs_hook=pairs)
    canonical(value)
    return value


def _signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def read_regular(path, maximum=MAX_ARTIFACT_BYTES):
    path = Path(path)
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_size > maximum:
        raise ValueError("Archive input must be a bounded regular file: " + path.name)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if _signature(os.fstat(stream.fileno())) != _signature(info):
            raise ValueError("Archive input changed before reading")
        content = stream.read(maximum + 1)
        after = os.fstat(stream.fileno())
    if (len(content) != info.st_size or len(content) > maximum or _signature(after) != _signature(info)
            or _signature(path.stat(follow_symlinks=False)) != _signature(info)):
        raise ValueError("Archive input changed during reading")
    return content


def _directory(path):
    path = Path(path)
    if not stat.S_ISDIR(path.stat(follow_symlinks=False).st_mode):
        raise ValueError("Archive directory must be a real non-symlink directory")
    return path


def expected_artifacts(version, run_id):
    if version == "0.6.0":
        prefix = "v06-attempt03-"
        roles = ("shared-freeze", "generation-smollm2", "generation-qwen2.5",
                 "integration-gpt2", "integration-smollm2", "integration-qwen2.5")
    elif version == "0.7.0":
        prefix = "v07-linked-attempt01-"
        roles = ("shared-freeze", "generation-smollm2", "generation-qwen2.5")
    elif version in RUNTIME_RELEASES:
        prefix = RUNTIME_RELEASES[version] + "-runtime-attempt01-"
        roles = ("integration-gpt2", "integration-smollm2", "integration-qwen2.5")
    else:
        raise ValueError("Raw archival requires an explicitly supported release protocol")
    return {prefix + role + "-" + run_id for role in roles}


def validate_manifest(path, version):
    content = read_regular(path, MAX_MANIFEST_BYTES)
    value = _json(content)
    fields = {"schema", "version", "repository", "run_id", "source_commit", "artifact_set_complete", "current_run_verified", "artifacts"}
    if (not isinstance(value, dict) or set(value) != fields or value.get("schema") != SCHEMA
            or value.get("version") != version or value.get("repository") != REPOSITORY
            or not isinstance(value.get("run_id"), str) or re.fullmatch(r"[1-9][0-9]{0,19}", value["run_id"]) is None
            or not isinstance(value.get("source_commit"), str) or re.fullmatch(r"[0-9a-f]{40}", value["source_commit"]) is None
            or value.get("artifact_set_complete") is not True or value.get("current_run_verified") is not True
            or not isinstance(value.get("artifacts"), list)):
        raise ValueError("Invalid archive version, repository, run or verified-completeness metadata")
    expected = expected_artifacts(version, value["run_id"])
    seen_ids, seen_names, total = set(), set(), 0
    for item in value["artifacts"]:
        if (not isinstance(item, dict) or set(item) != {"id", "name", "bytes", "sha256"}
                or type(item.get("id")) is not int or not 0 < item["id"] < 2**63 or item["id"] in seen_ids
                or not isinstance(item.get("name"), str) or item["name"] not in expected or item["name"] in seen_names
                or type(item.get("bytes")) is not int or not 1 <= item["bytes"] <= MAX_ARTIFACT_BYTES
                or not isinstance(item.get("sha256"), str) or re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is None):
            raise ValueError("Invalid or duplicate original artifact identity")
        seen_ids.add(item["id"])
        seen_names.add(item["name"])
        total += item["bytes"]
    if seen_names != expected or total > MAX_TOTAL_ARTIFACT_BYTES:
        raise ValueError("The complete fixed artifact set is missing or exceeds the archive budget")
    return value, content


def _member_path(info):
    name = info.filename
    normalized = name[:-1] if info.is_dir() else name
    relative = PurePosixPath(normalized)
    if (not normalized or len(name) > 512 or info.orig_filename != name
            or re.fullmatch(r"[A-Za-z0-9_.@/-]+", name) is None or ":" in name or "\\" in name
            or relative.is_absolute() or relative.as_posix() != normalized
            or any(part in {".", ".."} or part.rstrip(" .") != part for part in relative.parts)):
        raise ValueError("Unsafe original ZIP member path")
    mode = stat.S_IFMT(info.external_attr >> 16)
    if mode not in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG):
        raise ValueError("Original ZIP members must be regular files or directories, never links")
    parts = [part.casefold() for part in relative.parts]
    if any(re.fullmatch(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", part) for part in parts):
        raise ValueError("Original ZIP member uses a reserved platform device path")
    if any(part in {"cache", ".cache", "__pycache__", ".git", "hub", "nwl-reference-assets"}
           or part.startswith(("models--", "datasets--")) or part.endswith(("-cache", "_cache")) for part in parts):
        raise ValueError("Download caches must not be archived")
    if not info.is_dir():
        leaf = relative.name.casefold()
        suffix = relative.suffix.casefold()
        if suffix in FORBIDDEN_SUFFIXES or leaf in MODEL_ASSET_NAMES:
            raise ValueError("Model weights, model assets, nested archives and caches must not be archived")
        if suffix not in TEXT_SUFFIXES and leaf not in {"license", "notice"}:
            raise ValueError("Unexpected non-text artifact member type")
    return normalized


def validate_zip(path, entry, manifest):
    if entry["name"] not in expected_artifacts(manifest["version"], manifest["run_id"]):
        raise ValueError("Original artifact name does not identify a declared workflow role")
    if manifest["version"] == "0.6.0":
        prefix, expected_ref = "v06-attempt03-", "refs/heads/research/v06-recovery-attempt03"
    elif manifest["version"] in RUNTIME_RELEASES:
        slug = RUNTIME_RELEASES[manifest["version"]]
        prefix, expected_ref = slug + "-runtime-attempt01-", f"refs/heads/research/{slug}-runtime-reference-attempt01"
    else:
        prefix, expected_ref = "v07-linked-attempt01-", "refs/heads/research/v07-linked-reference-attempt01"
    role = entry["name"].removeprefix(prefix).removesuffix("-" + manifest["run_id"])
    expected_job = "shared-freeze" if role == "shared-freeze" else role.split("-", 1)[0]
    expected_model = None if role == "shared-freeze" else role.split("-", 1)[1]
    content = read_regular(path)
    if len(content) != entry["bytes"] or digest(content) != entry["sha256"]:
        raise ValueError("Original artifact ZIP size or SHA-256 differs from its verified manifest")
    members, total, names, files, observation = [], 0, set(), set(), None
    generation_models, integration_models, integration_freezes = set(), set(), []
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        listed = archive.infolist()
        if not 1 <= len(listed) <= MAX_MEMBERS:
            raise ValueError("Original artifact ZIP member count exceeds its bound")
        for info in listed:
            name = _member_path(info)
            folded = name.casefold()
            if folded in names or info.flag_bits & (0x1 | 0x40):
                raise ValueError("Duplicate or encrypted original ZIP member")
            names.add(folded)
            total += info.file_size
            if (info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or info.file_size > MAX_MEMBER_BYTES or total > MAX_UNCOMPRESSED_BYTES
                    or info.file_size > max(1, info.compress_size) * MAX_COMPRESSION_RATIO
                    or (info.is_dir() and info.file_size != 0)):
                raise ValueError("Original ZIP compression or expanded size exceeds its bound")
            if info.is_dir():
                continue
            files.add(folded)
            # Read every member without extraction: ZipFile checks its CRC and
            # overlapping-entry boundaries, while declared sizes stay bounded.
            with archive.open(info) as stream:
                value = stream.read(MAX_MEMBER_BYTES + 1)
            if len(value) != info.file_size or len(value) > MAX_MEMBER_BYTES:
                raise ValueError("Original ZIP member expanded beyond its declared size")
            try:
                text = value.decode("utf-8")
            except UnicodeError as exc:
                raise ValueError("Raw evidence must contain text records, not binary model content") from exc
            if "\x00" in text:
                raise ValueError("Binary content is not allowed in raw evidence text records")
            members.append({"path": info.filename, "bytes": len(value), "sha256": digest(value)})
            if name == "workflow-job-observation.json":
                observation = _json(value)
            parts = PurePosixPath(name).parts
            if len(parts) >= 3 and parts[1] in {"gpt2", "smollm2", "qwen2.5"}:
                if parts[0] == "attempt":
                    generation_models.add(parts[1])
                elif parts[0] == "integration":
                    integration_models.add(parts[1])
                    if parts[2:] == ("recovery-freeze-observation.json",):
                        integration_freezes.append(_json(value))
        if any(parent.as_posix().casefold() in files for name in names for parent in PurePosixPath(name).parents
               if parent.as_posix() != "."):
            raise ValueError("An original ZIP file collides with another member's parent directory")
    if "notice.md" not in files or observation is None:
        raise ValueError("Original artifact must preserve its notice and workflow job observation")
    expected_schema = "nwl-hosted-job-observation-v1" if manifest["version"] == "0.6.0" else "nwl-linked-hosted-job-observation-v1"
    expected_attempt = "recovery-attempt03" if manifest["version"] == "0.6.0" else "linked-reference-attempt01"
    if manifest["version"] in RUNTIME_RELEASES:
        expected_schema = f"nwl-{RUNTIME_RELEASES[manifest['version']]}-hosted-job-observation-v1"
        expected_attempt = "runtime-reference-attempt01"
    if (observation.get("schema") != expected_schema or observation.get("attempt") != expected_attempt
            or any(observation.get(field) != manifest[field] for field in ("repository", "run_id", "source_commit"))
            or observation.get("run_attempt") != "1" or observation.get("job") != expected_job
            or observation.get("ref") != expected_ref):
        raise ValueError("Original artifact job belongs to a different repository, source, workflow run, role or ref")
    if ((generation_models and (expected_job != "generation" or generation_models != {expected_model}))
            or (integration_models and (expected_job != "integration" or integration_models != {expected_model}))
            or any(freeze.get("model") != expected_model or freeze.get("job") != expected_job
                   or freeze.get("ref") != expected_ref for freeze in integration_freezes)):
        raise ValueError("Observed model records differ from the declared artifact role")
    # Failure/status records are preserved as observed, never filtered or
    # promoted by this durability operation.
    if digest(read_regular(path)) != entry["sha256"]:
        raise ValueError("Original artifact changed while its members were verified")
    return {**entry, "member_count": len(listed), "uncompressed_bytes": total,
            "files": sorted(members, key=lambda item: item["path"])}


def download_artifact(entry, repository, destination):
    if not os.environ.get("GH_TOKEN"):
        raise PermissionError("GH_TOKEN is required for an original Actions artifact download")
    command = ["gh", "api", "--hostname", "github.com", f"repos/{repository}/actions/artifacts/{entry['id']}/zip"]
    # Never include credentials in arguments or relay authentication/debug
    # stderr. A timer and byte limit bound this non-retrying read operation.
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               env={**os.environ, "GH_PROMPT_DISABLED": "1"})
    timer = threading.Timer(DOWNLOAD_TIMEOUT_SECONDS, process.kill)
    timer.start()
    total = 0
    try:
        with Path(destination).open("xb") as stream:
            while block := process.stdout.read(min(65536, entry["bytes"] + 1 - total)):
                total += len(block)
                if total > entry["bytes"]:
                    raise ValueError("Original artifact download exceeded its exact declared byte length")
                stream.write(block)
        if process.wait() != 0 or total != entry["bytes"]:
            raise ValueError("Original artifact download failed or returned a different byte length")
    finally:
        timer.cancel()
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdout.close()


def verify_distributions(directory, version):
    directory = _directory(directory)
    marker = read_regular(directory / "release-version.txt", 128)
    if marker not in ((version + "\n").encode(), (version + "\r\n").encode()):
        raise ValueError("Prepared distribution version differs from the requested archive version")
    checksums = read_regular(directory / "SHA256SUMS.txt", 4096)
    expected = {f"neural_weight_lab-{version}-py3-none-any.whl", f"neural_weight_lab-{version}.tar.gz"}
    parsed = {}
    for line in checksums.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_.-]+)", line)
        if match is None or match[2] in parsed:
            raise ValueError("Prepared distribution checksums have an invalid or duplicate entry")
        parsed[match[2]] = match[1]
    if set(parsed) != expected or not checksums.endswith(b"\n"):
        raise ValueError("Exactly the verified wheel and source checksums must precede raw archival")
    for name, expected_hash in parsed.items():
        if digest(read_regular(directory / name, MAX_TOTAL_ARTIFACT_BYTES)) != expected_hash:
            raise ValueError("A prepared distribution differs from its verified checksum")
    return checksums


def _outer_entry(archive, name, content):
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    info.compress_type = zipfile.ZIP_STORED
    archive.writestr(info, content)


def archive_artifacts(manifest_path, version, output, local_artifacts=None):
    manifest, original_manifest = validate_manifest(manifest_path, version)
    if os.environ.get("GITHUB_REPOSITORY", REPOSITORY).casefold() != REPOSITORY.casefold():
        raise ValueError("This release job belongs to a different repository account")
    project = tomllib.loads(read_regular(ROOT / "pyproject.toml", MAX_MANIFEST_BYTES).decode())["project"]
    if project.get("name") != "neural-weight-lab" or project.get("version") != version:
        raise ValueError("Current package identity differs from the raw archive version")
    output = Path(output)
    if output.name != f"neural_weight_lab-{version}-reference-evidence.zip":
        raise ValueError("Raw archive output must use the exact versioned release asset name")
    _directory(output.parent)
    if output.exists() or output.is_symlink():
        raise FileExistsError("An existing raw evidence release asset cannot be overwritten")
    checksums = verify_distributions(output.parent, version)
    local_artifacts = _directory(local_artifacts) if local_artifacts is not None else None
    records, originals = [], {}
    with tempfile.TemporaryDirectory(prefix="nwl-raw-archive-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        for entry in sorted(manifest["artifacts"], key=lambda item: item["name"]):
            name = entry["name"] + ".zip"
            destination = temporary / name
            if local_artifacts is None:
                download_artifact(entry, manifest["repository"], destination)
            else:
                content = read_regular(local_artifacts / name)
                with destination.open("xb") as stream:
                    stream.write(content)
            records.append(validate_zip(destination, entry, manifest))
            originals["artifacts/" + name] = destination
        verification = {"schema": "nwl-raw-archive-verification-v1", "version": version,
            "repository": manifest["repository"], "run_id": manifest["run_id"], "source_commit": manifest["source_commit"],
            "original_manifest_sha256": digest(original_manifest), "original_archives_unchanged": True,
            "inference_executed": False, "archives_extracted": False, "artifacts": records}
        ready = temporary / "release.zip"
        metadata = {"workflow-artifacts.json": original_manifest, "archive-verification.json": canonical(verification) + b"\n",
                    "README.md": README.encode(), "ATTRIBUTION.md": ATTRIBUTION.encode()}
        with zipfile.ZipFile(ready, "x", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
            for name in sorted(set(metadata) | set(originals)):
                content = metadata[name] if name in metadata else read_regular(originals[name])
                _outer_entry(archive, name, content)
        with zipfile.ZipFile(ready) as archive:
            if set(archive.namelist()) != set(metadata) | set(originals):
                raise ValueError("Outer evidence archive membership changed during construction")
            for entry in manifest["artifacts"]:
                original = archive.read("artifacts/" + entry["name"] + ".zip")
                if len(original) != entry["bytes"] or digest(original) != entry["sha256"]:
                    raise ValueError("The outer archive changed an original Actions ZIP")
            if any(archive.read(name) != value for name, value in metadata.items()):
                raise ValueError("Outer evidence metadata differs from its verified source")
        if read_regular(manifest_path, MAX_MANIFEST_BYTES) != original_manifest or verify_distributions(output.parent, version) != checksums:
            raise ValueError("Release inputs changed during raw archive preparation")
        outer_hash = digest(read_regular(ready, MAX_TOTAL_ARTIFACT_BYTES + 16 * 1024 * 1024))
        new_checksums = temporary / "SHA256SUMS.txt"
        new_checksums.write_bytes(checksums + f"{outer_hash}  {output.name}\n".encode())
        os.link(ready, output)
        try:
            if read_regular(output.parent / "SHA256SUMS.txt", 4096) != checksums:
                raise ValueError("Release checksum file changed before archival publication")
            os.replace(new_checksums, output.parent / "SHA256SUMS.txt")
        except BaseException:
            output.unlink()
            raise
    return {"status": "archived", "asset": output.name, "sha256": outer_hash, "artifacts": len(records),
            "original_archives_unchanged": True, "inference_executed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-artifacts", type=Path, help="Read original NAME.zip files locally instead of downloading")
    args = parser.parse_args()
    print(json.dumps(archive_artifacts(args.manifest, args.version, args.output, args.local_artifacts)))


if __name__ == "__main__":
    main()
