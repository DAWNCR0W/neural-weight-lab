"""Reconstruct the published v0.9.0 attempt02 source archive from Git."""
from __future__ import annotations

import argparse
import base64
import gzip
from io import BytesIO
import json
from pathlib import Path
import subprocess

import v09_reference_contract as contract


ROOT = Path(__file__).resolve().parents[1]
SOURCE_REF = "28da4e5f24a8ef1b5c3ca42c99f14decbac82078"
INVENTORY_SHA256 = "3bba990025454269a9f5fe655d08f18c5d385a2e1b33ac59a7ffb79282291df3"
ARCHIVE = Path("docs/evidence/v0.9.0-attempt02-source-archive.json")
EVIDENCE = "docs/evidence/"
RECORD_NAMES = (
    *(EVIDENCE + "v0.9.0-runtime-" + model + ".json" for model in contract.MODELS),
    contract.DECLARATION,
    EVIDENCE + "v0.9.0-browser-artifact.json",
    EVIDENCE + "v0.9.0-browser-report.json",
    EVIDENCE + "v0.9.0-local-browser-attempt01.json",
    EVIDENCE + "v0.9.0-local-browser-report.json",
    EVIDENCE + "v0.9.0-local-runtime-attempt01-audit.json",
    EVIDENCE + "v0.9.0-workflow-artifacts.json",
    "docs/v0.9-runtime-reference.md",
    "docs/validation-v0.9.md",
    "docs/local-v0.9-observations.md",
    "docs/releases/v0.9.0.md",
)


def git_blob(name):
    return subprocess.run(
        ["git", "show", f"{SOURCE_REF}:{name}"], cwd=ROOT, check=True,
        stdout=subprocess.PIPE, timeout=15,
    ).stdout


def identity(content):
    return {"bytes": len(content), "sha256": contract.digest(content)}


def read_sources():
    """Check all three published plans against the same exact Git source bytes."""
    sources = {}
    for model in contract.MODELS:
        summary = json.loads(git_blob(f"{EVIDENCE}v0.9.0-runtime-{model}.json"))
        source_identity = summary["plan"]["source_code_sha256"]
        if (len(source_identity) != 45
                or contract.digest(contract.canonical(source_identity)) != INVENTORY_SHA256
                or (sources and source_identity != sources)):
            raise ValueError("The published v0.9.0 source inventory differs from the pinned identity.")
        sources = source_identity
    files = {}
    for name, expected in sorted(sources.items()):
        content = git_blob(name)
        actual = identity(content)
        if actual["sha256"] != expected:
            raise ValueError(f"The pinned Git blob differs from the published source freeze: {name}")
        files[name] = {**actual, "content": content.decode("utf-8")}
    return files


def write_archive(root):
    archive = contract.canonical({
        "schema": "nwl-retained-runtime-source-v1",
        "version": "0.9.0",
        "source_ref": SOURCE_REF,
        "records": {name: identity(git_blob(name)) for name in sorted(RECORD_NAMES)},
        "files": read_sources(),
    })
    output = BytesIO()
    with gzip.GzipFile(fileobj=output, filename="", mode="wb", mtime=0) as compressor:
        compressor.write(archive)
    compressed = output.getvalue()
    path = root / ARCHIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    for index, offset in enumerate(range(0, len(compressed), 90_000), 1):
        name = ARCHIVE.with_suffix(f".part{index:02d}.json")
        chunk = compressed[offset:offset + 90_000]
        part = contract.canonical({
            "schema": "nwl-source-archive-gzip-part-v1",
            "index": index,
            "data": base64.b64encode(chunk).decode("ascii"),
        })
        with (root / name).open("xb") as destination:
            destination.write(part)
        parts.append({"path": name.as_posix(), **identity(part)})
    manifest = {
        "schema": "nwl-source-archive-transport-v1", "version": "0.9.0",
        "encoding": "gzip-base64-parts", "source_ref": SOURCE_REF,
        "archive": identity(archive), "compressed": identity(compressed), "parts": parts,
    }
    with path.open("xb") as destination:
        destination.write(contract.canonical(manifest))
    print(json.dumps(identity(archive), sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output directory for new archive files")
    write_archive(parser.parse_args().output)
