#!/usr/bin/env python3
"""Publish existing, pinned v0.9 observations without running model inference.

The source-bound original Actions ZIPs remain unchanged. The only recovered
member is the frozen workflow omitted by upload-artifact's hidden-file default.
An existing retained observation may be reused only when its bytes are identical.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import tempfile
import zipfile

import archive_reference_artifacts as archive_tools
import v09_reference_contract as contract


ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.9.0"
REPOSITORY = "DAWNCR0W/neural-weight-lab"
RUN_ID = "48478663439"
SOURCE_COMMIT = "8bf3b2125268f0a3b0a5d3fe9a1af65660454804"
SOURCE_PATH = ".github/workflows/runtime-reference-v09.yml"
INVENTORY_SHA256 = "a2f3cbf834cc9f3e3cddaaf916ab22c368389c2eeb786e100bd7a6747c75ff11"
RUN_URL = f"https://github.com/{REPOSITORY}/actions/runs/{RUN_ID}"
SOURCE_URL = f"https://raw.githubusercontent.com/{REPOSITORY}/{SOURCE_COMMIT}/{SOURCE_PATH}"
REASON = (
    "The original actions/upload-artifact@v4 upload omitted the nested .github directory "
    "because include-hidden-files was not enabled. Exactly one declared source file is "
    "absent from each original model ZIP. Its exact UTF-8 bytes were recovered from the "
    "frozen source commit, checked against all three pre-forward plans and the current "
    "45-file source inventory, and retained separately. Original ZIP bytes were not changed."
)
ARTIFACTS = {
    "gpt2": {
        "id": 16368718575, "name": "v09-runtime-attempt01-integration-gpt2-48478663439",
        "bytes": 325817, "sha256": "8ec0541038e2875ce9ea6f3aa5130d1f0265e68fd0e7d3ca746d84bc6d5fc7bc",
    },
    "smollm2": {
        "id": 16369323951, "name": "v09-runtime-attempt01-integration-smollm2-48478663439",
        "bytes": 329376, "sha256": "c33746ab948396c652abdd0449b1b5e5fe53cf183f323adbd2aa94dd8ff42e4b",
    },
    "qwen2.5": {
        "id": 16370235044, "name": "v09-runtime-attempt01-integration-qwen2.5-48478663439",
        "bytes": 327901, "sha256": "c771b04206c84357a21156ec7314e59bf76fe654b5f5919f89cbeaa79919d7b0",
    },
    "browser": {
        "id": 16369735093, "name": "rendered-browser-48478663439",
        "bytes": 1844146, "sha256": "1b5e23403a315dc87f821a488f903bac979924ff31e766343295af10f3d62289",
    },
}
MAX_MEMBER_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 32 * 1024 * 1024
EVIDENCE = "docs/evidence/"
MARKER_START = "<!-- nwl-v09-hosted-reference-48478663439:start -->"
MARKER_END = "<!-- nwl-v09-hosted-reference-48478663439:end -->"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def current_sources():
    sources = contract.source_identity(ROOT)
    require(len(sources) == 45 and contract.digest(contract.canonical(sources)) == INVENTORY_SHA256,
            "The current 45-file source inventory differs from the frozen reference")
    return sources


def original_zip(directory, entry, download):
    path = directory / (entry["name"] + ".zip")
    if not path.exists() and not path.is_symlink():
        require(download, "An original artifact is missing; use --download to retrieve the pinned ZIP")
        archive_tools.download_artifact(entry, REPOSITORY, path)
    content = archive_tools.read_regular(path, entry["bytes"])
    require(len(content) == entry["bytes"] and contract.digest(content) == entry["sha256"],
            "Original ZIP identity differs: " + entry["name"])
    return content


def zip_members(content):
    """Inspect bounded regular members without filesystem extraction."""
    result, seen, total = {}, set(), 0
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        listed = archive.infolist()
        require(1 <= len(listed) <= 4096, "Unexpected ZIP member count")
        for info in listed:
            name = info.filename
            normalized = name[:-1] if info.is_dir() else name
            path = PurePosixPath(normalized)
            require(normalized and len(name) <= 512 and info.orig_filename == name
                    and not path.is_absolute() and path.as_posix() == normalized
                    and "\\" not in name and "\x00" not in name and ":" not in name
                    and all(part not in {".", ".."} for part in path.parts),
                    "Unsafe original ZIP member path")
            folded = normalized.casefold()
            require(folded not in seen and not info.flag_bits & (0x1 | 0x40),
                    "Duplicate or encrypted original ZIP member")
            seen.add(folded)
            mode = stat.S_IFMT(info.external_attr >> 16)
            require(mode in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG),
                    "Original ZIP contains a non-regular member")
            total += info.file_size
            require(info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    and 0 <= info.file_size <= MAX_MEMBER_BYTES and total <= MAX_TOTAL_BYTES
                    and info.file_size <= max(1, info.compress_size) * 1000,
                    "Original ZIP exceeds the bounded expansion budget")
            if info.is_dir():
                require(info.file_size == 0, "ZIP directory contains unexpected data")
                continue
            with archive.open(info) as stream:
                value = stream.read(MAX_MEMBER_BYTES + 1)
            require(len(value) == info.file_size, "Original ZIP member length differs")
            result[name] = value
    files = {name.casefold() for name in result}
    require(not any(parent.as_posix().casefold() in files for name in seen
                    for parent in PurePosixPath(name).parents if parent.as_posix() != "."),
            "Original ZIP has a file/directory collision")
    return result


def json_member(members, name):
    require(name in members, "Required original ZIP member is absent: " + name)
    result = archive_tools._json(members[name])
    require(isinstance(result, dict), "An original observation must be a JSON object")
    return result


def frozen_workflow(sources):
    result = subprocess.run(["git", "show", f"{SOURCE_COMMIT}:{SOURCE_PATH}"], cwd=ROOT,
                            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    content = result.stdout
    require(0 < len(content) <= 65536 and contract.digest(content) == sources[SOURCE_PATH]
            and content == archive_tools.read_regular(ROOT / SOURCE_PATH, 65536),
            "Recovered workflow does not match the frozen plan and current source")
    text = content.decode("utf-8")
    require("\x00" not in text, "Recovered workflow must be UTF-8 text")
    return {
        "schema": "nwl-runtime-source-recovery-v1", "version": VERSION,
        "repository": REPOSITORY, "run_id": RUN_ID, "source_commit": SOURCE_COMMIT,
        "path": SOURCE_PATH, "bytes": len(content), "sha256": contract.digest(content),
        "content": text, "source_url": SOURCE_URL, "reason": REASON,
    }


def model_record(model, members, sources, recovered):
    prefix = f"integration/{model}/"
    summary = prefix + "summary.json"
    record = json_member(members, summary)
    require(record.get("model_key") == model, "The summary belongs to a different model")
    contract.verify_record(record, ROOT)
    plan = json_member(members, prefix + "frozen-plan.json")
    require(plan == record["plan"] and plan["source_code_sha256"] == sources,
            "Archived pre-forward plan differs from the validated summary")
    require(plan["source_code_sha256"][SOURCE_PATH] == recovered["sha256"],
            "Recovered workflow differs from a frozen model plan")
    present = {name.removeprefix(prefix + "sources/"): value for name, value in members.items()
               if name.startswith(prefix + "sources/")}
    require(set(present) == set(sources) - {SOURCE_PATH},
            "Only the known hidden workflow omission may be recovered")
    for name, content in present.items():
        require(contract.digest(content) == sources[name], "Archived source differs: " + name)
    observation = json_member(members, "workflow-job-observation.json")
    expected = {
        "schema": "nwl-v09-hosted-job-observation-v1", "attempt": "runtime-reference-attempt01",
        "repository": REPOSITORY, "run_id": RUN_ID, "source_commit": SOURCE_COMMIT,
        "run_attempt": "1", "job": "integration",
        "ref": "refs/heads/research/v09-runtime-reference-attempt01", "job_status": "success",
        "steps": {"dependencies": "success", "scientific": "success"},
    }
    require(observation == expected, "Original model job did not complete under the pinned run/source")
    return record, members[summary]


def comparison_metrics(comparison):
    """Recompute reporting values from validated retained per-answer rows."""
    before = {row["id"]: row for row in comparison["baseline"]["examples"]}
    after = {row["id"]: row for row in comparison["current"]["examples"]}
    require(before and set(before) == set(after), "Paired observation IDs differ")
    size = len(before)
    result = {"answer_pairs": size, "changed_strings": sum(
        row["completion"] != after[key]["completion"] for key, row in before.items())}
    for name, rows in (("baseline", before), ("current", after)):
        result[name] = {
            "exact_matches": sum(row["metrics"]["exact_match"] == 1 for row in rows.values()),
            "normalized_matches": sum(row["metrics"]["normalized_exact_match"] == 1 for row in rows.values()),
            "length_limit_count": sum(row["stop_reason"] == "length" for row in rows.values()),
            "observed_stop_count": sum(row["stop_reason"] in {"eos", "stop_sequence"} for row in rows.values()),
        }
    result["mean_target_logprob_delta"] = math.fsum(
        (after[key]["metrics"]["mean_target_logprob"] - row["metrics"]["mean_target_logprob"]) / size
        for key, row in before.items())
    return result


def model_metrics(record):
    comparisons = {"single": comparison_metrics(record["single_dataset"])}
    for task in record["linked_suite"]["tasks"]:
        comparisons["linked/" + task["id"]] = comparison_metrics(task["comparison"])
    return {
        "status": record["status"], "plan_sha256": record["plan_sha256"],
        "integration_checks": len(record["integration"]["checks"]),
        "restoration_checks": len(record["checks"]), "elapsed_seconds": record["cost"]["elapsed_seconds"],
        "comparisons": comparisons,
    }


def browser_record(members):
    report = json_member(members, "report.json")
    require(report.get("status") == "passed" and report.get("application_version") == VERSION
            and isinstance(report.get("checks"), list) and len(report["checks"]) == 13
            and len(set(report["checks"])) == 13
            and isinstance(report.get("viewports"), list) and len(report["viewports"]) == 20,
            "Original browser report does not contain the complete successful v0.9 run")
    expected_viewports = {(width, tab) for width in (1440, 768, 390, 320)
                          for tab in ("start", "explorer", "compare", "edit", "expert-preview")}
    require({(row["width"], row["tab"]) for row in report["viewports"]} == expected_viewports
            and all(row.get("page_overflow") is False for row in report["viewports"]),
            "Browser route/viewport coverage differs")
    expected_images = {f"{tab}-{width}.png" for tab in ("start", "explorer", "compare", "edit")
                       for width in (1440, 390)}
    expected_images.update({"expert-comparison-1440.png", "expert-preview-1440.png", "expert-preview-390.png"})
    screenshots = report.get("screenshots")
    require(isinstance(screenshots, list) and len(screenshots) == 11
            and {row["file"] for row in screenshots} == expected_images,
            "Original browser screenshot inventory differs")
    for row in screenshots:
        require(row["file"] in members and contract.digest(members[row["file"]]) == row.get("sha256"),
                "Original screenshot differs from the retained browser report")
    return report, members["report.json"]


def append_section(name, body):
    path = ROOT / name
    original = archive_tools.read_regular(path, 1024 * 1024)
    content = original.decode("utf-8")
    section = MARKER_START + "\n" + body.strip() + "\n" + MARKER_END + "\n"
    if MARKER_START in content or MARKER_END in content:
        require(content.count(MARKER_START) == content.count(MARKER_END) == 1
                and section in content, "An existing hosted-result section differs; refusing to rewrite it")
        return original, original
    return original, original + ("" if content.endswith("\n\n") else "\n" if content.endswith("\n") else "\n\n").encode() + section.encode()


def documentation(metrics, browser, recovery):
    lines = [
        "## Observed hosted reference",
        "",
        f"[Original workflow run {RUN_ID}]({RUN_URL}) completed the three pinned dense-model references",
        f"and rendered browser checks at source commit [{SOURCE_COMMIT[:12]}]"
        f"(https://github.com/{REPOSITORY}/commit/{SOURCE_COMMIT}).",
        "The retained JSON files copy the original summary bytes. All 45 current source hashes",
        f"match the pre-forward inventories (canonical SHA-256: {INVENTORY_SHA256}).",
        "",
        "| Model | Integration checks | Restoration/source checks | Observed runtime (seconds) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for model, values in metrics.items():
        lines.append(f"| {model} | {values['integration_checks']} | {values['restoration_checks']} | {values['elapsed_seconds']:.3f} |")
    lines += [
        "",
        "The following counts and deltas are recomputed from the retained per-answer rows.",
        "Exact/normalized matches and length limits show baseline to edited counts; each",
        "comparison contains two fixed authored answer pairs. Single and linked/raw reuse",
        "the same inputs, and linked/raw and linked/instruction share two cases. They are",
        "repeated software observations, not independent samples or a population estimate.",
        "",
        "| Model | Comparison | Changed strings | Exact matches | Normalized matches | Length limits | Mean target log-probability delta |",
        "| --- | --- | ---: | --- | --- | --- | ---: |",
    ]
    for model, values in metrics.items():
        for scope, measured in values["comparisons"].items():
            before, after = measured["baseline"], measured["current"]
            lines.append(
                f"| {model} | {scope} | {measured['changed_strings']}/{measured['answer_pairs']} "
                f"| {before['exact_matches']} to {after['exact_matches']} "
                f"| {before['normalized_matches']} to {after['normalized_matches']} "
                f"| {before['length_limit_count']} to {after['length_limit_count']} "
                f"| {measured['mean_target_logprob_delta']:+.9f} |"
            )
    lines += [
        "",
        "Every unchanged string, negative score delta and length-limited answer remains in",
        "the original records. Eight-token prefixes do not establish natural completion,",
        "broad preservation, pretrained MoE execution or improved model ability.",
        "",
        "### Original artifact transport and one-file recovery",
        "",
        REASON,
        "",
        f"The recovered file is [{SOURCE_PATH}]({SOURCE_URL}), {recovery['bytes']} bytes,",
        f"SHA-256 {recovery['sha256']}. The",
        "[source-recovery supplement](evidence/v0.9.0-runtime-source-recovery.json) includes",
        "those exact bytes and provenance; the release evidence ZIP retains it separately",
        "from the three unchanged original inner ZIPs. Each inner ZIP contains the other",
        "44 declared sources, checked against its own frozen plan. No additional source",
        "omission, substitution or model rerun is accepted by this publication step.",
        "",
        "The [artifact manifest](evidence/v0.9.0-workflow-artifacts.json) binds the original",
        "three model ZIPs by artifact ID, exact byte length, SHA-256, run and source commit.",
        "The original notices and failed historical attempts remain unchanged.",
    ]
    runtime_text = "\n".join(lines)
    validation_text = "\n".join([
        "## Observed hosted execution",
        "",
        f"[Hosted run {RUN_ID}]({RUN_URL}) completed all three source-frozen model jobs.",
        "The [hosted reference results](v0.9-runtime-reference.md#observed-hosted-reference)",
        "retain the actual paired counts, scores, unchanged answers and source identities.",
        "Publication does not run model inference or convert repeated fixtures into an",
        "independent model-quality study.",
        "",
        f"The [hosted Chromium report](evidence/v0.9.0-browser-report.json) passed",
        f"**{len(browser['checks'])} functional groups and {len(browser['viewports'])} route/viewport checks**",
        f"in Chrome {browser['browser']} with Playwright {browser['playwright']}",
        f"in {browser['elapsed_seconds']:.3f} seconds. All {len(browser['screenshots'])} original screenshot",
        "SHA-256 values match the retained report. The",
        "[browser artifact identity](evidence/v0.9.0-browser-artifact.json) binds the original",
        "ZIP, report digest, reference run and source commit.",
        "",
        "The rendered expert checks cover actual layer/expert selection, preview scope,",
        "the exact applied window, an untouched neighboring expert, comparison, Undo and",
        "single-cell editing on the untrained native fixture. These remain bounded",
        "Chromium checks rather than pretrained quality or all-device certification.",
        "",
        "### Disclosed source transport recovery",
        "",
        REASON,
        "",
        "The [recovery supplement](evidence/v0.9.0-runtime-source-recovery.json) and",
        "[original artifact manifest](evidence/v0.9.0-workflow-artifacts.json) make this",
        "distinction explicit. All 45 model execution sources remain byte-identical.",
        "Publication helpers, archival checks and documentation add no new inference",
        "observations and do not relabel earlier local or historical runs.",
    ])
    return {"docs/v0.9-runtime-reference.md": runtime_text, "docs/validation-v0.9.md": validation_text}


def publish(directory, download):
    require(os.environ.get("GITHUB_REPOSITORY", REPOSITORY) == REPOSITORY,
            "Publication belongs to a different repository")
    sources = current_sources()
    recovery = frozen_workflow(sources)
    pending, metrics = {}, {}
    for model in contract.MODELS:
        members = zip_members(original_zip(directory, ARTIFACTS[model], download))
        record, summary = model_record(model, members, sources, recovery)
        pending[EVIDENCE + f"v{VERSION}-runtime-{model}.json"] = summary
        metrics[model] = model_metrics(record)
    browser, browser_bytes = browser_record(zip_members(original_zip(directory, ARTIFACTS["browser"], download)))
    manifest = {
        "schema": "nwl-workflow-artifact-archive-v1", "version": VERSION,
        "repository": REPOSITORY, "run_id": RUN_ID, "source_commit": SOURCE_COMMIT,
        "artifact_set_complete": True, "current_run_verified": True,
        "artifacts": sorted((ARTIFACTS[model] for model in contract.MODELS), key=lambda item: item["name"]),
    }
    pending[EVIDENCE + f"v{VERSION}-runtime-source-recovery.json"] = encoded(recovery)
    pending[EVIDENCE + f"v{VERSION}-workflow-artifacts.json"] = encoded(manifest)
    pending[EVIDENCE + f"v{VERSION}-browser-report.json"] = browser_bytes
    pending[EVIDENCE + f"v{VERSION}-browser-artifact.json"] = encoded({
        "schema": "nwl-observed-browser-artifact-v1", "repository": REPOSITORY,
        "run_id": RUN_ID, "source_commit": SOURCE_COMMIT, **ARTIFACTS["browser"],
        "report_sha256": contract.digest(browser_bytes), "screenshots_verified": len(browser["screenshots"]),
    })
    docs = {name: append_section(name, body) for name, body in documentation(metrics, browser, recovery).items()}
    for name, content in pending.items():
        path = ROOT / name
        if path.exists() or path.is_symlink():
            require(archive_tools.read_regular(path, MAX_MEMBER_BYTES) == content,
                    "An existing retained record differs; refusing to overwrite: " + name)
    require(current_sources() == sources, "Frozen source changed during publication validation")
    created = []
    for name, content in pending.items():
        path = ROOT / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(content)
            created.append(name)
    recovery_path = ROOT / EVIDENCE / f"v{VERSION}-runtime-source-recovery.json"
    validated_recovery, _ = archive_tools.validate_source_recovery(recovery_path, manifest, sources)
    for model in contract.MODELS:
        entry = ARTIFACTS[model]
        archive_tools.validate_zip(directory / (entry["name"] + ".zip"), entry, manifest, validated_recovery)
    changed_docs = []
    for name, (original, content) in docs.items():
        if original == content:
            continue
        path = ROOT / name
        require(archive_tools.read_regular(path, MAX_MEMBER_BYTES) == original,
                "Documentation changed while its hosted section was being prepared")
        with tempfile.NamedTemporaryFile(prefix=".nwl-reference-", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        changed_docs.append(name)
    require(current_sources() == sources, "Frozen source changed while writing publication records")
    return {
        "status": "verified", "source_file_count": len(sources),
        "source_inventory_sha256": INVENTORY_SHA256, "original_archives_unchanged": True,
        "artifacts": ARTIFACTS, "recovery": {key: value for key, value in recovery.items() if key != "content"},
        "models": metrics, "browser": {
            "status": browser["status"], "checks": len(browser["checks"]),
            "viewports": len(browser["viewports"]), "screenshots_verified": len(browser["screenshots"]),
            "report_sha256": contract.digest(browser_bytes),
        },
        "created_records": created, "appended_documents": changed_docs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    directory = args.artifact_dir.resolve()
    require(not directory.is_relative_to(ROOT) and not ROOT.is_relative_to(directory),
            "Keep original artifact downloads outside the source checkout")
    directory.mkdir(parents=True, exist_ok=True)
    require(stat.S_ISDIR(directory.stat(follow_symlinks=False).st_mode),
            "The artifact destination must be a regular directory")
    audit = {
        "schema": "nwl-v09-reference-publication-audit-v1", "version": VERSION,
        "repository": REPOSITORY, "run_id": RUN_ID, "source_commit": SOURCE_COMMIT,
        "inference_executed": False, "archives_extracted": False, "status": "started",
    }
    try:
        audit.update(publish(directory, args.download))
    except Exception as error:
        audit.update(status="failed", error={"type": type(error).__name__, "message": str(error)[:2048]})
        raise
    finally:
        (directory / "publication-audit.json").write_bytes(encoded(audit))
    print(f"Verified and retained v{VERSION} observations from run {RUN_ID}; no model inference executed.")


if __name__ == "__main__":
    main()
