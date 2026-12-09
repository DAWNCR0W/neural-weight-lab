#!/usr/bin/env python3
"""Publish and verify bounded, lossless JSON parts from a completed reference.

Python 3.11+, standard library only. This does not execute a model or change a
scientific result. Raw reference directories must remain outside the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
import tomllib


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SCHEMA = "nwl-reference-evidence-bundle-v1"
PART_SCHEMA = "nwl-reference-evidence-part-v1"
PAYLOAD_SCHEMA = "nwl-generation-suite-recovery-summary-v1"
PARTIAL_MANIFEST_SCHEMA = "nwl-reference-partial-evidence-bundle-v1"
PARTIAL_PAYLOAD_SCHEMA = "nwl-generation-suite-recovery-partial-v1"
RECOVERY_DECLARATION = "docs/evidence/v0.6.0-recovery-declaration.json"
RECOVERY_DECLARATION_SHA256 = "f9f5e26be643969d5c86a79173c0ea28b28ae0551896a10a68efabff61644a76"
HOSTED_DECLARATION = "docs/evidence/v0.6.0-recovery-attempt03-declaration.json"
HOSTED_DECLARATION_SHA256 = "c723f177a8984ad95fe129dffdb6e7551a6eb698a83fd3ac25f8f55c741078f9"
EXTERNAL_OBSERVATION_SHA256 = "8495d17658d763c74efce626b61eee8927449fb8087a33434c7480bbdc5c5e29"
MAX_PART_BYTES = 96_000
MAX_PAYLOAD_BYTES = 16 * 1024 * 1024
MAX_PARTS = 256
MAX_RECORDS = 100_000
MODEL_KEYS = ("smollm2", "qwen2.5")
CONDITIONS = ("accepted_policy_or_baseline", "norm_matched_sign_control", "half_displacement_control")
HIDDEN_FIELDS = {"prompt", "rendered_prompt", "original_input", "target", "answers", "completion", "input_ids",
                 "changes", "candidate_changes", "plan", "native_inputs", "all_inputs", "campaign", "suite"}
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def _json(content):
    def invalid(value):
        raise ValueError("Non-finite JSON value: " + value)
    try:
        return json.loads(content, object_pairs_hook=_pairs, parse_constant=invalid)
    except (RecursionError, UnicodeError) as exc:
        raise ValueError("Invalid or excessively nested JSON") from exc


def _signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def read_regular(path, maximum=MAX_PAYLOAD_BYTES):
    """Read bounded regular-file bytes, checking fresh path/descriptor identity."""
    path = Path(path)
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
        raise ValueError("Evidence must be a bounded regular file: " + path.name)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if _signature(os.fstat(stream.fileno())) != _signature(before):
            raise ValueError("Evidence changed before reading")
        content = stream.read(maximum + 1)
        after = os.fstat(stream.fileno())
    if (len(content) > maximum or len(content) != before.st_size or _signature(after) != _signature(before)
            or _signature(path.stat(follow_symlinks=False)) != _signature(before)):
        raise ValueError("Evidence changed while reading")
    return content


def safe_child(base, name):
    """Reject traversal, platform separators and symbolic-link path components."""
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("Unsafe evidence path")
    relative = PurePosixPath(name)
    if relative.is_absolute() or relative.as_posix() != name or any(part in {".", ".."} for part in relative.parts):
        raise ValueError("Unsafe evidence path")
    current = Path(base)
    if not stat.S_ISDIR(current.stat(follow_symlinks=False).st_mode):
        raise ValueError("Evidence base must be a real directory")
    for part in relative.parts[:-1]:
        current /= part
        if not stat.S_ISDIR(current.stat(follow_symlinks=False).st_mode):
            raise ValueError("Evidence parent must be a real directory")
    return current / relative.name


def assert_redacted(value, path=()):
    if len(path) > 128:
        raise ValueError("Evidence nesting exceeds the publication budget")
    if isinstance(value, dict):
        for key, item in value.items():
            if key in HIDDEN_FIELDS:
                if (path[-2:] != ("redacted_values_sha256", "fields")
                        or not isinstance(item, str) or SHA256.fullmatch(item) is None):
                    raise ValueError("Unredacted scientific field cannot be published: " + key)
            assert_redacted(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            assert_redacted(item, (*path, index))


def _redacted_result(value):
    """Match the frozen driver's publication transform, without importing models."""
    if isinstance(value, list):
        return [_redacted_result(item) for item in value]
    if isinstance(value, dict):
        result = {key: _redacted_result(item) for key, item in value.items() if key not in HIDDEN_FIELDS}
        hashes = {key: digest(canonical_bytes(value[key])) for key in
                  ("prompt", "rendered_prompt", "target", "answers", "completion", "input_ids") if key in value}
        if hashes:
            result["redacted_values_sha256"] = {"scheme": "sha256-canonical-json-v1", "fields": hashes}
        if "completion" in value:
            result["completion_characters"] = len(value["completion"])
        return result
    return value


def _part(records):
    return {"schema": PART_SCHEMA, "records": records}


def _record_tree(value, path=()):
    record = {"path": list(path), "kind": "value", "value": value}
    if len(canonical_bytes(_part([record]))) + 1 <= MAX_PART_BYTES:
        yield record
        return
    if len(path) >= 128:
        raise ValueError("Evidence nesting exceeds the publication budget")
    if isinstance(value, dict):
        keys = sorted(value)
        yield {"path": list(path), "kind": "object", "keys": keys}
        for key in keys:
            yield from _record_tree(value[key], (*path, key))
    elif isinstance(value, list):
        yield {"path": list(path), "kind": "array", "length": len(value)}
        for index, item in enumerate(value):
            yield from _record_tree(item, (*path, index))
    else:
        raise ValueError("A single scalar exceeds the public evidence part budget")


def split_payload(payload):
    assert_redacted(payload)
    content = canonical_bytes(payload)
    if len(content) > MAX_PAYLOAD_BYTES:
        raise ValueError("Public evidence exceeds the total payload budget")
    parts, records, count = [], [], 0
    for record in _record_tree(payload):
        count += 1
        if count > MAX_RECORDS:
            raise ValueError("Too many evidence records")
        if len(canonical_bytes(_part([record]))) + 1 > MAX_PART_BYTES:
            raise ValueError("Evidence record metadata exceeds the part budget")
        if records and len(canonical_bytes(_part([*records, record]))) + 1 > MAX_PART_BYTES:
            parts.append(canonical_bytes(_part(records)) + b"\n")
            records = []
        records.append(record)
    if records:
        parts.append(canonical_bytes(_part(records)) + b"\n")
    if not 1 <= len(parts) <= MAX_PARTS:
        raise ValueError("Evidence part count exceeds the publication budget")
    return content, parts


def reconstruct(parts):
    expected, nodes, count = {()}, {}, 0
    for part in parts:
        if (not isinstance(part, dict) or set(part) != {"schema", "records"}
                or part["schema"] != PART_SCHEMA or not isinstance(part["records"], list)):
            raise ValueError("Invalid evidence part schema")
        if not part["records"]:
            raise ValueError("Empty evidence part")
        for record in part["records"]:
            count += 1
            if count > MAX_RECORDS or not isinstance(record, dict) or not isinstance(record.get("path"), list):
                raise ValueError("Invalid evidence record")
            path = record["path"]
            if len(path) > 128 or any(type(item) not in (str, int) for item in path):
                raise ValueError("Invalid evidence JSON path")
            path = tuple(path)
            if path not in expected:
                raise ValueError("Duplicate, overlapping or unexpected evidence record")
            expected.remove(path)
            kind = record.get("kind")
            if kind == "value" and set(record) == {"path", "kind", "value"}:
                value = record["value"]
            elif kind == "object" and set(record) == {"path", "kind", "keys"}:
                keys = record["keys"]
                if (not isinstance(keys, list) or len(keys) > MAX_RECORDS
                        or any(type(key) is not str for key in keys) or len(set(keys)) != len(keys)):
                    raise ValueError("Invalid evidence object keys")
                value = {}
                expected.update((*path, key) for key in keys)
            elif kind == "array" and set(record) == {"path", "kind", "length"}:
                length = record["length"]
                if type(length) is not int or not 0 <= length <= MAX_RECORDS:
                    raise ValueError("Invalid evidence array length")
                value = [None] * length
                expected.update((*path, index) for index in range(length))
            else:
                raise ValueError("Invalid evidence record kind")
            if len(expected) > MAX_RECORDS:
                raise ValueError("Too many outstanding evidence records")
            if path:
                parent = nodes.get(path[:-1])
                key = path[-1]
                if ((isinstance(parent, list) and (type(key) is not int or not 0 <= key < len(parent)))
                        or (isinstance(parent, dict) and type(key) is not str)
                        or not isinstance(parent, (dict, list))):
                    raise ValueError("Evidence record does not match its container")
                parent[key] = value
            nodes[path] = value
    if expected or () not in nodes:
        raise ValueError("Missing evidence records")
    assert_redacted(nodes[()])
    return nodes[()]


def _bundle_kind(payload):
    pair = (payload.get("schema"), payload.get("status"))
    if pair == (PAYLOAD_SCHEMA, "completed"):
        return MANIFEST_SCHEMA, PAYLOAD_SCHEMA, "completed"
    if pair == (PARTIAL_PAYLOAD_SCHEMA, "incomplete"):
        return PARTIAL_MANIFEST_SCHEMA, PARTIAL_PAYLOAD_SCHEMA, "incomplete"
    raise ValueError("Only explicitly completed or incomplete recovery schemas can be published")


def overview(payload):
    _, _, status = _bundle_kind(payload)
    models = payload.get("models")
    if not isinstance(models, dict) or set(models) != set(MODEL_KEYS):
        raise ValueError("Recovery record must contain both declared models")
    result = {"attempt_id": payload["attempt_id"], "protocol_sha256": payload["protocol_sha256"],
              "scope": payload["scope"], "models": {}}
    fields = ("primary_metric", "examples", "baseline", "current", "mean_delta", "primary_confidence_interval",
              "regressed_examples", "improved_examples", "worst_task_delta", "worst_example_delta")
    for key, model in models.items():
        if status == "incomplete" and key == "qwen2.5":
            if (model.get("status") != "incomplete" or model.get("aggregate") is not None
                    or "result" in model or model.get("completed_conditions") != []
                    or model.get("model_forward_passes_before_termination") is not None
                    or model.get("external_observation", {}).get("exit_code") != 137
                    or model.get("external_observation", {}).get("confirmed_cause") is not None):
                raise ValueError("The incomplete Qwen record must not imply completed measurements")
            result["models"][key] = model
            continue
        if model.get("status") != "completed":
            raise ValueError("Incomplete model reference cannot become a completed publication")
        conditions = model["result"]["conditions"]
        if set(conditions) != set(CONDITIONS):
            raise ValueError("Every fixed control comparison is required")
        result["models"][key] = {"model": model["model"], "cost": model["cost"], "conditions": {}}
        for name, report in conditions.items():
            if not isinstance(report, dict) or report.get("status") != "completed":
                raise ValueError("Incomplete condition report cannot become completed evidence")
            aggregate = report.get("aggregate")
            if not isinstance(aggregate, dict) or aggregate.get("status") != "complete":
                raise ValueError("Incomplete condition cannot become completed evidence")
            result["models"][key]["conditions"][name] = {field: aggregate[field] for field in fields}
    return result


def write_bundle(payload, destination, declaration_path):
    destination, declaration_path = Path(destination), Path(declaration_path)
    if destination.suffix != ".json" or not re.fullmatch(r"[A-Za-z0-9_.-]+\.json", destination.name):
        raise ValueError("Evidence manifest must have a simple JSON filename")
    if destination.parent.resolve() != declaration_path.parent.resolve():
        raise ValueError("Recovery declaration and bundle must share their evidence directory")
    if not stat.S_ISDIR(destination.parent.stat(follow_symlinks=False).st_mode):
        raise ValueError("Evidence destination must be a real directory")
    declaration_bytes = read_regular(declaration_path, MAX_PART_BYTES)
    if _json(declaration_bytes) != payload["recovery_declaration"]:
        raise ValueError("Recovery declaration differs from the payload")
    payload_bytes, parts = split_payload(payload)
    directory_name = destination.stem + ".parts"
    part_directory = destination.parent / directory_name
    if destination.exists() or destination.is_symlink() or part_directory.exists() or part_directory.is_symlink():
        raise FileExistsError("Existing evidence is immutable; choose a new attempt/output")
    entries = [{"path": f"{directory_name}/part-{number:04d}.json", "bytes": len(content),
                "sha256": digest(content), "records": len(_json(content)["records"])}
               for number, content in enumerate(parts, 1)]
    manifest_schema, payload_schema, status = _bundle_kind(payload)
    manifest = {"schema": manifest_schema, "status": status, "part_size_limit": MAX_PART_BYTES,
                "payload": {"schema": payload_schema, "canonical_json_sha256": digest(payload_bytes),
                            "canonical_json_bytes": len(payload_bytes)},
                "declaration": {"path": declaration_path.name, "sha256": digest(declaration_bytes),
                                "bytes": len(declaration_bytes)},
                "overview": overview(payload), "parts": entries,
                "encoding": "UTF-8 JSON; sorted keys, compact separators, finite numbers; JSON-path records reconstruct every redacted value."}
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8") + b"\n"
    if len(manifest_bytes) > MAX_PART_BYTES:
        raise ValueError("Evidence manifest exceeds the publication budget")
    # Parts are exclusive-created. Publish the complete manifest last with an
    # atomic non-overwriting link; interruption leaves incomplete parts, never
    # a successful manifest for a partially written record.
    part_directory.mkdir()
    for entry, content in zip(entries, parts):
        with (destination.parent / entry["path"]).open("xb") as stream:
            stream.write(content)
    with tempfile.TemporaryDirectory(prefix="nwl-evidence-", dir=destination.parent) as temporary:
        ready = Path(temporary) / "manifest.json"
        ready.write_bytes(manifest_bytes)
        os.link(ready, destination)
    verify_bundle(destination)
    return manifest


def verify_bundle(path, *, _allow_retained=True):
    """Return the reconstructed payload and every required relative file path."""
    path = Path(path)
    if not stat.S_ISDIR(path.parent.stat(follow_symlinks=False).st_mode):
        raise ValueError("Evidence base must be a real directory")
    manifest = _json(read_regular(path, MAX_PART_BYTES))
    kinds = {(MANIFEST_SCHEMA, "completed"): PAYLOAD_SCHEMA,
             (PARTIAL_MANIFEST_SCHEMA, "incomplete"): PARTIAL_PAYLOAD_SCHEMA}
    pair = (manifest.get("schema"), manifest.get("status")) if isinstance(manifest, dict) else (None, None)
    if pair not in kinds or manifest.get("part_size_limit") != MAX_PART_BYTES:
        raise ValueError("Invalid evidence manifest schema")
    payload_schema = kinds[pair]
    entries = manifest.get("parts")
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_PARTS:
        raise ValueError("Invalid evidence part count")
    parts, names = [], []
    for number, entry in enumerate(entries, 1):
        expected = f"{path.stem}.parts/part-{number:04d}.json"
        if (not isinstance(entry, dict) or set(entry) != {"path", "bytes", "sha256", "records"}
                or entry.get("path") != expected or type(entry.get("bytes")) is not int
                or not 1 <= entry["bytes"] <= MAX_PART_BYTES
                or type(entry.get("records")) is not int or not 1 <= entry["records"] <= MAX_RECORDS):
            raise ValueError("Unsafe, unordered or invalid evidence part declaration")
        content = read_regular(safe_child(path.parent, expected), MAX_PART_BYTES)
        if len(content) != entry["bytes"] or digest(content) != entry["sha256"]:
            raise ValueError("Evidence part size or hash mismatch")
        part = _json(content)
        if not isinstance(part, dict) or not isinstance(part.get("records"), list) or len(part["records"]) != entry["records"]:
            raise ValueError("Evidence part record count mismatch")
        parts.append(part)
        names.append(expected)
    directory = path.parent / (path.stem + ".parts")
    if {item.name for item in directory.iterdir()} != {PurePosixPath(name).name for name in names}:
        raise ValueError("Unexpected evidence sidecar files")
    payload = reconstruct(parts)
    content = canonical_bytes(payload)
    if len(content) > MAX_PAYLOAD_BYTES or manifest.get("payload") != {
            "schema": payload_schema, "canonical_json_sha256": digest(content), "canonical_json_bytes": len(content)}:
        raise ValueError("Reconstructed evidence payload identity mismatch")
    declaration = manifest.get("declaration")
    if (not isinstance(declaration, dict) or set(declaration) != {"path", "bytes", "sha256"}
            or not isinstance(declaration.get("path"), str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+\.json", declaration["path"])):
        raise ValueError("Unsafe recovery declaration path")
    declared = read_regular(safe_child(path.parent, declaration["path"]), MAX_PART_BYTES)
    if (len(declared) != declaration["bytes"] or digest(declared) != declaration["sha256"]
            or _json(declared) != payload["recovery_declaration"]):
        raise ValueError("Recovery declaration identity mismatch")
    if manifest.get("overview") != overview(payload):
        raise ValueError("Evidence overview differs from the complete record")
    if _bundle_kind(payload) != (pair[0], payload_schema, pair[1]):
        raise ValueError("Payload status differs from its manifest")
    retained_files = []
    retained = payload["recovery_declaration"].get("retained_attempt02_evidence")
    if retained is not None:
        if not _allow_retained or pair[1] != "completed":
            raise ValueError("Nested retained evidence is not supported")
        if (not isinstance(retained, dict) or not isinstance(retained.get("path"), str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]+\.json", retained["path"])):
            raise ValueError("Unsafe retained attempt02 manifest path")
        retained_path = safe_child(path.parent, retained["path"])
        if digest(read_regular(retained_path, MAX_PART_BYTES)) != retained.get("sha256"):
            raise ValueError("Retained attempt02 manifest identity mismatch")
        prior, retained_files = verify_bundle(retained_path, _allow_retained=False)
        if (prior.get("schema") != PARTIAL_PAYLOAD_SCHEMA or prior.get("status") != "incomplete"
                or prior.get("attempt_id") != "recovery-attempt02"
                or digest(canonical_bytes(prior)) != retained.get("canonical_payload_sha256")):
            raise ValueError("Retained attempt02 incomplete evidence identity mismatch")
    return payload, list(dict.fromkeys([path.name, declaration["path"], *names, *retained_files]))


def _recovery_context(attempt, root=ROOT, declaration_name=RECOVERY_DECLARATION):
    attempt, root = Path(attempt).resolve(), Path(root).resolve()
    if attempt.is_relative_to(root):
        raise ValueError("Raw reference evidence must remain outside the repository")
    expected_declarations = {RECOVERY_DECLARATION: RECOVERY_DECLARATION_SHA256,
                             HOSTED_DECLARATION: HOSTED_DECLARATION_SHA256}
    expected_hash = expected_declarations.get(declaration_name)
    if expected_hash is None:
        raise ValueError("Recovery declaration is not an explicitly supported immutable attempt")
    declaration_content = read_regular(root / declaration_name, MAX_PART_BYTES)
    if digest(declaration_content) != expected_hash:
        raise ValueError("Immutable recovery declaration changed")
    declaration = _json(declaration_content)
    plan = _json(read_regular(attempt / "frozen-plan.json"))
    declared_science = declaration["recovery_contract"]["scientific_predeclaration_sha256"]
    if (plan.get("scientific_predeclaration_sha256") != declared_science
            or digest(read_regular(safe_child(root, declaration["recovery_contract"]["scientific_predeclaration"])))
            != declared_science):
        raise ValueError("The immutable scientific predeclaration changed")
    plan_hash = digest(canonical_bytes(plan))
    freeze = _json(read_regular(attempt / "recovery-freeze-observation.json", MAX_PART_BYTES))
    if (read_regular(attempt / "recovery-declaration.json", MAX_PART_BYTES) != declaration_content
            or freeze.get("schema") != "nwl-recovery-freeze-observation-v1"
            or freeze.get("attempt") != declaration["recovery_attempt_id"]
            or freeze.get("recovery_declaration_sha256") != expected_hash
            or freeze.get("frozen_plan_sha256") != plan_hash
            or type(freeze.get("public_model_forward_passes_in_recovery_before_freeze")) is not int
            or freeze["public_model_forward_passes_in_recovery_before_freeze"] != 0
            or freeze.get("original_full_manifest_available") is not False
            or freeze.get("fresh_independent_holdout") is not False):
        raise ValueError("Recovery freeze observation or declaration differs from its original identity")
    sources = plan["source_code_sha256"]
    if not isinstance(sources, dict) or not sources:
        raise ValueError("The frozen source identity is missing")
    if _json(read_regular(attempt / "executed-source-manifest.json")) != sources:
        raise ValueError("Archived source manifest differs from the frozen plan")
    for name, expected in sources.items():
        if (digest(read_regular(safe_child(root, name))) != expected
                or digest(read_regular(safe_child(attempt / "executed-source", name))) != expected):
            raise ValueError("Current or archived implementation differs from the executed source")
    if declaration_name == HOSTED_DECLARATION:
        if (sources != declaration.get("source_code_sha256")
                or plan_hash != declaration.get("expected_frozen_plan_sha256")
                or not isinstance(freeze.get("source_commit"), str)
                or re.fullmatch(r"[0-9a-f]{40}", freeze["source_commit"]) is None
                or freeze.get("ref") != "refs/heads/research/v06-recovery-attempt03"
                or freeze.get("run_attempt") != "1"
                or not isinstance(freeze.get("run_id"), str) or not freeze["run_id"].isdigit()):
            raise ValueError("Hosted execution differs from the predeclared source, plan or run identity")
        stdout = read_regular(attempt.parent / "operational/freeze.stdout.log", MAX_PART_BYTES)
        reported = _json(stdout)
        if (freeze.get("driver_freeze_stdout_sha256") != digest(stdout)
                or freeze.get("driver_freeze_output") != reported
                or reported.get("status") != "frozen" or reported.get("protocol_sha256") != plan_hash
                or type(reported.get("public_model_forward_passes")) is not int
                or reported["public_model_forward_passes"] != 0):
            raise ValueError("Hosted freeze observation differs from the actual zero-forward driver output")
    return attempt, root, declaration, plan, plan_hash, freeze, sources


def _completed_model(attempt, key, plan, plan_hash, sources):
    directory = attempt / key
    summary = _json(read_regular(directory / "summary.json"))
    started = _json(read_regular(directory / "execution-started.json"))
    if (summary.get("schema") != "nwl-generation-suite-reference-summary-v1"
                or summary.get("status") != "completed" or summary.get("error") is not None
                or summary.get("protocol_sha256") != plan_hash or started.get("protocol_sha256") != plan_hash
                or summary.get("source_code_sha256") != sources
                or summary.get("scientific_predeclaration_sha256") != plan["scientific_predeclaration_sha256"]
                or summary.get("assets") != plan["assets"] or summary.get("packages") != plan["packages"]
                or summary.get("python") != plan["python"] or summary.get("environment") != plan["environment"]
                or summary.get("selection") != plan["protocol"]["selection"]
                or summary.get("model") != plan["protocol"]["models"][key]["model"]
                or summary.get("source_files_unchanged") is not True
                or summary.get("implementation_files_unchanged") is not True):
        raise ValueError("Completed model summary differs from the frozen reference identity")
    raw_content = read_regular(directory / "raw-result.json")
    if digest(raw_content) != summary.get("raw_result_sha256"):
        raise ValueError("Raw result differs from the completed summary identity")
    if _redacted_result(_json(raw_content)) != summary.get("result"):
        raise ValueError("Redacted summary differs from the completed raw measurements")
    assert_redacted(summary)
    return summary


def build_recovery_payload(attempt, root=ROOT, *, declaration_name=RECOVERY_DECLARATION,
                           model_attempts=None):
    attempt, root, declaration, plan, plan_hash, freeze, sources = _recovery_context(
        attempt, root, declaration_name)
    models, observations = {}, {}
    if model_attempts is not None and set(model_attempts) != set(MODEL_KEYS):
        raise ValueError("Independent worker assembly requires exactly both declared model attempts")
    if declaration_name == HOSTED_DECLARATION and (model_attempts is None or freeze.get("shared_freeze") is not None):
        raise ValueError("Attempt03 assembly requires the original shared freeze and both independent workers")
    for key in MODEL_KEYS:
        directory = attempt
        if model_attempts is not None:
            context = _recovery_context(model_attempts[key], root, declaration_name)
            directory, _, other_declaration, other_plan, other_hash, other_freeze, other_sources = context
            if other_plan != plan or other_hash != plan_hash or other_sources != sources or other_declaration != declaration:
                raise ValueError("Independent hosted workers have different frozen plans")
            if declaration_name == HOSTED_DECLARATION:
                expected_shared = {"frozen_plan_sha256": plan_hash, "freeze_observation_sha256": digest(
                    read_regular(attempt / "recovery-freeze-observation.json", MAX_PART_BYTES))}
                if (other_freeze.get("shared_freeze") != expected_shared
                        or any(other_freeze.get(field) != freeze.get(field)
                               for field in ("source_commit", "run_id", "run_attempt", "ref", "repository"))):
                    raise ValueError("Worker does not bind the same shared pre-inference freeze and workflow run")
            observations[key] = other_freeze
        models[key] = _completed_model(directory, key, plan, plan_hash, sources)
    project = tomllib.loads(read_regular(root / "pyproject.toml").decode("utf-8"))["project"]
    payload = {"schema": PAYLOAD_SCHEMA, "status": "completed", "app_version": project["version"],
            "attempt_id": declaration["recovery_attempt_id"], "protocol_sha256": plan_hash,
            "scientific_predeclaration_sha256": plan["scientific_predeclaration_sha256"],
            "source_code_sha256": sources, "models": models, "recovery_declaration": declaration,
            "freeze_observation": freeze,
            "scope": "Source-bound recovery reproduction of two fixed generated-answer tasks and three fixed conditions per model. The intended cohort was already observed; the original full manifest is unavailable. No fresh holdout, pooling across attempts, winner selection or general ability guarantee."}
    if observations:
        payload["worker_freeze_observations"] = observations
    return payload


def build_partial_payload(attempt, observation_path, root=ROOT):
    """Archive the observed attempt02 interruption without inventing missing results."""
    attempt, root, declaration, plan, plan_hash, freeze, sources = _recovery_context(attempt, root)
    observation_bytes = read_regular(observation_path, MAX_PART_BYTES)
    if digest(observation_bytes) != EXTERNAL_OBSERVATION_SHA256:
        raise ValueError("The preserved external process observation changed")
    observation = _json(observation_bytes)
    if (observation.get("schema") != "nwl-external-process-observation-v1"
            or observation.get("attempt") != "recovery-attempt02" or observation.get("model") != "qwen2.5"
            or type(observation.get("exit_code")) is not int or observation["exit_code"] != 137
            or observation.get("confirmed_cause") is not None
            or observation.get("model_forward_passes_before_termination") is not None
            or observation.get("completed_condition_artifacts") != []
            or observation.get("aggregate") is not None):
        raise ValueError("External observation does not describe the preserved incomplete attempt")
    directory = attempt / "qwen2.5"
    names = {"execution-started.json", "prompt-manifest.json"}
    if set(observation.get("remaining_files", {})) != names or {item.name for item in directory.iterdir()} != names:
        raise ValueError("Incomplete Qwen artifacts differ from the external observation")
    for name, identity in observation["remaining_files"].items():
        content = read_regular(directory / name)
        if len(content) != identity["bytes"] or digest(content) != identity["sha256"]:
            raise ValueError("Incomplete Qwen artifact identity mismatch")
    if _json(read_regular(directory / "execution-started.json")).get("protocol_sha256") != plan_hash:
        raise ValueError("Incomplete Qwen execution used a different plan")
    log = read_regular(attempt / "qwen2.5.log", MAX_PART_BYTES)
    if len(log) != observation["log"]["bytes"] or digest(log) != observation["log"]["sha256"]:
        raise ValueError("External termination log identity mismatch")
    models = {"smollm2": _completed_model(attempt, "smollm2", plan, plan_hash, sources),
              "qwen2.5": {"status": "incomplete", "model": plan["protocol"]["models"]["qwen2.5"]["model"],
                           "aggregate": None, "completed_conditions": [],
                           "model_forward_passes_before_termination": None,
                           "external_observation_sha256": digest(observation_bytes),
                           "external_observation": observation}}
    payload = {"schema": PARTIAL_PAYLOAD_SCHEMA, "status": "incomplete", "attempt_id": declaration["recovery_attempt_id"],
               "protocol_sha256": plan_hash, "scientific_predeclaration_sha256": plan["scientific_predeclaration_sha256"],
               "source_code_sha256": sources, "recovery_declaration": declaration, "freeze_observation": freeze,
               "models": models,
               "scope": "Preserved incomplete recovery attempt02. SmolLM2 completed all three fixed conditions. Qwen2.5 exited with observed code 137; the cause and forward count are unknown, no condition result completed, and restoration could not be verified. This record is not a completed two-model study, a fresh holdout, or an independent pooled observation."}
    overview(payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    publish = subparsers.add_parser("publish", help="Package completed recovery driver outputs without inference")
    publish.add_argument("--attempt", type=Path, required=True)
    publish.add_argument("--output", type=Path, required=True)
    publish.add_argument("--declaration", choices=(RECOVERY_DECLARATION, HOSTED_DECLARATION),
                         default=RECOVERY_DECLARATION)
    publish.add_argument("--model-attempt", action="append", default=[], metavar="MODEL=PATH",
                         help="Assemble independently retained hosted workers against --attempt shared freeze")
    partial = subparsers.add_parser("publish-partial-attempt02", help="Retain the observed incomplete local recovery")
    partial.add_argument("--attempt", type=Path, required=True)
    partial.add_argument("--observation", type=Path, required=True)
    partial.add_argument("--output", type=Path, required=True)
    verify = subparsers.add_parser("verify", help="Verify every part and reconstruct the complete public record")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("--reconstruct", type=Path)
    args = parser.parse_args()
    if args.command == "publish":
        model_attempts = {}
        for item in args.model_attempt:
            key, separator, path = item.partition("=")
            if not separator or key not in MODEL_KEYS or not path or key in model_attempts:
                parser.error("--model-attempt requires each declared MODEL=PATH exactly once")
            model_attempts[key] = Path(path)
        payload = build_recovery_payload(args.attempt, declaration_name=args.declaration,
                                         model_attempts=model_attempts or None)
        manifest = write_bundle(payload, args.output, ROOT / args.declaration)
        print(json.dumps({"status": "published", "parts": len(manifest["parts"]), "payload": manifest["payload"]}))
    elif args.command == "publish-partial-attempt02":
        payload = build_partial_payload(args.attempt, args.observation)
        manifest = write_bundle(payload, args.output, ROOT / RECOVERY_DECLARATION)
        print(json.dumps({"status": "incomplete_attempt_preserved", "parts": len(manifest["parts"]),
                          "payload": manifest["payload"]}))
    else:
        payload, files = verify_bundle(args.manifest)
        if args.reconstruct:
            with args.reconstruct.open("xb") as stream:
                stream.write(canonical_bytes(payload) + b"\n")
        print(json.dumps({"status": "verified", "measurement_status": payload["status"], "required_files": len(files),
                          "payload_sha256": digest(canonical_bytes(payload))}))


if __name__ == "__main__":
    main()
