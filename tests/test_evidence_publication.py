"""Offline integrity checks for complete, bounded public reference records."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("nwl_evidence_publication", ROOT / "scripts/publish_reference_evidence.py")
PUBLICATION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PUBLICATION)


def evidence_payload(*, large=False):
    aggregate = {"status": "complete", "primary_metric": "normalized_exact_match", "examples": 32,
                 "baseline": 0.25, "current": 0.25, "mean_delta": 0.0,
                 "primary_confidence_interval": {"interval": [0.0, 0.0], "warnings": ["Degenerate observed interval"]},
                 "regressed_examples": 0, "improved_examples": 0, "worst_task_delta": 0.0, "worst_example_delta": 0.0}
    model = {"status": "completed", "model": {"repository": "authored/offline-fixture"}, "cost": {"elapsed_seconds": 0.0},
             "result": {"conditions": {name: {"status": "completed", "aggregate": copy.deepcopy(aggregate)}
                                       for name in PUBLICATION.CONDITIONS}}}
    payload = {"schema": PUBLICATION.PAYLOAD_SCHEMA, "status": "completed", "attempt_id": "offline-fixture",
               "protocol_sha256": "a" * 64, "scope": "Authored offline publication fixture; no model result.",
               "models": {key: copy.deepcopy(model) for key in PUBLICATION.MODEL_KEYS},
               "recovery_declaration": {"schema": "authored-offline-recovery-fixture", "original_record_available": False}}
    if large:
        payload["authored_numeric_examples"] = {
            f"batch-{batch:02d}": [{"id": f"row-{batch}-{row}", "scores": [1 / 3, -0.0, 0.1 + 0.2, 1e-100],
                                   "outcome": {"correct": False, "change": None}}
                                  for row in range(80)] for batch in range(24)}
    return payload


def make_bundle(root, *, large=False):
    payload = evidence_payload(large=large)
    root.mkdir(parents=True, exist_ok=True)
    declaration = root / "recovery.json"
    declaration.write_bytes(PUBLICATION.canonical_bytes(payload["recovery_declaration"]) + b"\n")
    destination = root / "reference.json"
    manifest = PUBLICATION.write_bundle(payload, destination, declaration)
    return payload, destination, manifest


def _replace_manifest(path, value):
    path.write_bytes(PUBLICATION.canonical_bytes(value) + b"\n")


def test_bounded_parts_roundtrip_every_value_and_remain_deterministic(tmp_path):
    payload, path, manifest = make_bundle(tmp_path, large=True)
    actual, files = PUBLICATION.verify_bundle(path)
    assert PUBLICATION.canonical_bytes(actual) == PUBLICATION.canonical_bytes(payload)
    assert len(manifest["parts"]) > 1
    assert manifest["payload"]["canonical_json_sha256"] == hashlib.sha256(PUBLICATION.canonical_bytes(payload)).hexdigest()
    assert len(files) == len(manifest["parts"]) + 2
    assert all(0 < (tmp_path / entry["path"]).stat().st_size <= 96_000 for entry in manifest["parts"])
    second = PUBLICATION.write_bundle(payload, tmp_path / "second.json", tmp_path / "recovery.json")
    assert manifest["payload"] == second["payload"]
    assert [entry["sha256"] for entry in manifest["parts"]] == [entry["sha256"] for entry in second["parts"]]
    assert manifest["overview"] == second["overview"]
    with pytest.raises(FileExistsError, match="immutable"):
        PUBLICATION.write_bundle(payload, path, tmp_path / "recovery.json")


@pytest.mark.parametrize("change", ["missing", "modified", "extra", "wrong_size", "wrong_hash", "wrong_count",
                                    "traversal", "absolute", "wrong_overview", "wrong_payload", "declaration"])
def test_publication_rejects_incomplete_or_modified_evidence(tmp_path, change):
    _, path, manifest = make_bundle(tmp_path)
    part = tmp_path / manifest["parts"][0]["path"]
    if change == "missing":
        part.unlink()
    elif change == "modified":
        part.write_bytes(part.read_bytes() + b" ")
    elif change == "extra":
        (part.parent / "unlisted.json").write_text("{}", encoding="utf-8")
    elif change == "wrong_size":
        manifest["parts"][0]["bytes"] += 1
    elif change == "wrong_hash":
        manifest["parts"][0]["sha256"] = "0" * 64
    elif change == "wrong_count":
        manifest["parts"][0]["records"] += 1
    elif change == "traversal":
        manifest["parts"][0]["path"] = "../outside.json"
    elif change == "absolute":
        manifest["parts"][0]["path"] = str(part)
    elif change == "wrong_overview":
        manifest["overview"]["attempt_id"] = "unmeasured-attempt"
    elif change == "wrong_payload":
        manifest["payload"]["canonical_json_sha256"] = "0" * 64
    else:
        (tmp_path / "recovery.json").write_text("{}", encoding="utf-8")
    _replace_manifest(path, manifest)
    with pytest.raises((ValueError, OSError)):
        PUBLICATION.verify_bundle(path)


@pytest.mark.parametrize("target", ["part", "directory", "manifest", "declaration"])
def test_publication_rejects_symbolic_links(tmp_path, target):
    _, path, manifest = make_bundle(tmp_path / "evidence")
    part = path.parent / manifest["parts"][0]["path"]
    original = {"part": part, "directory": part.parent, "manifest": path,
                "declaration": path.parent / "recovery.json"}[target]
    moved = tmp_path / ("moved-" + original.name)
    original.rename(moved)
    try:
        original.symlink_to(moved, target_is_directory=target == "directory")
    except OSError:
        pytest.skip("Symbolic links are unavailable in this operating-system account")
    with pytest.raises((ValueError, OSError)):
        PUBLICATION.verify_bundle(path)


@pytest.mark.parametrize("records", [
    [{"path": [], "kind": "object", "keys": ["a"]}],
    [{"path": [], "kind": "value", "value": {}}, {"path": [], "kind": "value", "value": {}}],
    [{"path": [], "kind": "value", "value": {}}, {"path": ["a"], "kind": "value", "value": 1}],
    [{"path": [], "kind": "array", "length": 1}, {"path": [True], "kind": "value", "value": 1}],
    [{"path": [], "kind": "object", "keys": ["a", "a"]}],
])
def test_reconstruction_rejects_missing_overlapping_and_ambiguous_records(records):
    with pytest.raises(ValueError):
        PUBLICATION.reconstruct([{"schema": PUBLICATION.PART_SCHEMA, "records": records}])


def test_redaction_preserves_original_hash_schemes_and_rejects_plaintext():
    original = {"prompt": "Authored private fixture", "completion": "fixture", "target": "fixture",
                "answers": ["fixture"], "input_ids": [1, 2], "prompt_sha256": "existing-specific-scheme",
                "statistics": {"accuracy": 0.25}, "changes": [{"old_value": 1.0, "new_value": 2.0}]}
    redacted = PUBLICATION._redacted_result(original)
    PUBLICATION.assert_redacted(redacted)
    assert redacted["prompt_sha256"] == "existing-specific-scheme"
    assert redacted["redacted_values_sha256"]["fields"]["prompt"] == PUBLICATION.digest(
        PUBLICATION.canonical_bytes(original["prompt"]))
    assert redacted["completion_characters"] == 7
    assert "changes" not in redacted and "completion" not in redacted
    with pytest.raises(ValueError, match="Unredacted"):
        PUBLICATION.split_payload(original)
    redacted["redacted_values_sha256"]["fields"]["prompt"] = "plaintext disguised as a hash"
    with pytest.raises(ValueError, match="Unredacted"):
        PUBLICATION.split_payload(redacted)


def test_nonfinite_duplicate_json_and_oversize_scalar_are_rejected():
    for content in (b'{"metric":NaN}', b'{"metric":1,"metric":2}'):
        with pytest.raises(ValueError):
            PUBLICATION._json(content)
    with pytest.raises(ValueError, match="single scalar"):
        PUBLICATION.split_payload({"description": "a" * 96_000})


@pytest.mark.parametrize("change", ["model", "condition", "status", "failed_report", "missing_report_status"])
def test_incomplete_science_cannot_be_promoted_to_completed_overview(change):
    payload = evidence_payload()
    if change == "model":
        del payload["models"]["smollm2"]
    elif change == "condition":
        del payload["models"]["smollm2"]["result"]["conditions"][PUBLICATION.CONDITIONS[0]]
    elif change == "failed_report":
        report = payload["models"]["smollm2"]["result"]["conditions"][PUBLICATION.CONDITIONS[0]]
        report["status"] = "failed"
        assert report["aggregate"]["status"] == "complete"
    elif change == "missing_report_status":
        del payload["models"]["smollm2"]["result"]["conditions"][PUBLICATION.CONDITIONS[0]]["status"]
    else:
        payload["models"]["smollm2"]["result"]["conditions"][PUBLICATION.CONDITIONS[0]]["aggregate"] = None
    with pytest.raises(ValueError):
        PUBLICATION.overview(payload)


def _frozen_reference(tmp_path):
    root, attempt = tmp_path / "repository", tmp_path / "private-attempt"
    root.mkdir()
    attempt.mkdir()
    declaration_path = root / PUBLICATION.RECOVERY_DECLARATION
    declaration_path.parent.mkdir(parents=True)
    declaration_content = (ROOT / PUBLICATION.RECOVERY_DECLARATION).read_bytes()
    declaration_path.write_bytes(declaration_content)
    (attempt / "recovery-declaration.json").write_bytes(declaration_content)
    declaration = json.loads(declaration_content)
    science_path = declaration["recovery_contract"]["scientific_predeclaration"]
    (root / science_path).write_bytes((ROOT / science_path).read_bytes())
    (root / "pyproject.toml").write_text('[project]\nversion = "0.6.0"\n', encoding="utf-8")
    source = b"# Authored offline binding fixture; no model execution.\n"
    (root / "measured.py").write_bytes(source)
    archive = attempt / "executed-source"
    archive.mkdir()
    (archive / "measured.py").write_bytes(source)
    identities = {"measured.py": PUBLICATION.digest(source)}
    model = {"repository": "authored/offline-fixture"}
    plan = {"source_code_sha256": identities,
            "scientific_predeclaration_sha256": declaration["recovery_contract"]["scientific_predeclaration_sha256"],
            "assets": [], "packages": {"fixture": "offline"}, "python": "offline-fixture",
            "environment": {"device": "fixture"},
            "protocol": {"selection": {"fixture": True}, "models": {key: {"model": model}
                                                                       for key in PUBLICATION.MODEL_KEYS}}}
    plan_hash = PUBLICATION.digest(PUBLICATION.canonical_bytes(plan))
    freeze = {"schema": "nwl-recovery-freeze-observation-v1", "attempt": declaration["recovery_attempt_id"],
              "recovery_declaration_sha256": PUBLICATION.RECOVERY_DECLARATION_SHA256,
              "frozen_plan_sha256": plan_hash, "public_model_forward_passes_in_recovery_before_freeze": 0,
              "original_full_manifest_available": False, "fresh_independent_holdout": False}
    for name, value in (("frozen-plan.json", plan), ("recovery-freeze-observation.json", freeze),
                        ("executed-source-manifest.json", identities)):
        (attempt / name).write_bytes(PUBLICATION.canonical_bytes(value) + b"\n")
    for key, fixture in evidence_payload()["models"].items():
        directory = attempt / key
        directory.mkdir()
        raw = {**fixture["result"], "prompt": "Authored private text", "completion": "Authored completion"}
        raw_content = PUBLICATION.canonical_bytes(raw) + b"\n"
        summary = {**fixture, "schema": "nwl-generation-suite-reference-summary-v1", "error": None,
                   "protocol_sha256": plan_hash, "source_code_sha256": identities,
                   "scientific_predeclaration_sha256": plan["scientific_predeclaration_sha256"],
                   "assets": [], "packages": plan["packages"], "python": plan["python"],
                   "environment": plan["environment"], "selection": plan["protocol"]["selection"],
                   "source_files_unchanged": True, "implementation_files_unchanged": True,
                   "raw_result_sha256": PUBLICATION.digest(raw_content), "result": PUBLICATION._redacted_result(raw)}
        (directory / "summary.json").write_bytes(PUBLICATION.canonical_bytes(summary) + b"\n")
        (directory / "raw-result.json").write_bytes(raw_content)
        (directory / "execution-started.json").write_bytes(PUBLICATION.canonical_bytes({"protocol_sha256": plan_hash}))
    return root, attempt


def test_publication_binds_freeze_archived_sources_raw_results_and_redacted_summary(tmp_path):
    root, attempt = _frozen_reference(tmp_path)
    payload = PUBLICATION.build_recovery_payload(attempt, root)
    assert payload["attempt_id"] == "recovery-attempt02"
    assert payload["freeze_observation"]["fresh_independent_holdout"] is False
    assert set(payload["models"]) == set(PUBLICATION.MODEL_KEYS)
    assert "prompt" not in payload["models"]["smollm2"]["result"]
    PUBLICATION.assert_redacted(payload)
    PUBLICATION.overview(payload)


@pytest.mark.parametrize("change", ["source", "archive", "raw", "redacted", "freeze", "partial"])
def test_changed_or_partial_reference_cannot_be_published(tmp_path, change):
    root, attempt = _frozen_reference(tmp_path)
    if change == "source":
        (root / "measured.py").write_bytes(b"# Different source\n")
    elif change == "archive":
        (attempt / "executed-source/measured.py").write_bytes(b"# Different archived source\n")
    elif change == "raw":
        (attempt / "smollm2/raw-result.json").write_bytes(b"{}\n")
    elif change == "freeze":
        path = attempt / "recovery-freeze-observation.json"
        value = json.loads(path.read_bytes())
        value["public_model_forward_passes_in_recovery_before_freeze"] = 1
        path.write_bytes(PUBLICATION.canonical_bytes(value))
    else:
        path = attempt / "smollm2/summary.json"
        value = json.loads(path.read_bytes())
        if change == "partial":
            value["status"] = "failed"
        else:
            value["result"]["conditions"][PUBLICATION.CONDITIONS[0]]["aggregate"]["current"] = 1.0
        path.write_bytes(PUBLICATION.canonical_bytes(value))
    with pytest.raises(ValueError):
        PUBLICATION.build_recovery_payload(attempt, root)


def test_preserved_attempt02_is_incomplete_redacted_and_not_promotable():
    path = ROOT / "docs/evidence/v0.6.0-generation-recovery-attempt02-partial.json"
    payload, names = PUBLICATION.verify_bundle(path)
    assert payload["schema"] == PUBLICATION.PARTIAL_PAYLOAD_SCHEMA
    assert payload["status"] == "incomplete" and payload["attempt_id"] == "recovery-attempt02"
    assert len(names) == 9
    assert payload["models"]["smollm2"]["status"] == "completed"
    qwen = payload["models"]["qwen2.5"]
    assert qwen["status"] == "incomplete" and qwen["aggregate"] is None
    assert qwen["completed_conditions"] == [] and qwen["model_forward_passes_before_termination"] is None
    assert qwen["external_observation"]["exit_code"] == 137
    assert qwen["external_observation"]["confirmed_cause"] is None
    PUBLICATION.assert_redacted(payload)
    payload.update(schema=PUBLICATION.PAYLOAD_SCHEMA, status="completed")
    with pytest.raises(ValueError, match="Incomplete model"):
        PUBLICATION.overview(payload)


@pytest.mark.parametrize("change", ["completed_qwen", "invented_result", "invented_aggregate", "known_cause",
                                    "known_forwards", "missing_condition"])
def test_partial_overview_rejects_fabricated_completion_or_missing_smol_condition(change):
    payload, _ = PUBLICATION.verify_bundle(ROOT / "docs/evidence/v0.6.0-generation-recovery-attempt02-partial.json")
    qwen = payload["models"]["qwen2.5"]
    if change == "completed_qwen":
        qwen["status"] = "completed"
    elif change == "invented_result":
        qwen["result"] = {}
    elif change == "invented_aggregate":
        qwen["aggregate"] = {"status": "complete"}
    elif change == "known_cause":
        qwen["external_observation"]["confirmed_cause"] = "out of memory"
    elif change == "known_forwards":
        qwen["model_forward_passes_before_termination"] = 0
    else:
        del payload["models"]["smollm2"]["result"]["conditions"][PUBLICATION.CONDITIONS[0]]
    with pytest.raises(ValueError):
        PUBLICATION.overview(payload)


def _retained_bundle(tmp_path):
    prior_path = ROOT / "docs/evidence/v0.6.0-generation-recovery-attempt02-partial.json"
    _, files = PUBLICATION.verify_bundle(prior_path)
    for name in files:
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((prior_path.parent / name).read_bytes())
    content = (ROOT / PUBLICATION.HOSTED_DECLARATION).read_bytes()
    declaration = tmp_path / Path(PUBLICATION.HOSTED_DECLARATION).name
    declaration.write_bytes(content)
    payload = evidence_payload()
    payload["recovery_declaration"] = json.loads(content)
    destination = tmp_path / "current.json"
    PUBLICATION.write_bundle(payload, destination, declaration)
    return destination, files


def test_completed_bundle_requires_every_retained_incomplete_sidecar(tmp_path):
    destination, files = _retained_bundle(tmp_path)
    _, required = PUBLICATION.verify_bundle(destination)
    assert set(files).issubset(required)
    assert PUBLICATION.digest((ROOT / PUBLICATION.HOSTED_DECLARATION).read_bytes()) == PUBLICATION.HOSTED_DECLARATION_SHA256
    part = next(name for name in files if ".parts/" in name)
    (tmp_path / part).unlink()
    with pytest.raises(OSError):
        PUBLICATION.verify_bundle(destination)


@pytest.mark.parametrize("change", ["manifest", "part", "old_declaration", "retained_path"])
def test_retained_attempt_identity_cannot_be_replaced(tmp_path, change):
    destination, files = _retained_bundle(tmp_path)
    if change == "manifest":
        path = tmp_path / files[0]
    elif change == "part":
        path = tmp_path / next(name for name in files if ".parts/" in name)
    elif change == "old_declaration":
        path = tmp_path / Path(PUBLICATION.RECOVERY_DECLARATION).name
    else:
        path = tmp_path / Path(PUBLICATION.HOSTED_DECLARATION).name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        PUBLICATION.verify_bundle(destination)


def _hosted_reference(tmp_path, monkeypatch):
    """Authored offline hosted topology; the test-only immutable hash is explicit."""
    root, shared = _frozen_reference(tmp_path)
    plan = json.loads((shared / "frozen-plan.json").read_bytes())
    plan_hash = PUBLICATION.digest(PUBLICATION.canonical_bytes(plan))
    declaration = json.loads((shared / "recovery-declaration.json").read_bytes())
    declaration.update(recovery_attempt_id="recovery-attempt03", source_code_sha256=plan["source_code_sha256"],
                       expected_frozen_plan_sha256=plan_hash)
    content = PUBLICATION.canonical_bytes(declaration) + b"\n"
    monkeypatch.setattr(PUBLICATION, "HOSTED_DECLARATION_SHA256", PUBLICATION.digest(content))
    (root / PUBLICATION.HOSTED_DECLARATION).write_bytes(content)
    (shared / "recovery-declaration.json").write_bytes(content)
    reported = {"status": "frozen", "protocol_sha256": plan_hash, "public_model_forward_passes": 0}
    stdout = PUBLICATION.canonical_bytes(reported) + b"\n"
    operational = shared.parent / "operational"
    operational.mkdir()
    (operational / "freeze.stdout.log").write_bytes(stdout)
    freeze = json.loads((shared / "recovery-freeze-observation.json").read_bytes())
    freeze.update(attempt="recovery-attempt03", recovery_declaration_sha256=PUBLICATION.digest(content),
                  source_commit="a" * 40, repository="authored/offline-fixture", run_id="123", run_attempt="1",
                  ref="refs/heads/research/v06-recovery-attempt03", job="shared-freeze", shared_freeze=None,
                  driver_freeze_stdout_sha256=PUBLICATION.digest(stdout), driver_freeze_output=reported)
    freeze_bytes = PUBLICATION.canonical_bytes(freeze) + b"\n"
    (shared / "recovery-freeze-observation.json").write_bytes(freeze_bytes)
    workers = {}
    for key in PUBLICATION.MODEL_KEYS:
        worker = tmp_path / ("worker-" + key) / "attempt"
        shutil.copytree(shared, worker)
        shutil.copytree(operational, worker.parent / "operational")
        worker_freeze = copy.deepcopy(freeze)
        worker_freeze.update(job="generation", shared_freeze={
            "frozen_plan_sha256": plan_hash, "freeze_observation_sha256": PUBLICATION.digest(freeze_bytes)})
        (worker / "recovery-freeze-observation.json").write_bytes(PUBLICATION.canonical_bytes(worker_freeze) + b"\n")
        shutil.rmtree(worker / next(model for model in PUBLICATION.MODEL_KEYS if model != key))
        workers[key] = worker
    for key in PUBLICATION.MODEL_KEYS:
        shutil.rmtree(shared / key)
    return root, shared, workers


def test_hosted_assembly_binds_both_independent_workers_to_actual_shared_freeze(tmp_path, monkeypatch):
    root, shared, workers = _hosted_reference(tmp_path, monkeypatch)
    payload = PUBLICATION.build_recovery_payload(shared, root, declaration_name=PUBLICATION.HOSTED_DECLARATION,
                                                 model_attempts=workers)
    assert payload["status"] == "completed" and payload["attempt_id"] == "recovery-attempt03"
    assert set(payload["worker_freeze_observations"]) == set(PUBLICATION.MODEL_KEYS)
    assert not any((shared / key).exists() for key in PUBLICATION.MODEL_KEYS)
    PUBLICATION.overview(payload)


@pytest.mark.parametrize("change", ["plan", "run", "commit", "shared", "stdout", "forwards", "declaration",
                                    "missing_worker", "missing_summary", "wrong_model", "retry"])
def test_hosted_assembly_rejects_mismatched_or_unfinished_workers(tmp_path, monkeypatch, change):
    root, shared, workers = _hosted_reference(tmp_path, monkeypatch)
    worker = workers["qwen2.5"]
    path = worker / "recovery-freeze-observation.json"
    freeze = json.loads(path.read_bytes())
    if change == "plan":
        target = worker / "frozen-plan.json"
        value = json.loads(target.read_bytes())
        value["environment"]["unexpected"] = True
        target.write_bytes(PUBLICATION.canonical_bytes(value))
    elif change in {"run", "commit", "shared", "retry"}:
        if change == "run":
            freeze["run_id"] = "124"
        elif change == "commit":
            freeze["source_commit"] = "b" * 40
        elif change == "retry":
            freeze["run_attempt"] = "2"
        else:
            freeze["shared_freeze"]["freeze_observation_sha256"] = "0" * 64
        path.write_bytes(PUBLICATION.canonical_bytes(freeze))
    elif change in {"stdout", "forwards"}:
        output = worker.parent / "operational/freeze.stdout.log"
        value = json.loads(output.read_bytes())
        value["public_model_forward_passes"] = 1
        content = PUBLICATION.canonical_bytes(value)
        output.write_bytes(content)
        if change == "forwards":
            freeze.update(driver_freeze_stdout_sha256=PUBLICATION.digest(content), driver_freeze_output=value)
            path.write_bytes(PUBLICATION.canonical_bytes(freeze))
    elif change == "declaration":
        (worker / "recovery-declaration.json").write_bytes(b"{}\n")
    elif change == "missing_worker":
        del workers["qwen2.5"]
    elif change == "missing_summary":
        (worker / "qwen2.5/summary.json").unlink()
    else:
        target = worker / "qwen2.5/summary.json"
        value = json.loads(target.read_bytes())
        value["model"] = {"repository": "different/model"}
        target.write_bytes(PUBLICATION.canonical_bytes(value))
    with pytest.raises((ValueError, OSError)):
        PUBLICATION.build_recovery_payload(shared, root, declaration_name=PUBLICATION.HOSTED_DECLARATION,
                                           model_attempts=workers)
