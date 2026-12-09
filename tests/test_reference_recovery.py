"""Offline tests for hosted recovery ordering, retention and infrastructure observations."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("nwl_recovery_publication", ROOT / "scripts/publish_reference_evidence.py")
PUBLICATION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PUBLICATION)
sys.modules.setdefault("publish_reference_evidence", PUBLICATION)
SPEC = importlib.util.spec_from_file_location("nwl_hosted_recovery", ROOT / "scripts/run_reference_recovery.py")
RECOVERY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RECOVERY)


def test_historical_declaration_retains_attempt02_and_cannot_validate_changed_v07_source():
    content = PUBLICATION.read_regular(ROOT / PUBLICATION.HOSTED_DECLARATION)
    declaration = PUBLICATION._json(content)
    assert PUBLICATION.digest(content) == PUBLICATION.HOSTED_DECLARATION_SHA256
    assert len(declaration["source_code_sha256"]) == 17
    assert declaration["recovery_contract"]["outcome_based_retuning"] is False
    assert declaration["recovery_contract"]["independent_fresh_holdout"] is False
    assert declaration["prior_recovery_attempt"]["status"] == "incomplete"
    retained = declaration["retained_attempt02_evidence"]
    path = ROOT / "docs/evidence" / retained["path"]
    assert PUBLICATION.digest(PUBLICATION.read_regular(path)) == retained["sha256"]
    payload, _ = PUBLICATION.verify_bundle(path)
    assert PUBLICATION.digest(PUBLICATION.canonical_bytes(payload)) == retained["canonical_payload_sha256"]
    assert any(PUBLICATION.digest(PUBLICATION.read_regular(ROOT / name)) != expected
               for name, expected in declaration["source_code_sha256"].items())
    with pytest.raises(ValueError, match="predeclared scientific source changed"):
        RECOVERY.validate_declaration()


def test_host_capacity_observation_reads_only_named_bounded_fields(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       123456 kB\nMemAvailable: 65432 kB\nSecret: do-not-copy\n", encoding="ascii")
    monkeypatch.setenv("AUTHORED_PRIVATE_TOKEN", "do-not-copy-this-either")
    value = RECOVERY.host_observation(meminfo)
    assert value["memory_total_bytes"] == 123456 * 1024
    assert value["memory_available_bytes"] == 65432 * 1024
    assert "do-not-copy" not in json.dumps(value)
    assert set(value) == {"system", "release", "machine", "logical_cpu_count", "memory_total_bytes",
                          "memory_available_bytes", "memory_source"}
    meminfo.write_text("MemTotal: invalid kB\nMemAvailable: -1 kB\n", encoding="ascii")
    value = RECOVERY.host_observation(meminfo)
    assert value["memory_total_bytes"] is None and value["memory_available_bytes"] is None
    meminfo.write_text("MemTotal: 1 kB\n" + "x" * 8192, encoding="ascii")
    assert RECOVERY.host_observation(meminfo)["memory_total_bytes"] is None


def test_real_successful_subprocess_has_immutable_exit_and_log_observation(tmp_path):
    command = [sys.executable, "-c", "print('Authored offline subprocess fixture')"]
    stdout = RECOVERY.run_process(command, tmp_path, "fixture")
    record = json.loads((tmp_path / "fixture.process-observation.json").read_bytes())
    assert record["subprocess_returncode"] == 0 and record["status"] == "completed"
    assert record["logs"][stdout.name]["sha256"] == PUBLICATION.digest(stdout.read_bytes())
    assert record["confirmed_termination_cause"] is None and "host" in record
    original = stdout.read_bytes()
    with pytest.raises(FileExistsError):
        RECOVERY.run_process(command, tmp_path, "fixture")
    assert stdout.read_bytes() == original


def test_real_failed_subprocess_retains_exact_exit_without_guessing_cause(tmp_path):
    with pytest.raises(RuntimeError, match="return code 137"):
        RECOVERY.run_process([sys.executable, "-c", "import sys; sys.exit(137)"], tmp_path, "failure")
    record = json.loads((tmp_path / "failure.process-observation.json").read_bytes())
    assert record["subprocess_returncode"] == 137 and record["status"] == "failed"
    assert record["confirmed_termination_cause"] is None


def test_launch_failure_is_retained_without_a_completed_measurement(tmp_path):
    with pytest.raises(RuntimeError, match="return code None"):
        RECOVERY.run_process([str(tmp_path / "no-executable")], tmp_path, "launch")
    record = json.loads((tmp_path / "launch.process-observation.json").read_bytes())
    assert record["subprocess_returncode"] is None and record["status"] == "failed"
    assert record["launch_error"]["type"] == "FileNotFoundError"


@pytest.mark.parametrize("ref,attempt", [("refs/heads/main", "1"), (RECOVERY.BRANCH, "2"), (RECOVERY.BRANCH, "")])
def test_undeclared_branch_and_reruns_are_rejected_before_any_subprocess(monkeypatch, ref, attempt):
    monkeypatch.setenv("GITHUB_REF", ref)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", attempt)
    monkeypatch.setattr(RECOVERY.subprocess, "check_output", lambda *args, **kwargs: pytest.fail("No subprocess expected"))
    with pytest.raises(ValueError, match="initial workflow attempt"):
        RECOVERY.validate_host()


def test_exact_trigger_commit_is_required(monkeypatch):
    monkeypatch.setenv("GITHUB_REF", RECOVERY.BRANCH)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setattr(RECOVERY.subprocess, "check_output", lambda *args, **kwargs: "b" * 40 + "\n")
    with pytest.raises(ValueError, match="exact triggering"):
        RECOVERY.validate_host()


def test_existing_attempt_cannot_be_overwritten_before_freeze(tmp_path, monkeypatch):
    output = tmp_path / "attempt"
    output.mkdir()
    marker = output / "original.json"
    marker.write_bytes(b"{}\n")
    monkeypatch.setattr(RECOVERY, "validate_declaration", lambda: ({}, b"{}"))
    monkeypatch.setattr(RECOVERY, "run_process", lambda *args: pytest.fail("Existing attempt cannot execute"))
    with pytest.raises(FileExistsError, match="overwritten"):
        RECOVERY.freeze(tmp_path / "cache", output)
    assert marker.read_bytes() == b"{}\n"


def test_missing_shared_freeze_refuses_any_model_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(RECOVERY, "run_process", lambda *args: pytest.fail("No model execution expected"))
    with pytest.raises(ValueError, match="shared freeze"):
        RECOVERY.execute(tmp_path / "cache", tmp_path / "attempt", "qwen2.5", None)


def test_mismatched_shared_plan_refuses_any_model_execution(tmp_path, monkeypatch):
    worker, shared = tmp_path / "worker", tmp_path / "shared"
    def context(path, *args):
        fingerprint = "a" * 64 if path == worker else "b" * 64
        return path, ROOT, {}, {"fixture": fingerprint}, fingerprint, {}, {}
    monkeypatch.setattr(RECOVERY.evidence, "_recovery_context", context)
    monkeypatch.setattr(RECOVERY, "run_process", lambda *args: pytest.fail("No model execution expected"))
    with pytest.raises(ValueError, match="plans differ"):
        RECOVERY.execute(tmp_path / "cache", worker, "qwen2.5", shared)


def test_public_artifact_notice_retains_dataset_licenses_and_operational_source(tmp_path):
    RECOVERY.retain_notice(tmp_path)
    notice = (tmp_path / "NOTICE.md").read_text(encoding="utf-8")
    assert "public GitHub Actions" in notice and "30 days" in notice
    assert "creativecommons.org/licenses/by-sa/4.0" in notice
    assert "creativecommons.org/licenses/by-sa/3.0" in notice
    assert "Model weights and download caches are excluded" in notice
    assert (tmp_path / "operational-source/reference-recovery.yml").read_bytes() == (
        ROOT / ".github/workflows/reference-recovery.yml").read_bytes()
    assert (tmp_path / "operational-source/v0.6.0-recovery-attempt03-declaration.json").read_bytes() == (
        ROOT / PUBLICATION.HOSTED_DECLARATION).read_bytes()
