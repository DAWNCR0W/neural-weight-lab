"""Offline boundaries for shared linked freezes and hosted process retention."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def wrapper(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("nwl_linked_workflow_fixture", ROOT / "scripts/run_linked_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for key, value in {"GITHUB_SHA": "a" * 40, "GITHUB_REPOSITORY": "DAWNCR0W/neural-weight-lab",
                       "GITHUB_REF": module.BRANCH, "GITHUB_RUN_ID": "555", "GITHUB_RUN_ATTEMPT": "1",
                       "GITHUB_JOB": "shared-freeze"}.items():
        monkeypatch.setenv(key, value)
    return module


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode() + b"\n")


def _frozen(wrapper, output):
    reference = wrapper.publication.reference
    plan = {"schema": "nwl-linked-reference-plan-v1",
            "scientific_predeclaration_sha256": reference.PREDECLARATION_SHA256,
            "source_recovery_amendment_sha256": reference.SOURCE_AMENDMENT_SHA256,
            "packages": copy.deepcopy(wrapper.PACKAGES), "python": wrapper.PYTHON_VERSION,
            "protocol": {"selection": {"authored_offline_fixture": True}},
            "prior_reference": {"hosted_provenance": {"shared_freeze_observation": {
                "run_id": wrapper.PRIOR_RUN_ID, "source_commit": wrapper.PRIOR_SOURCE_COMMIT,
                "repository": "DAWNCR0W/neural-weight-lab"}}}}
    freeze = {"schema": "nwl-linked-reference-freeze-observation-v1",
              "protocol_sha256": wrapper.evidence.digest(wrapper.evidence.canonical_bytes(plan)),
              "scientific_predeclaration_sha256": reference.PREDECLARATION_SHA256,
              "source_recovery_amendment_sha256": reference.SOURCE_AMENDMENT_SHA256,
              "public_linked_model_forward_passes": 0, "selection": plan["protocol"]["selection"]}
    _write_json(output / "frozen-plan.json", plan)
    _write_json(output / "freeze-observation.json", freeze)
    stdout = output.parent / "operational/freeze.stdout.log"
    _write_json(stdout, {"status": "frozen", **freeze})
    return plan, freeze, stdout


def _context(wrapper, output):
    """Only wrapper topology is mocked; the separate publisher tests verify science."""
    def read(name):
        return json.loads((output / name).read_bytes())
    plan, freeze, hosted = (read(name) for name in (
        "frozen-plan.json", "freeze-observation.json", "hosted-freeze-observation.json"))
    return {"attempt": output, "plan": plan, "freeze": freeze, "hosted": hosted,
            "plan_hash": wrapper.evidence.digest(wrapper.evidence.canonical_bytes(plan)),
            "files_sha256": {name: wrapper.evidence.digest((output / name).read_bytes()) for name in (
                "frozen-plan.json", "freeze-observation.json", "hosted-freeze-observation.json")}}


def test_hosted_shared_and_worker_freeze_bind_exact_bytes_before_one_execution(wrapper, tmp_path, monkeypatch):
    calls, validated = [], []
    shared, worker = tmp_path / "shared/attempt", tmp_path / "worker/attempt"

    def process(command, directory, label):
        calls.append((label, command))
        output = Path(command[command.index("--output") + 1])
        if label == "freeze":
            return _frozen(wrapper, output)[2]
        (output / label).mkdir()
        return directory / (label + ".stdout.log")

    monkeypatch.setattr(wrapper, "run_process", process)
    monkeypatch.setattr(wrapper.publication, "_context", lambda output, root: _context(wrapper, output))
    monkeypatch.setattr(wrapper.publication, "_completed_model", lambda context, key: validated.append(key))
    wrapper.freeze(tmp_path / "cache", tmp_path / "prior", shared)
    assert [label for label, _ in calls] == ["freeze"]
    shared_host = json.loads((shared / "hosted-freeze-observation.json").read_bytes())
    assert shared_host["shared_freeze"] is None and shared_host["job"] == "shared-freeze"
    monkeypatch.setenv("GITHUB_JOB", "generation")
    wrapper.freeze(tmp_path / "cache", tmp_path / "prior", worker, shared)
    assert [label for label, _ in calls] == ["freeze", "freeze"]
    worker_host = json.loads((worker / "hosted-freeze-observation.json").read_bytes())
    assert worker_host["schema"] == "nwl-linked-hosted-freeze-observation-v1"
    assert worker_host["public_linked_model_forward_passes_before_freeze"] == 0
    assert worker_host["shared_freeze"] == wrapper._shared_binding(_context(wrapper, shared))
    wrapper.execute(tmp_path / "cache", tmp_path / "prior", worker, "qwen2.5", shared)
    assert [label for label, _ in calls] == ["freeze", "freeze", "qwen2.5"]
    assert "--download" not in calls[-1][1]
    assert "--execute-model" in calls[-1][1] and "--prior-attempt" in calls[-1][1]
    assert validated == ["qwen2.5"]
    with pytest.raises(FileExistsError, match="overwritten"):
        wrapper.execute(tmp_path / "cache", tmp_path / "prior", worker, "qwen2.5", shared)
    assert len(calls) == 3


@pytest.mark.parametrize("change", ["plan_bytes", "freeze_bytes", "run", "source", "shared_job"])
def test_worker_refuses_mismatched_shared_provenance_without_scoring(wrapper, tmp_path, monkeypatch, change):
    calls = []
    shared, worker = tmp_path / "shared/attempt", tmp_path / "worker/attempt"

    def process(command, directory, label):
        assert label == "freeze", "No model execution is permitted in this fixture"
        output = Path(command[command.index("--output") + 1])
        calls.append(output)
        result = _frozen(wrapper, output)[2]
        if output == worker and change in {"plan_bytes", "freeze_bytes"}:
            path = output / ("frozen-plan.json" if change == "plan_bytes" else "freeze-observation.json")
            path.write_bytes(path.read_bytes() + b" ")
        return result

    monkeypatch.setattr(wrapper, "run_process", process)
    monkeypatch.setattr(wrapper.publication, "_context", lambda output, root: _context(wrapper, output))
    wrapper.freeze(tmp_path / "cache", tmp_path / "prior", shared)
    monkeypatch.setenv("GITHUB_JOB", "generation")
    if change == "run":
        monkeypatch.setenv("GITHUB_RUN_ID", "556")
    elif change == "source":
        monkeypatch.setenv("GITHUB_SHA", "b" * 40)
    elif change == "shared_job":
        path = shared / "hosted-freeze-observation.json"
        value = json.loads(path.read_bytes())
        value["job"] = "generation"
        _write_json(path, value)
    with pytest.raises(ValueError, match="bytes differ|different source"):
        wrapper.freeze(tmp_path / "cache", tmp_path / "prior", worker, shared)
    assert calls == [shared, worker]
    assert not (worker / "hosted-freeze-observation.json").exists()


@pytest.mark.parametrize("change", ["prior_run", "prior_source", "packages", "python", "forwards", "boolean_zero",
                                    "stdout", "stdout_boolean_zero", "declaration", "amendment"])
def test_freeze_requires_pinned_prior_environment_and_actual_zero_forward_stdout(wrapper, tmp_path, change):
    output = tmp_path / "attempt"
    plan, freeze, stdout = _frozen(wrapper, output)
    if change in {"prior_run", "prior_source"}:
        field = "run_id" if change == "prior_run" else "source_commit"
        plan["prior_reference"]["hosted_provenance"]["shared_freeze_observation"][field] = "different"
    elif change == "packages":
        plan["packages"]["torch"] = "different"
    elif change == "python":
        plan["python"] = "different"
    elif change == "declaration":
        plan["scientific_predeclaration_sha256"] = "0" * 64
    elif change == "amendment":
        plan["source_recovery_amendment_sha256"] = "0" * 64
    elif change == "forwards":
        freeze["public_linked_model_forward_passes"] = 1
    elif change == "boolean_zero":
        freeze["public_linked_model_forward_passes"] = False
    _write_json(output / "frozen-plan.json", plan)
    freeze["protocol_sha256"] = wrapper.evidence.digest(wrapper.evidence.canonical_bytes(plan))
    _write_json(output / "freeze-observation.json", freeze)
    reported = {"status": "frozen", **freeze, **({"unrecorded": True} if change == "stdout" else {})}
    if change == "stdout_boolean_zero":
        reported["public_linked_model_forward_passes"] = False
    _write_json(stdout, reported)
    with pytest.raises(ValueError, match="fixed prior run"):
        wrapper._frozen_identity(output, stdout)


@pytest.mark.parametrize("field,value", [("GITHUB_REF", "refs/heads/main"), ("GITHUB_RUN_ATTEMPT", "2"),
                                         ("GITHUB_JOB", "generation"), ("GITHUB_SHA", "bad-sha")])
def test_wrong_branch_retry_job_or_source_fails_before_a_subprocess(wrapper, monkeypatch, field, value):
    monkeypatch.setenv(field, value)
    monkeypatch.setattr(wrapper.subprocess, "check_output", lambda *args, **kwargs: pytest.fail("No subprocess expected"))
    with pytest.raises(ValueError, match="initial workflow attempt"):
        wrapper.validate_host("freeze")


def test_checkout_must_equal_exact_trigger_sha(wrapper, monkeypatch):
    monkeypatch.setattr(wrapper.subprocess, "check_output", lambda *args, **kwargs: "b" * 40 + "\n")
    with pytest.raises(ValueError, match="exact triggering"):
        wrapper.validate_host("freeze")
    monkeypatch.setattr(wrapper.subprocess, "check_output", lambda *args, **kwargs: "a" * 40 + "\n")
    wrapper.validate_host("freeze")


def test_cache_prior_and_upload_roots_must_be_disjoint(wrapper, tmp_path):
    output = tmp_path / "evidence/attempt"
    values = wrapper.validate_locations(tmp_path / "cache", tmp_path / "prior", output, tmp_path / "shared/attempt")
    assert values[2] == output
    for cache, prior in ((tmp_path / "evidence/cache", tmp_path / "prior"),
                         (tmp_path / "cache", output / "prior"),
                         (ROOT / "cache", tmp_path / "prior")):
        with pytest.raises(ValueError):
            wrapper.validate_locations(cache, prior, output)


@pytest.mark.parametrize("exit_code", [0, 137])
def test_actual_harmless_subprocess_retains_exact_exit_and_host_metadata(wrapper, tmp_path, exit_code):
    command = [sys.executable, "-c", f"import sys; print('Authored offline subprocess'); sys.exit({exit_code})"]
    if exit_code:
        with pytest.raises(RuntimeError, match="return code 137"):
            wrapper.run_process(command, tmp_path, "fixture")
    else:
        wrapper.run_process(command, tmp_path, "fixture")
    value = json.loads((tmp_path / "fixture.process-observation.json").read_bytes())
    assert value["attempt"] == wrapper.ATTEMPT and value["subprocess_returncode"] == exit_code
    assert value["status"] == ("completed" if exit_code == 0 else "failed")
    assert value["confirmed_termination_cause"] is None and "host" in value
    assert value["logs"]["fixture.stdout.log"]["sha256"] == wrapper.evidence.digest((tmp_path / "fixture.stdout.log").read_bytes())
    with pytest.raises(FileExistsError):
        wrapper.run_process(command, tmp_path, "fixture")


def test_launch_failure_is_preserved_without_invented_model_results(wrapper, tmp_path):
    with pytest.raises(RuntimeError, match="return code None"):
        wrapper.run_process([str(tmp_path / "no-executable")], tmp_path, "launch")
    value = json.loads((tmp_path / "launch.process-observation.json").read_bytes())
    assert value["launch_error"]["type"] == "FileNotFoundError"
    assert value["subprocess_returncode"] is None and value["status"] == "failed"


def test_public_artifact_notice_and_operational_sources_are_retained_without_weights(wrapper, tmp_path):
    wrapper.retain_notice(tmp_path)
    assert (tmp_path / "NOTICE.md").read_text(encoding="utf-8") == wrapper.NOTICE
    assert "public GitHub Actions" in wrapper.NOTICE and "30 days" in wrapper.NOTICE
    assert "creativecommons.org/licenses/by-sa/4.0" in wrapper.NOTICE
    assert "creativecommons.org/licenses/by-sa/3.0" in wrapper.NOTICE
    assert "linked-reference-attempt01" in wrapper.NOTICE
    recorded = json.loads((tmp_path / "operational-source-manifest.json").read_bytes())
    assert set(recorded) == set(wrapper.OPERATIONAL_FILES)
    for name, expected in recorded.items():
        assert wrapper.evidence.digest((tmp_path / "operational-source" / name).read_bytes()) == expected
        assert expected == wrapper.evidence.digest((ROOT / name).read_bytes())
    with pytest.raises(FileExistsError):
        wrapper.retain_notice(tmp_path)


def test_job_failure_keeps_prior_assembly_diagnostics_and_own_identity(wrapper, tmp_path, monkeypatch):
    output, prior = tmp_path / "artifact", tmp_path / "prior"
    _write_json(prior / "assembly-failure.json", {"status": "failed", "error": "Authored offline fixture"})
    monkeypatch.setenv("NWL_JOB_STATUS", "failure")
    monkeypatch.setenv("NWL_STEP_ASSEMBLY", "failure")
    monkeypatch.setenv("NWL_STEP_SCIENTIFIC", "skipped")
    monkeypatch.setattr(sys, "argv", ["run_linked_reference.py", "record-job", "--output", str(output),
                                     "--prior-attempt", str(prior)])
    wrapper.main()
    value = json.loads((output / "workflow-job-observation.json").read_bytes())
    assert value["attempt"] == "linked-reference-attempt01"
    assert value["job_status"] == "failure" and value["step_outcomes"]["scientific"] == "skipped"
    assert (output / "prior-assembly/assembly-failure.json").read_bytes() == (prior / "assembly-failure.json").read_bytes()
    assert not (output / "attempt").exists()
