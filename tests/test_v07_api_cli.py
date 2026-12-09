"""Linked-case metadata survives real interfaces and incomplete observations.

The authored demo links exercise transport and statistics, not semantic
equivalence or generalization of the demo model.
"""
import copy
import json
import sys
import time

import pytest
from fastapi.testclient import TestClient

from neural_weight_lab.app import create_app
from neural_weight_lab.cli import main
from neural_weight_lab.jobs import JobCancelled
from neural_weight_lab.runtime import ResearchRuntime, create_demo


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("linked-interface-models")
    create_demo(root / "tiny-demo")
    return root


@pytest.fixture
def client(models, tmp_path):
    app = create_app(models, tmp_path / "work", preload_demo=True, allowed_hosts=["testserver"])
    with TestClient(app) as client:
        client.headers["X-NWL-Token"] = client.get("/api/session").json()["token"]
        yield client


@pytest.fixture
def suite():
    tasks = []
    for identity, prompts in (("first", ["hello", "good morning"]),
                              ("second", ["the sky is", "water is"])):
        tasks.append({"id": identity, "name": identity, "max_new_tokens": 2,
            "stop": [], "prompt_format": {"mode": "raw"}, "dataset": {
                "name": identity, "examples": [
                    {"id": f"{identity}-{number}", "prompt": prompt, "target": " blue",
                     "answers": [" blue", "blue."], "split": "holdout"}
                    for number, prompt in enumerate(prompts)]}})
    return {"schema": "nwl-evaluation-suite-v2", "name": "Authored linked interface check", "tasks": tasks,
        "sampling": {"unit": "linked_case", "cases": [
            {"id": f"case-{number}", "members": {"first": f"first-{number}", "second": f"second-{number}"}}
            for number in range(2)]}}


def run_job(client, suite):
    state = client.get("/api/state").json()
    response = client.post("/api/jobs", json={"kind": "evaluation_suite", "payload": {
        "suite": suite, "bootstrap_samples": 100}, "session_id": state["session_id"],
        "revision": state["model"]["revision"]})
    assert response.status_code == 202, response.text
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = client.get("/api/jobs/" + response.json()["id"]).json()
        if job["status"] not in {"queued", "running"}:
            return job
        time.sleep(0.01)
    raise AssertionError("Linked interface job timed out")


def test_linked_validation_is_model_free_and_checks_all_explicit_members(client, suite, monkeypatch):
    def forbidden_load(*_args, **_kwargs):
        raise AssertionError("Input validation must not load a model")

    monkeypatch.setattr(ResearchRuntime, "_ensure_model", forbidden_load)
    suite["sampling_sha256"] = "0" * 64
    response = client.post("/api/evaluation-suite/validate", json={"suite": suite})
    assert response.status_code == 200, response.text
    checked = response.json()
    assert checked["schema"] == "nwl-evaluation-suite-v2"
    assert checked["sampling"] == suite["sampling"]
    assert checked["counts"]["linked_cases"] == 2
    assert checked["counts"]["selected_examples"] == 4
    assert len(checked["sampling_sha256"]) == 64 and checked["sampling_sha256"] != "0" * 64
    assert client.app.state.lab.runtime.model is None
    invalid = copy.deepcopy(suite)
    del invalid["sampling"]["cases"][0]["members"]["second"]
    response = client.post("/api/evaluation-suite/validate", json={"suite": invalid})
    assert response.status_code == 400
    assert "case" in response.text.lower()
    invalid = copy.deepcopy(suite)
    del invalid["tasks"][0]["dataset"]["examples"][0]["id"]
    response = client.post("/api/evaluation-suite/validate", json={"suite": json.dumps(invalid)})
    assert response.status_code == 400
    assert "explicit example IDs" in response.text
    duplicate = json.dumps(suite).replace('"first": "first-0"',
        '"first": "missing", "firs\\u0074": "first-0"', 1)
    response = client.post("/api/evaluation-suite/validate", json={"suite": duplicate})
    assert response.status_code == 400
    assert "Duplicate JSON key" in response.text
    assert client.app.state.lab.runtime.model is None


def test_linked_job_history_and_download_data_keep_sampling_and_current_overlay(client, suite):
    changed = client.post("/api/edit", json={"tensor": "head.weight", "indices": [0, 0],
        "value": 0.125, "revision": 0})
    assert changed.status_code == 200, changed.text
    before = client.get("/api/patch").json()["edits"]
    job = run_job(client, suite)
    assert job["status"] == "succeeded", job
    report = job["result"]
    assert report["schema"] == "nwl-evaluation-suite-report-v2"
    assert report["sampling"] == report["suite"]["sampling"] == suite["sampling"]
    assert report["sampling_sha256"] == report["suite"]["sampling_sha256"]
    assert report["aggregate"]["case_count"] == 2
    assert report["aggregate"]["answer_observations"] == 4
    assert report["aggregate"]["sampling_unit"] == "linked_case"
    assert report["aggregate"]["primary_confidence_interval"]["joint_case_resampling"] is True
    assert [row["id"] for row in report["aggregate"]["case_results"]] == ["case-0", "case-1"]
    assert report["restoration"]["restored"] is True
    assert report["journal_status"] == "recorded"
    saved = next(row for row in client.get("/api/experiments").json()["experiments"]
                 if row["id"] == report["experiment_id"])
    assert saved["result"]["sampling"] == suite["sampling"]
    assert saved["result"]["aggregate"] == report["aggregate"]
    assert client.get("/api/jobs/" + job["id"]).json()["result"]["sampling_sha256"] == report["sampling_sha256"]
    assert client.get("/api/patch").json()["edits"] == before
    assert client.get("/api/state").json()["model"]["revision"] == 1


@pytest.mark.parametrize("failure,status", [(RuntimeError("Injected linked task failure"), "failed"),
    (JobCancelled("Injected linked task cancellation"), "cancelled")])
def test_linked_partial_job_keeps_case_identity_and_completed_answers(client, suite, monkeypatch, failure, status):
    from neural_weight_lab import evaluation_suites
    original = evaluation_suites._run
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3:
            raise failure
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluation_suites, "_run", interrupted)
    job = run_job(client, suite)
    assert job["status"] == status, job
    report = job["result"]
    assert report["schema"] == "nwl-evaluation-suite-report-v2"
    assert report["sampling"] == suite["sampling"]
    assert len(report["sampling_sha256"]) == 64
    assert report["aggregate"] is None
    assert report["tasks"][0]["status"] == "completed"
    assert report["tasks"][0]["comparison"]["current"]["examples"]
    assert report["restoration"]["restored"] is True
    assert report["journal_status"] == "recorded"
    saved = client.get("/api/experiments").json()["experiments"][0]
    assert saved["result"]["sampling_sha256"] == report["sampling_sha256"]
    assert saved["result"]["aggregate"] is None


def test_existing_cli_commands_execute_and_preserve_linked_case_metadata(models, suite, tmp_path, monkeypatch, capsys):
    source, output = tmp_path / "suite.json", tmp_path / "report.json"
    source.write_text(json.dumps(suite), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["nwl", "validate-suite", str(source)])
    main()
    checked = json.loads(capsys.readouterr().out)
    assert checked["sampling"] == suite["sampling"]
    assert checked["counts"]["linked_cases"] == 2
    monkeypatch.setattr(sys, "argv", ["nwl", "evaluate-suite", "--model", str(models / "tiny-demo"),
        "--suite", str(source), "--output", str(output), "--bootstrap-samples", "100", "--device", "cpu"])
    main()
    assert str(output.resolve()) in capsys.readouterr().out
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema"] == "nwl-evaluation-suite-report-v2"
    assert report["sampling_sha256"] == checked["sampling_sha256"]
    assert report["sampling"] == suite["sampling"]
    assert report["aggregate"]["case_count"] == 2
    assert report["weight_patch"]["edits"] == []


def test_cli_incomplete_linked_result_keeps_sampling_and_no_primary_aggregate(models, suite, tmp_path, monkeypatch, capsys):
    from neural_weight_lab import evaluation_suites
    source, output = tmp_path / "suite.json", tmp_path / "partial.json"
    source.write_text(json.dumps(suite), encoding="utf-8")
    original = evaluation_suites._run
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3:
            raise RuntimeError("Injected CLI second-task failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluation_suites, "_run", interrupted)
    monkeypatch.setattr(sys, "argv", ["nwl", "evaluate-suite", "--model", str(models / "tiny-demo"),
        "--suite", str(source), "--output", str(output), "--bootstrap-samples", "100", "--device", "cpu"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert "Incomplete evidence saved" in capsys.readouterr().err
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema"] == "nwl-evaluation-suite-report-v2"
    assert report["sampling"] == suite["sampling"]
    assert report["aggregate"] is None and report["tasks"][0]["status"] == "completed"
    assert report["restoration"]["restored"] is True
