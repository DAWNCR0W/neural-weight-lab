"""Actual suite execution, bounded progress and durable evidence interfaces."""
import copy
import json
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from neural_weight_lab.app import create_app
from neural_weight_lab.cli import main
from neural_weight_lab.jobs import JobCancelled, ResearchJobs
from neural_weight_lab.runtime import ResearchRuntime, create_demo


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("suite-interface-models")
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
    for identity, prompts in (("greetings", ["hello", "good morning"]),
                              ("facts", ["the sky is", "water is"])):
        tasks.append({"id": identity, "name": identity.title(), "max_new_tokens": 2,
            "stop": [], "prompt_format": {"mode": "raw"}, "dataset": {
                "name": identity.title(), "examples": [
                    {"id": str(number), "prompt": prompt, "target": " blue",
                     "answers": [" blue", "blue."], "split": "holdout"}
                    for number, prompt in enumerate(prompts)]}})
    return {"schema": "nwl-evaluation-suite-v1", "name": "Two fixed authored tasks", "tasks": tasks}


def run_job(client, kind, payload):
    state = client.get("/api/state").json()
    response = client.post("/api/jobs", json={"kind": kind, "payload": payload,
        "session_id": state["session_id"], "revision": state["model"]["revision"]})
    assert response.status_code == 202, response.text
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = client.get("/api/jobs/" + response.json()["id"]).json()
        if job["status"] not in {"queued", "running"}:
            return job
        time.sleep(0.01)
    raise AssertionError("Suite interface job timed out")


def test_suite_validation_is_model_free_authenticated_and_rejects_overlap(client, suite, monkeypatch):
    def forbidden_load(*_args, **_kwargs):
        raise AssertionError("Schema validation must not load a model")

    monkeypatch.setattr(ResearchRuntime, "_ensure_model", forbidden_load)
    response = client.post("/api/evaluation-suite/validate", json={"suite": suite})
    assert response.status_code == 200, response.text
    assert response.json()["counts"] == {"tasks": 2, "selected_examples": 4, "declared_examples": 4}
    assert client.app.state.lab.runtime.model is None
    assert client.post("/api/evaluation-suite/validate", json={"suite": suite},
        headers={"X-NWL-Token": "incorrect"}).status_code == 403
    invalid = copy.deepcopy(suite)
    invalid["tasks"][1]["dataset"]["examples"][0]["prompt"] = "  HELLO  "
    assert client.post("/api/evaluation-suite/validate", json={"suite": invalid}).status_code == 400


def test_suite_http_executes_current_overlay_without_changing_edits(client, suite):
    response = client.post("/api/edit", json={"tensor": "head.weight", "indices": [0, 0],
        "value": 0.125, "revision": 0})
    assert response.status_code == 200, response.text
    before = client.get("/api/patch").json()["edits"]
    job = run_job(client, "evaluation_suite", {"suite": suite, "bootstrap_samples": 100})
    assert job["status"] == "succeeded", job
    report = job["result"]
    assert report["status"] == "completed" and report["journal_status"] == "recorded"
    assert report["aggregate"]["tasks"] == 2 and report["aggregate"]["examples"] == 4
    assert report["aggregate"]["primary_metric"] == "normalized_exact_match"
    assert report["applied"] is False and report["winner_selected"] is False
    assert report["restoration"]["restored"] is True
    assert report["initial_active_edit_count"] == 1
    assert all(task["prompt_manifest"]["prompt_format"]["mode"] == "raw" for task in report["tasks"])
    assert client.get("/api/patch").json()["edits"] == before
    assert client.get("/api/state").json()["model"]["revision"] == 1
    assert job["progress"]["completed_tasks"] == 2
    assert client.post("/api/proposals/apply", json={"experiment_id": report["experiment_id"]}).status_code == 400


@pytest.mark.parametrize("failure,status", [(RuntimeError("Injected second-task failure"), "failed"),
    (JobCancelled("Injected second-task cancellation"), "cancelled")])
def test_partial_suite_retains_completed_task_and_journals_restoration(client, suite, monkeypatch, failure, status):
    from neural_weight_lab import evaluation_suites
    real_run = evaluation_suites._run
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3:
            raise failure
        return real_run(*args, **kwargs)

    monkeypatch.setattr(evaluation_suites, "_run", interrupted)
    job = run_job(client, "evaluation_suite", {"suite": suite, "bootstrap_samples": 100})
    assert job["status"] == status, job
    report = job["result"]
    assert report["aggregate"] is None and report["journal_status"] == "recorded"
    assert [task["status"] for task in report["tasks"]] == ["completed", status]
    assert report["tasks"][0]["comparison"]["current"]["examples"]
    assert report["restoration"]["restored"] is True
    assert job["progress"]["completed_tasks"] == 1 and job["progress"]["task_id"] == "facts"
    saved = client.get("/api/experiments").json()["experiments"][0]
    assert saved["id"] == report["experiment_id"] and saved["result"]["aggregate"] is None
    assert client.get("/api/state").json()["model"]["revision"] == 0


@pytest.mark.parametrize("complete", [False, True])
def test_suite_evidence_survives_journal_failure(client, suite, monkeypatch, complete):
    from neural_weight_lab import evaluation_suites

    def failed_measurement(*_args, **_kwargs):
        raise RuntimeError("Injected baseline measurement failure")

    def failed_journal(*_args, **_kwargs):
        raise OSError("Injected full journal disk")

    if not complete:
        monkeypatch.setattr(evaluation_suites, "_run", failed_measurement)
    monkeypatch.setattr(client.app.state.lab, "record", failed_journal)
    job = run_job(client, "evaluation_suite", {"suite": suite, "bootstrap_samples": 100})
    assert job["status"] == ("succeeded" if complete else "failed"), job
    assert job["result"]["journal_status"] == "unconfirmed"
    assert job["result"]["experiment_id"] is None
    assert (job["result"]["aggregate"] is not None) is complete
    assert job["result"]["restoration"]["restored"] is True


def test_completed_single_dataset_evidence_is_preserved_when_journal_fails(client, suite, monkeypatch):
    def failed_journal(*_args, **_kwargs):
        raise OSError("Injected journal failure")

    monkeypatch.setattr(client.app.state.lab, "record", failed_journal)
    job = run_job(client, "benchmark", {"dataset": suite["tasks"][0]["dataset"], "max_new_tokens": 2,
        "stop": [], "bootstrap_samples": 100, "prompt_format": {"mode": "raw"}})
    assert job["status"] == "succeeded", job
    assert job["result"]["journal_status"] == "unconfirmed"
    assert job["result"]["current"]["examples"] and job["result"]["prompt_manifest"]


def test_completed_suite_survives_late_cancellation(client, suite, monkeypatch):
    from neural_weight_lab import evaluation_suites
    real_compare = evaluation_suites.compare_suite
    lab = client.app.state.lab

    def cancel_after_measurement(*args, **kwargs):
        result = real_compare(*args, **kwargs)
        lab.jobs.cancel(next(job["id"] for job in lab.jobs.list() if job["kind"] == "evaluation_suite"))
        return result

    monkeypatch.setattr(evaluation_suites, "compare_suite", cancel_after_measurement)
    job = run_job(client, "evaluation_suite", {"suite": suite, "bootstrap_samples": 100})
    assert job["status"] == "succeeded" and job["cancel_requested"] is True
    assert job["result"]["status"] == "completed" and job["result"]["experiment_id"]


def test_cli_suite_validation_and_execution_emit_real_reports(models, suite, tmp_path, monkeypatch, capsys):
    source, output = tmp_path / "suite.json", tmp_path / "report.json"
    source.write_text(json.dumps(suite), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["nwl", "validate-suite", str(source)])
    main()
    validated = json.loads(capsys.readouterr().out)
    assert validated["counts"]["tasks"] == 2
    monkeypatch.setattr(sys, "argv", ["nwl", "evaluate-suite", "--model", str(models / "tiny-demo"),
        "--suite", str(source), "--output", str(output), "--bootstrap-samples", "100", "--device", "cpu"])
    main()
    assert str(output.resolve()) in capsys.readouterr().out
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "completed" and report["aggregate"]["tasks"] == 2
    assert report["weight_patch"]["edits"] == []


def test_cli_unsupported_chat_mode_has_actionable_error_without_publishing_a_report(models, suite, tmp_path, monkeypatch, capsys):
    source, output = tmp_path / "answers.json", tmp_path / "report.json"
    source.write_text(json.dumps(suite["tasks"][0]["dataset"]), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["nwl", "evaluate", "--model", str(models / "tiny-demo"),
        "--dataset", str(source), "--prompt-format", "chat", "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "character demo uses raw prompts" in message and "Traceback" not in message
    assert not output.exists()


@pytest.mark.parametrize("complete", [True, False])
def test_cli_keeps_measured_evidence_if_output_write_fails(models, suite, tmp_path, monkeypatch, capsys, complete):
    from neural_weight_lab import cli_research, evaluation_suites
    source = tmp_path / "suite.json"
    source.write_text(json.dumps(suite), encoding="utf-8")

    def failed_write(*_args, **_kwargs):
        raise OSError("Injected report disk failure")

    def failed_measurement(*_args, **_kwargs):
        raise RuntimeError("Injected model failure")

    monkeypatch.setattr(cli_research, "_write_json", failed_write)
    if not complete:
        monkeypatch.setattr(evaluation_suites, "_run", failed_measurement)
    monkeypatch.setattr(sys, "argv", ["nwl", "evaluate-suite", "--model", str(models / "tiny-demo"),
        "--suite", str(source), "--output", str(tmp_path / "report.json"), "--bootstrap-samples", "100"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    result = json.loads(capsys.readouterr().err)
    assert result["report_status"] == "unconfirmed"
    evidence = result if complete else result["partial_result"]
    assert evidence["status"] == ("completed" if complete else "failed")
    assert evidence["restoration"]["restored"] is True


def test_progress_is_bounded_and_cooperative_cancellation_still_unwinds():
    jobs = ResearchJobs()
    started, finish, restored = threading.Event(), threading.Event(), threading.Event()

    def runner(cancel):
        cancel.report_progress({"phase": "baseline", "task_id": "second", "completed_tasks": 1, "total_tasks": 2})
        with pytest.raises(ValueError, match="bounded research progress"):
            cancel.report_progress({"phase": "baseline", "task_id": "second", "completed_tasks": 1,
                                    "total_tasks": 2, "input": "must not enter job polling"})
        started.set()
        try:
            assert finish.wait(5)
            cancel()
        finally:
            restored.set()

    try:
        job = jobs.submit("evaluation_suite", "a" * 32, 0, runner)
        assert started.wait(5)
        snapshot = jobs.get(job["id"])
        assert snapshot["progress"]["completed_tasks"] == 1
        snapshot["progress"]["completed_tasks"] = 99
        assert jobs.get(job["id"])["progress"]["completed_tasks"] == 1
        jobs.cancel(job["id"])
        assert jobs.get(job["id"])["status"] == "running"
        finish.set()
        assert restored.wait(5)
    finally:
        finish.set()
        jobs.close()
    assert jobs.get(job["id"])["status"] == "cancelled"
