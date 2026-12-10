"""Real queued protocols, identity binding and public HTTP boundaries."""
import json
import os
import threading
import time

import pytest
from fastapi.testclient import TestClient

from neural_weight_lab.app import create_app
from neural_weight_lab.runtime import create_demo


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("research-models")
    create_demo(root / "tiny-demo")
    return root


@pytest.fixture
def client(models, tmp_path):
    app = create_app(models, tmp_path / "work", preload_demo=True, allowed_hosts=["testserver"])
    with TestClient(app) as c:
        c.headers["X-NWL-Token"] = c.get("/api/state").json()["token"]
        yield c


def submit(client, kind, payload, **overrides):
    state = client.get("/api/state").json()
    data = {"kind": kind, "payload": payload, "session_id": state["session_id"], "revision": state["model"]["revision"], **overrides}
    response = client.post("/api/jobs", json=data)
    assert response.status_code == 202, response.text
    return response.json()


def completed(client, identifier):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        result = client.get(f"/api/jobs/{identifier}").json()
        if result["status"] not in {"queued", "running"}:
            assert result["status"] == "succeeded", result
            return result["result"]
        time.sleep(0.01)
    raise AssertionError("Job timeout")


def example(prompt="hello", target=" world"):
    return {"prompt": prompt, "target": target}


def test_benchmark_queue_persists_exact_model_evidence(client):
    data = [{**example(), "id": "a", "split": "holdout"},
            {**example("good", " morning"), "id": "b", "split": "holdout"}]
    validated = client.post("/api/datasets/validate", json={"dataset": data})
    assert validated.status_code == 200, validated.text
    job = submit(client, "benchmark", {"dataset": data, "max_new_tokens": 8, "bootstrap_samples": 100})
    result = completed(client, job["id"])
    assert result["baseline"]["aggregate"] == result["current"]["aggregate"]
    assert result["difference"]["aggregate"]["exact_match"] == 0
    records = client.get("/api/experiments").json()["experiments"]
    assert records[0]["id"] == result["experiment_id"]
    assert records[0]["kind"] == "benchmark"
    snapshot = client.get("/api/snapshots/" + records[0]["weight_snapshot_sha256"])
    assert snapshot.status_code == 200
    assert client.get("/api/patch").json()["edits"] == []


@pytest.mark.parametrize("error_type,status", [(RuntimeError, "failed"), (KeyboardInterrupt, "cancelled")])
def test_benchmark_failure_journals_completed_baseline_and_partial_current_answers(client, monkeypatch, error_type, status):
    runtime = client.app.state.lab.runtime
    original, calls = runtime._score, 0

    def fail_later(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise error_type("current pass interrupted after one observed answer")
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "_score", fail_later)
    data = [{**example(), "id": "a", "split": "holdout"},
            {**example("good", " morning"), "id": "b", "split": "holdout"}]
    started = submit(client, "benchmark", {"dataset": data, "max_new_tokens": 2, "bootstrap_samples": 100})
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{started['id']}").json()
        if job["status"] not in {"queued", "running"}:
            break
        time.sleep(0.01)
    else:
        raise AssertionError("Interrupted benchmark did not finish")
    assert job["status"] == status and calls == 4
    report = job["result"]
    assert report["status"] == status and report["aggregate"] is None and "difference" not in report
    assert len(report["baseline"]["examples"]) == 2 and len(report["current"]["examples"]) == 1
    assert report["current"]["aggregate"] is None and report["restoration"]["baseline_coordinates"]["restored"]
    assert report["source_dataset_sha256"] and report["prompt_manifest"]
    assert report["journal_status"] == "recorded"
    records = client.get("/api/experiments").json()["experiments"]
    retained = next(item for item in records if item["id"] == report["experiment_id"])
    assert retained["result"]["status"] == status
    assert retained["result"]["baseline"]["examples"] == report["baseline"]["examples"]
    assert retained["result"]["aggregate"] is None
    assert client.get("/api/state").json()["model"]["revision"] == 0
    assert client.get("/api/patch").json()["edits"] == []


def test_new_interventions_are_real_and_restore_model(client):
    modules = client.get("/api/modules").json()["modules"]
    assert any(row["name"] == "head" for row in modules)
    resource = client.get("/api/resources")
    assert resource.status_code == 200 and resource.json()["estimated_parameter_bytes"] > 0
    payload = {"clean_prompt": "hello", "corrupted_prompt": "jello", "target": " ", "module": "head"}
    patch = completed(client, submit(client, "activation_patch", payload)["id"])
    assert patch["patched_score"] == pytest.approx(patch["clean_score"], abs=1e-6)
    payload = {"examples": [example("hello", " blue")], "tensor": "head.weight", "coordinates": [{"indices": [1, 0], "direction": 1}]}
    result = completed(client, submit(client, "directional", payload)["id"])
    assert result["uses_backpropagation"] is False
    assert client.get("/api/state").json()["model"]["revision"] == 0
    assert client.get("/api/patch").json()["edits"] == []


def test_queued_identity_validation_and_bad_nested_payload(client):
    state = client.get("/api/state").json()
    payload = {"kind": "directional", "payload": {"bad": 1}, "session_id": state["session_id"], "revision": 0}
    assert client.post("/api/jobs", json=payload).status_code == 422
    payload.update(kind="benchmark", payload={"dataset": []}, revision=1)
    assert client.post("/api/jobs", json=payload).status_code == 409
    payload["revision"] = 0
    assert client.post("/api/jobs", json=payload, headers={"X-NWL-Token": "invalid"}).status_code == 403
    assert client.post("/api/jobs/invalid/cancel", json={}, headers={"Origin": "https://example.com"}).status_code == 403
    assert client.get("/api/jobs/nonexistent").status_code == 404


def test_cancel_endpoint_remains_responsive_and_model_mutations_are_rejected(client):
    lab = client.app.state.lab
    started, release = threading.Event(), threading.Event()
    cleaned = []

    def runner(check):
        with lab.lock:
            started.set()
            try:
                assert release.wait(5)
                check()
            finally:
                cleaned.append(True)

    job = lab.jobs.submit("blocked", lab.session_id, 0, runner)
    assert started.wait(2)
    try:
        assert client.post("/api/undo", json={}).status_code == 409
        assert client.post("/api/open", json={"path": "tiny-demo"}).status_code == 409
        assert client.get("/api/state").status_code == 409
        assert client.get("/api/experiments").status_code == 200
        assert client.get("/api/experiments/export").status_code == 200
        # A newly opened page has no cached token and must still be able to cancel.
        del client.headers["X-NWL-Token"]
        session = client.get("/api/session")
        assert session.status_code == 200
        assert session.headers["cache-control"] == "no-store"
        assert session.json()["session_id"] == lab.session_id
        assert client.get("/api/session", headers={"Origin": "https://example.com"}).status_code == 403
        client.headers["X-NWL-Token"] = session.json()["token"]
        cancelled = client.post(f"/api/jobs/{job['id']}/cancel", json={})
        assert cancelled.status_code == 200 and cancelled.json()["cancel_requested"]
        assert not cleaned
    finally:
        release.set()
    deadline = time.monotonic() + 3
    while lab.jobs.busy and time.monotonic() < deadline:
        time.sleep(0.005)
    assert lab.jobs.get(job["id"])["status"] == "cancelled"
    assert cleaned == [True]


def test_jobs_poll_keeps_running_snapshot_busy_when_worker_finishes(client, monkeypatch):
    lab = client.app.state.lab
    started, release = threading.Event(), threading.Event()

    def runner(check):
        with lab.lock:
            started.set()
            assert release.wait(5)
            check()
            return {"finished": True}

    job = lab.jobs.submit("snapshot-race", lab.session_id, 0, runner)
    original_list = lab.jobs.list

    def snapshot_then_complete():
        snapshot = original_list()
        assert snapshot[0]["status"] == "running"
        # Complete the real worker after the response's job snapshot is taken,
        # but before the endpoint decides whether the client should poll again.
        release.set()
        deadline = time.monotonic() + 3
        while lab.jobs.get(job["id"])["status"] == "running" and time.monotonic() < deadline:
            time.sleep(0.001)
        assert lab.jobs.get(job["id"])["status"] == "succeeded"
        return snapshot

    try:
        assert started.wait(2)
        monkeypatch.setattr(lab.jobs, "list", snapshot_then_complete)
        response = client.get("/api/jobs")
        assert response.status_code == 200
        poll = response.json()
        assert poll["jobs"][0]["status"] == "running"
        assert poll["busy"] is True, "A running snapshot must request another poll so completion is displayed."
        monkeypatch.setattr(lab.jobs, "list", original_list)
        next_poll = client.get("/api/jobs").json()
        assert next_poll["jobs"][0]["status"] == "succeeded"
        assert next_poll["busy"] is False
        assert client.get(f"/api/jobs/{job['id']}").json()["result"] == {"finished": True}
    finally:
        release.set()


def test_sae_job_saves_and_reloads_bound_artifact(client):
    payload = {"module": "mlp", "train_examples": [example(), example("good", " morning")],
               "holdout_examples": [example("the sky is", " blue"), example("welcome", " friend")],
               "n_features": 8, "steps": 3}
    result = completed(client, submit(client, "sae_train", payload)["id"])
    identifier = result["artifact_id"]
    assert len(client.get("/api/sae").json()["artifacts"]) == 1
    for filename in ("nwl_sae.json", "sae.safetensors"):
        assert client.get(f"/api/sae/{identifier}/{filename}").status_code == 200
    assert client.get(f"/api/sae/{identifier}/other.txt").status_code == 422
    evaluation = completed(client, submit(client, "sae_evaluate", {"artifact_id": identifier,
        "examples": payload["holdout_examples"], "feature_index": 0, "feature_scale": 1})["id"])
    assert evaluation["behavior"]["mean_feature_score_change"] == 0
    assert len(evaluation["behavior"]["examples"]) == 2


def test_rejected_guarded_proposal_cannot_be_applied(client):
    payload = {"target_examples": [example("hello", " blue")], "preserve_examples": [example("good", " morning")],
               "holdout_examples": [example("the sky is", " blue")], "tensor": "head.weight",
               "max_parameters": 16, "min_target_gain": 50, "max_backtracks": 0}
    result = completed(client, submit(client, "guarded_optimize", payload)["id"])
    assert result["accepted"] is False
    response = client.post("/api/proposals/apply", json={"experiment_id": result["experiment_id"]})
    assert response.status_code == 400 and "cannot be applied" in response.text


def test_narrow_certificate_is_scoped_and_recorded(client):
    result = completed(client, submit(client, "certificate", {"prompt": "hello", "coordinates": [[0, 0]], "epsilon": 0})["id"])
    assert result["status"] == "certified"
    assert result["scope"] == "exact_real_affine_top1_with_frozen_activation"
    assert result["tensor"] == "head.weight"
    assert len(result["assumptions"]) >= 4
    assert result["experiment_id"]


def test_applied_proposal_reports_committed_state_when_journal_write_fails(client, monkeypatch):
    lab = client.app.state.lab
    response = client.post("/api/optimize", json={
        "target_examples": [example("hello", " blue")],
        "preserve_examples": [example("good", " morning")],
        "tensor": "head.weight", "step_size": 0.01, "max_parameters": 64,
    })
    assert response.status_code == 200, response.text
    proposal = response.json()
    assert proposal["changes"]
    original_files = {path: path.read_bytes() for path in lab.models_dir.rglob("*.safetensors")}

    def fail_journal(*args, **kwargs):
        raise OSError("Simulated full journal disk")

    monkeypatch.setattr(lab, "record", fail_journal)
    applied = client.post("/api/proposals/apply", json={"experiment_id": proposal["experiment_id"]})
    assert applied.status_code == 200, applied.text
    outcome = applied.json()
    assert outcome["committed"] is True
    assert outcome["journal_status"] == "unconfirmed" and outcome["journal_warning"]
    assert outcome["model"]["revision"] == 1
    patch = client.get("/api/patch").json()
    assert patch["edits"]
    retried = client.post("/api/proposals/apply", json={"experiment_id": proposal["experiment_id"]})
    assert retried.status_code == 400
    assert client.get("/api/state").json()["model"]["revision"] == 1
    assert client.get("/api/patch").json()["edits"] == patch["edits"]
    assert {path: path.read_bytes() for path in original_files} == original_files


def test_sae_artifact_listing_keeps_newest_manifests_not_largest_random_ids(client):
    root = client.app.state.lab.sae_dir
    for index in range(130):
        directory = root / f"{index:032x}"
        directory.mkdir()
        manifest = directory / "nwl_sae.json"
        manifest.write_text(json.dumps({"fixture": index}), encoding="utf-8")
        timestamp = 1_700_000_000 - index
        os.utime(manifest, (timestamp, timestamp))
    result = client.get("/api/sae")
    assert result.status_code == 200
    artifacts = result.json()["artifacts"]
    assert len(artifacts) == 128
    assert [row["id"] for row in artifacts] == [f"{index:032x}" for index in range(128)]
