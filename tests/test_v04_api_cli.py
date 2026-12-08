"""Real v0.4 integration, incomplete evidence and observed-holdout provenance."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

from neural_weight_lab.app import create_app
from neural_weight_lab.cli import main
from neural_weight_lab.jobs import JobCancelled
from neural_weight_lab.runtime import create_demo

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("v04-integration-models")
    create_demo(root / "tiny-demo")
    return root


@pytest.fixture
def client(models, tmp_path):
    app = create_app(models, tmp_path / "work", preload_demo=True, allowed_hosts=["testserver"])
    with TestClient(app) as client:
        client.headers["X-NWL-Token"] = client.get("/api/session").json()["token"]
        yield client


def fixture(name):
    return json.loads((ROOT / "examples" / name).read_text(encoding="utf-8"))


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
    raise AssertionError("Research job timed out")


def external_artifact(client):
    lab = client.app.state.lab
    path = lab.models_dir / ("semantic-source-" + lab.session_id)
    path.mkdir()
    config = {"architecture": "standard", "dtype": "float32", "d_in": 48, "d_sae": 6,
              "normalize_activations": "none", "apply_b_dec_to_input": True,
              "activation_fn_str": "relu", "activation_fn_kwargs": {},
              "model_name": "authored-integration-fixture", "hook_name": "mlp"}
    (path / "cfg.json").write_text(json.dumps(config), encoding="utf-8")
    rng = np.random.default_rng(81)
    save_file({"W_enc": rng.normal(0, 0.02, (48, 6)).astype("float32"),
               "W_dec": rng.normal(0, 0.02, (6, 48)).astype("float32"),
               "b_enc": np.ones(6, dtype="float32"), "b_dec": np.zeros(48, dtype="float32")},
              str(path / "sae_weights.safetensors"))
    imported = run_job(client, "sae_import", {"source_path": path.name, "module": "mlp",
        "source_url": "https://example.org/authored-integration-fixture", "source_revision": "1" * 40,
        "license_id": "LicenseRef-TestFixture", "probe_prompt": "hello"})
    assert imported["status"] == "succeeded", imported
    return imported["result"]["artifact_id"]


def test_replication_http_retains_all_cells_and_audit_observation_across_records(client):
    plan = fixture("replication-demo.json")
    response = client.post("/api/replications/validate", json={"plan": plan})
    assert response.status_code == 200, response.text
    original = client.get("/api/patch").json()["edits"]
    first = run_job(client, "replication", {"plan": plan})
    assert first["status"] == "succeeded", first
    result = first["result"]
    assert result["status"] == "completed" and result["aggregate"]["cells"] == 2
    assert result["aggregate"]["unique_evaluation_examples"] == 2
    assert result["winner_selected"] is False and result["applied"] is False
    assert "committed" not in result
    assert all(cell["campaign_result"]["saved_audit_reuse"]["records_checked"] == 0 for cell in result["cells"])
    # Observed audits in a replication must count in later standalone campaigns.
    campaign = run_job(client, "campaign", {"plan": fixture("edit-campaign-demo.json")})
    assert campaign["status"] == "succeeded", campaign
    reuse = campaign["result"]["saved_audit_reuse"]
    assert reuse["overlapping_experiment_ids"] == [result["experiment_id"]]
    assert reuse["records_checked"] == 1 and reuse["campaign_observations_checked"] == 2
    assert client.get("/api/patch").json()["edits"] == original
    assert client.get("/api/state").json()["model"]["revision"] == 0
    assert client.post("/api/proposals/apply", json={"experiment_id": result["experiment_id"]}).status_code == 400


@pytest.mark.parametrize("failure,status", [(RuntimeError("Injected measurement failure"), "failed"),
                                            (JobCancelled("Injected measurement cancellation"), "cancelled")])
def test_incomplete_replication_http_journals_restored_partial_report(client, monkeypatch, failure, status):
    from neural_weight_lab import replication
    original_measure = replication._measure
    calls = []

    def interrupt_measurement(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3:
            raise failure
        return original_measure(*args, **kwargs)

    monkeypatch.setattr(replication, "_measure", interrupt_measurement)
    job = run_job(client, "replication", {"plan": fixture("replication-demo.json")})
    assert job["status"] == status, job
    result = job["result"]
    assert result["aggregate"] is None and result["status"] == status
    assert [cell["status"] for cell in result["cells"]] == ["completed", status]
    assert result["restoration"]["selected_tensors_restored"] is True
    assert result["journal_status"] == "recorded" and result["experiment_id"]
    saved = client.get("/api/experiments").json()["experiments"][0]
    assert saved["id"] == result["experiment_id"] and saved["result"]["aggregate"] is None
    assert saved["result"]["cells"][0]["difference"]
    assert client.get("/api/patch").json()["edits"] == []
    assert client.get("/api/state").json()["model"]["revision"] == 0
    assert client.post("/api/proposals/apply", json={"experiment_id": result["experiment_id"]}).status_code == 400


def test_partial_replication_remains_in_failed_job_when_journal_write_fails(client, monkeypatch):
    from neural_weight_lab import replication

    def failed_measurement(*args, **kwargs):
        raise RuntimeError("Injected baseline measurement failure")

    def failed_journal(*args, **kwargs):
        raise OSError("Injected full journal disk")

    monkeypatch.setattr(replication, "_measure", failed_measurement)
    monkeypatch.setattr(client.app.state.lab, "record", failed_journal)
    job = run_job(client, "replication", {"plan": fixture("replication-demo.json")})
    assert job["status"] == "failed" and "baseline measurement" in job["error"]
    assert job["result"]["journal_status"] == "unconfirmed"
    assert job["result"]["aggregate"] is None
    assert all(cell["campaign_result"] for cell in job["result"]["cells"])
    assert client.get("/api/patch").json()["edits"] == []


@pytest.mark.parametrize("kind", ["replication", "semantic_validate"])
def test_completed_measurement_survives_journal_failure_without_inviting_repeat(client, monkeypatch, kind):
    if kind == "replication":
        payload = {"plan": fixture("replication-demo.json")}
    else:
        payload = {"artifact_id": external_artifact(client), "examples": fixture("semantic-validation-demo.json"),
                   "feature_index": 0, "hypothesis": "A declared greeting hypothesis", "permutation_samples": 100}

    def failed_journal(*args, **kwargs):
        raise OSError("Injected journal failure after complete measurement")

    monkeypatch.setattr(client.app.state.lab, "record", failed_journal)
    job = run_job(client, kind, payload)
    assert job["status"] == "succeeded", job
    assert job["result"]["status"] == "completed"
    assert job["result"]["journal_status"] == "unconfirmed" and job["result"]["experiment_id"] is None
    assert "committed" not in job["result"]
    assert "does not create fresh evidence" in job["result"]["journal_warning"]
    assert client.get("/api/patch").json()["edits"] == []


def test_completed_replication_evidence_survives_late_cancellation(client, monkeypatch):
    from neural_weight_lab import replication
    real_run = replication.run_replication
    lab = client.app.state.lab

    def completed_then_cancelled(*args, **kwargs):
        result = real_run(*args, **kwargs)
        identifier = next(job["id"] for job in lab.jobs.list() if job["kind"] == "replication")
        lab.jobs.cancel(identifier)
        return result

    monkeypatch.setattr(replication, "run_replication", completed_then_cancelled)
    job = run_job(client, "replication", {"plan": fixture("replication-demo.json")})
    assert job["status"] == "succeeded" and job["cancel_requested"] is True
    assert job["result"]["status"] == "completed" and job["result"]["experiment_id"]
    assert job["result"]["aggregate"]["cells"] == 2


def test_semantic_http_keeps_hypothesis_scope_and_detects_observed_holdout_reuse(client):
    identifier = external_artifact(client)
    payload = {"artifact_id": identifier, "examples": fixture("semantic-validation-demo.json"),
               "feature_index": 0, "hypothesis": "A declared greeting hypothesis", "permutation_samples": 100}
    first = run_job(client, "semantic_validate", payload)
    assert first["status"] == "succeeded", first
    result = first["result"]
    assert result["semantic_status"] == "unverified_hypothesis" and result["is_sae_holdout"] is None
    assert result["holdout"]["samples"] == 4 and result["interventions"]["sham"]["mean_target_score_change"] == 0
    assert result["saved_holdout_reuse"]["overlapping_experiment_ids"] == []
    # Moving observed holdout prompts into discovery is also reported.
    changed = copy.deepcopy(payload)
    for row in changed["examples"]:
        row["split"] = "discovery" if row["split"] == "holdout" else "holdout"
    second = run_job(client, "semantic_validate", changed)
    assert second["status"] == "succeeded", second
    reuse = second["result"]["saved_holdout_reuse"]
    assert reuse["overlapping_experiment_ids"] == [result["experiment_id"]]
    assert reuse["token_compatible_evaluated_records_checked"] == 1
    overlap = reuse["evaluated_holdout_overlaps"][0]["current_splits"]
    assert len(overlap["discovery"]["prompt_token_sha256"]) == 4
    assert overlap["holdout"]["normalized_prompt_sha256"] == []
    assert client.get("/api/patch").json()["edits"] == []


def test_semantic_reuse_never_compares_bare_token_hashes_across_unknown_runtime_metadata(client):
    from neural_weight_lab.research_api import _saved_semantic_reuse
    identifier = external_artifact(client)
    job = run_job(client, "semantic_validate", {"artifact_id": identifier,
        "examples": fixture("semantic-validation-demo.json"), "feature_index": 0,
        "hypothesis": "A declared greeting hypothesis", "permutation_samples": 100})
    assert job["status"] == "succeeded", job
    current = job["result"]
    previous = copy.deepcopy(current)
    previous.pop("runtime_provenance")
    previous["holdout"]["normalized_prompt_fingerprint_scheme"] = "unknown"
    report = _saved_semantic_reuse(current, [{"id": "unknown-runtime", "kind": "semantic_validate", "result": previous}])
    assert report["evaluated_records_checked"] == 1
    assert report["overlapping_experiment_ids"] == []
    assert report["token_compatible_evaluated_records_checked"] == 0


def test_replication_cli_reports_complete_and_failed_runs_without_overwrite(models, tmp_path, monkeypatch, capsys):
    from neural_weight_lab import replication
    plan = ROOT / "examples/replication-demo.json"
    monkeypatch.setattr(sys, "argv", ["nwl", "validate-replication", str(plan)])
    main()
    assert len(json.loads(capsys.readouterr().out)["plan_sha256"]) == 64
    output = tmp_path / "complete.json"
    arguments = ["nwl", "replicate", "--model", str(models / "tiny-demo"), "--plan", str(plan), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", arguments)
    main()
    assert json.loads(output.read_text())["status"] == "completed"
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 2 and "already exists" in capsys.readouterr().err
    assert hashlib.sha256(output.read_bytes()).hexdigest() == digest

    def failed_measurement(*args, **kwargs):
        raise RuntimeError("Injected evaluation failure")

    monkeypatch.setattr(replication, "_measure", failed_measurement)
    output = tmp_path / "incomplete.json"
    monkeypatch.setattr(sys, "argv", arguments[:-1] + [str(output)])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 1
    report = json.loads(output.read_text())
    assert report["status"] == "failed" and report["aggregate"] is None
    assert report["restoration"]["selected_tensors_restored"] is True
    assert "no aggregate" in capsys.readouterr().err


def test_semantic_cli_uses_the_same_authored_examples_and_real_artifact(client, tmp_path, monkeypatch, capsys):
    identifier = external_artifact(client)
    lab = client.app.state.lab
    output = tmp_path / "semantic.json"
    monkeypatch.setattr(sys, "argv", ["nwl", "validate-semantics", "--model", str(lab.models_dir / "tiny-demo"),
        "--sae", str(lab.sae_dir / identifier), "--examples", str(ROOT / "examples/semantic-validation-demo.json"),
        "--feature-index", "0", "--hypothesis", "A declared greeting hypothesis", "--permutation-samples", "100",
        "--output", str(output)])
    main()
    result = json.loads(output.read_text())
    assert result["semantic_status"] == "unverified_hypothesis"
    assert result["holdout"]["samples"] == 4 and result["weight_patch"]["edits"] == []
    capsys.readouterr()


def test_completed_replication_cli_returns_measured_evidence_when_report_write_fails(models, tmp_path, monkeypatch, capsys):
    from neural_weight_lab import cli_research

    def failed_write(*args, **kwargs):
        raise OSError("Injected report publication failure")

    monkeypatch.setattr(cli_research, "_write_json", failed_write)
    monkeypatch.setattr(sys, "argv", ["nwl", "replicate", "--model", str(models / "tiny-demo"),
        "--plan", str(ROOT / "examples/replication-demo.json"), "--output", str(tmp_path / "report.json")])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 1
    report = json.loads(capsys.readouterr().err)
    assert report["status"] == "completed" and report["aggregate"]["cells"] == 2
    assert report["report_status"] == "unconfirmed" and "fresh held-out" in report["report_warning"]
    assert report["weight_patch"]["edits"] == []


def test_embedded_research_examples_match_the_distributed_protocol_files():
    source = (ROOT / "neural_weight_lab/static/research-examples.js").read_text(encoding="utf-8")
    payload = json.loads(source.split("window.NWLExamples = ", 1)[1].rstrip().removesuffix(";"))
    for key, filename in [("replication", "replication-demo.json"), ("semantic", "semantic-validation-demo.json"),
                          ("campaign", "edit-campaign-demo.json"), ("multipleChoice", "multiple-choice-demo.json")]:
        assert payload[key] == fixture(filename)
