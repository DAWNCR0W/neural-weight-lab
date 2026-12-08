"""Real v0.3 HTTP and CLI flows, measured proposals and external-artifact scope."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

from neural_weight_lab.app import create_app
from neural_weight_lab.cli import main
from neural_weight_lab.runtime import create_demo

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("v03-models")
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


def run_job(client, kind, payload, *, status="succeeded"):
    state = client.get("/api/state").json()
    response = client.post("/api/jobs", json={"kind": kind, "payload": payload,
        "session_id": state["session_id"], "revision": state["model"]["revision"]})
    assert response.status_code == 202, response.text
    identifier = response.json()["id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{identifier}").json()
        if job["status"] not in {"queued", "running"}:
            assert job["status"] == status, job
            return job["result"] if status == "succeeded" else job
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for research job")


def external_fixture(path):
    path.mkdir()
    rng = np.random.default_rng(81)
    config = {"architecture": "standard", "dtype": "float32", "d_in": 48, "d_sae": 6,
              "normalize_activations": "none", "apply_b_dec_to_input": True,
              "activation_fn_str": "relu", "activation_fn_kwargs": {},
              "model_name": "authored-test-fixture", "hook_name": "mlp"}
    (path / "cfg.json").write_text(json.dumps(config), encoding="utf-8")
    save_file({"W_enc": rng.normal(0, 0.02, (48, 6)).astype("float32"),
               "W_dec": rng.normal(0, 0.02, (6, 48)).astype("float32"),
               "b_enc": np.ones(6, dtype="float32"), "b_dec": np.zeros(48, dtype="float32")},
              str(path / "sae_weights.safetensors"))


def test_multiple_choice_http_compares_real_weights_and_preserves_current_patch(client):
    dataset = fixture("multiple-choice-demo.json")
    valid = client.post("/api/datasets/validate-choices", json={"dataset": dataset})
    assert valid.status_code == 200, valid.text
    view = client.get("/api/tensor", params={"name": "head.weight"}).json()
    changed = client.post("/api/edit", json={"tensor": "head.weight", "indices": [0, 0],
        "value": view["values"][0][0] + 0.5, "revision": 0})
    assert changed.status_code == 200
    before = client.get("/api/patch").json()["edits"]
    result = run_job(client, "multiple_choice", {"dataset": dataset, "bootstrap_samples": 100})
    assert result["baseline"]["aggregate"]["examples"] == 3
    assert result["current"]["aggregate"]["examples"] == 3
    assert len(result["current"]["examples"][0]["scores"]["sum"]) == 3
    assert result["experiment_id"]
    assert client.get("/api/patch").json()["edits"] == before
    assert client.get("/api/state").json()["model"]["revision"] == 1


def test_campaign_records_audit_reuse_and_applies_once_with_stale_rejection(client):
    plan = fixture("edit-campaign-demo.json")
    assert client.post("/api/campaigns/validate", json={"plan": plan}).status_code == 200
    first = run_job(client, "campaign", {"plan": plan})
    assert first["accepted"] and first["accepted_steps"] == 2
    assert first["saved_audit_reuse"]["overlapping_experiment_ids"] == []
    second = run_job(client, "campaign", {"plan": plan})
    assert second["accepted"]
    assert second["saved_audit_reuse"]["overlapping_experiment_ids"] == [first["experiment_id"]]
    assert any("previous saved campaign" in value for value in second["warnings"])
    assert client.get("/api/patch").json()["edits"] == []
    applied = client.post("/api/proposals/apply", json={"experiment_id": second["experiment_id"]})
    assert applied.status_code == 200, applied.text
    assert applied.json()["model"]["revision"] == 1
    assert len(client.get("/api/patch").json()["edits"]) == len(second["changes"])
    assert client.post("/api/proposals/apply", json={"experiment_id": first["experiment_id"]}).status_code == 400
    assert client.post("/api/undo", json={}).status_code == 200
    assert client.get("/api/patch").json()["edits"] == []


def test_rejected_campaign_cannot_be_applied(client):
    plan = fixture("edit-campaign-demo.json")
    for step in plan["steps"]:
        step["min_target_gain"] = 100
    result = run_job(client, "campaign", {"plan": plan})
    assert result["accepted"] is False and result["changes"] == []
    assert client.post("/api/proposals/apply", json={"experiment_id": result["experiment_id"]}).status_code == 400
    assert client.get("/api/state").json()["model"]["revision"] == 0


def test_external_sae_http_keeps_unknown_overlap_and_serves_original_config(client):
    lab = client.app.state.lab
    path = lab.models_dir / f"external-{lab.session_id}"
    external_fixture(path)
    payload = {"source_path": path.name, "module": "mlp", "source_url": "https://example.org/authored-test-fixture",
               "source_revision": "1" * 40, "license_id": "LicenseRef-TestFixture", "probe_prompt": "hello"}
    imported = run_job(client, "sae_import", payload)
    identifier = imported["artifact_id"]
    assert imported["manifest"]["origin"] == "external"
    downloaded = client.get(f"/api/sae/{identifier}/source_cfg.json")
    assert downloaded.status_code == 200 and downloaded.content == (path / "cfg.json").read_bytes()
    measured = run_job(client, "sae_evaluate", {"artifact_id": identifier,
        "examples": [{"prompt": "hello", "target": "b"}], "feature_index": 0, "feature_scale": 1})
    assert measured["is_sae_holdout"] is None
    assert measured["training_overlap_indices"] is None
    assert measured["behavior"]["mean_feature_score_change"] == 0
    assert client.get("/api/patch").json()["edits"] == []
    payload["source_path"] = "../outside"
    rejected = run_job(client, "sae_import", payload, status="failed")
    assert "outside" in rejected["error"].lower()


@pytest.mark.parametrize("command,filename", [
    ("validate-choices", "multiple-choice-demo.json"), ("validate-campaign", "edit-campaign-demo.json"),
])
def test_new_validation_clis_emit_real_canonical_identity(monkeypatch, capsys, command, filename):
    monkeypatch.setattr(sys, "argv", ["nwl", command, str(ROOT / "examples" / filename)])
    main()
    report = json.loads(capsys.readouterr().out)
    assert len(report.get("dataset_sha256", report.get("plan_sha256"))) == 64


def test_multiple_choice_cli_writes_new_report_without_overwriting(monkeypatch, capsys, models, tmp_path):
    output = tmp_path / "measured.json"
    args = ["nwl", "evaluate-choices", "--model", str(models / "tiny-demo"), "--dataset",
            str(ROOT / "examples/multiple-choice-demo.json"), "--bootstrap-samples", "100", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["current"]["aggregate"]["examples"] == 3
    assert report["weight_patch"]["edits"] == []
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert hashlib.sha256(output.read_bytes()).hexdigest() == digest
