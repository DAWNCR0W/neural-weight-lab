"""Exercise saved exact evidence through the user-facing job and read routes."""
from __future__ import annotations

import hashlib
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from neural_weight_lab.app import create_app
from neural_weight_lab.exact_head import HeadEvaluator
from neural_weight_lab.runtime import DEMO_FORMAT, _tiny_model

torch = pytest.importorskip("torch")

EXAMPLES = [
    {"group": "greeting", "prompt": "a", "target": "b"},
    {"group": "control", "prompt": "b", "target": "a"},
]
COORD = {"tensor": "head.weight", "indices": [4, 0]}
ADDRESS = {"tensor": COORD["tensor"], "indices": "4,0"}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.delenv("NWL_MAX_RUNTIME_PARAMETERS", raising=False)
    monkeypatch.delenv("NWL_MEMORY_BUDGET_MB", raising=False)
    models = tmp_path / "models"
    checkpoint = models / "tiny"
    checkpoint.mkdir(parents=True)
    config = {
        "format": DEMO_FORMAT, "name": "Exact API test", "context_length": 2,
        "vocabulary": ["<pad>", "<bos>", "<unk>", "<eos>", "a", "b"],
        "embedding_dim": 2, "hidden_dim": 2,
    }
    (checkpoint / "nwl_model.json").write_text(json.dumps(config), encoding="utf-8")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7231)
        model = _tiny_model(config)
        save_file(model.state_dict(), checkpoint / "model.safetensors")

    def make_app():
        return create_app(models, tmp_path / "workspace", open_model="tiny", allowed_hosts=["testserver"])

    return make_app, checkpoint / "model.safetensors"


def _get(client, path, **params):
    response = client.get(path, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _context(client):
    current = _get(client, "/api/state")
    client.headers["X-NWL-Token"] = current["token"]
    return {"session_id": current["session_id"], "revision": current["model"]["revision"]}


def _submit(client, payload, kind="atlas_exact"):
    response = client.post("/api/jobs", json={"kind": kind, "payload": payload, **_context(client)})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def _wait(client, identifier, status="succeeded"):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        result = _get(client, f"/api/jobs/{identifier}")
        if result["status"] not in {"queued", "running"}:
            assert result["status"] == status, result["error"]
            return result
        time.sleep(0.015)
    pytest.fail(f"Job {identifier} did not finish before the deadline")


def test_exact_jobs_pause_and_keep_prior_evidence_across_app_restart(workspace, monkeypatch):
    factory, model_file = workspace
    model_hash = hashlib.sha256(model_file.read_bytes()).digest()
    evaluate = HeadEvaluator.evaluate
    entered, release = threading.Event(), threading.Event()
    calls = []

    def pause_second(self, tensor, start, stop):
        calls.append((tensor, start, stop))
        if len(calls) == 2:
            entered.set()
            if not release.wait(timeout=10):
                pytest.fail("Waited for the cancellation request to arrive")
            self.runtime._cancel(self.cancel_check)
        return evaluate(self, tensor, start, stop)

    monkeypatch.setattr(HeadEvaluator, "evaluate", pause_second)
    plan = {"name": "Durable exact evidence", "examples": EXAMPLES, "verify_every": 1,
            "priority": [COORD], "only_priority": True}
    with TestClient(factory()) as client:
        assert _get(client, "/api/exact")["scans"] == []
        job_id = _submit(client, plan)
        try:
            assert entered.wait(timeout=10), _get(client, f"/api/jobs/{job_id}")
            live = _get(client, f"/api/jobs/{job_id}")
            assert live["status"] == "running"
            assert live["progress"]["phase"] == "scanning"
            assert live["progress"]["completed_tasks"] > 0
            # A second tab can reconnect or inspect durable evidence, never temporary weights.
            fresh = _get(client, "/api/state")
            assert fresh["exact_running"] and fresh["session_id"] == live["session_id"]
            saved, = _get(client, "/api/exact")["scans"]
            assert saved["completed"] == 1 and live["progress"]["task_id"] == saved["id"]
            inflight = _get(client, "/api/exact/" + saved["id"] + "/profile", **ADDRESS)
            assert [item["source"] for item in inflight["observations"]] == ["head", "pending"]
            cancelled = client.post(f"/api/jobs/{job_id}/cancel", json={})
            assert cancelled.status_code == 200, cancelled.text
        finally:
            release.set()
        _wait(client, job_id, status="cancelled")
        scan, = _get(client, "/api/exact")["scans"]
        scan_id = scan["id"]
        assert scan["completed"] == scan["checked"] == 1 and not scan["complete"]
        path = f"/api/exact/{scan_id}"
        known, waiting = _get(client, path + "/profile", **ADDRESS)["observations"]
        assert known["source"] == "head" and known["direct"] is not None
        assert waiting["source"] == "pending" and waiting["delta"] is None
        target = {"scan_id": scan_id, "targets": ["greeting"], "source": "checked"}
        found = _wait(client, _submit(client, target, "atlas_exact_search"))["result"]
        assert found["searched"] == 1 and found["hits"][0]["indices"] == COORD["indices"]
        assert found["hits"][0]["score"] == known["direct"]
        target["preserve"] = {"control": 10.0}
        no_result = _wait(client, _submit(client, target, "atlas_exact_search"))["result"]
        assert no_result["searched"] == 0 and no_result["hits"] == []

    with TestClient(factory()) as client:
        assert _get(client, "/api/jobs")["jobs"] == []
        context = _context(client)
        resumed = _wait(client, _submit(client, {
            "scan_id": scan_id, "priority": [COORD], "only_priority": True,
        }))["result"]
        assert resumed["id"] == scan_id and resumed["added"] == 1
        assert resumed["completed"] == resumed["checked"] == 2 and not resumed["complete"]
        current = _get(client, path + "/profile", **ADDRESS)["observations"]
        assert current[0] == known and current[1]["source"] == "head"
        found = _wait(client, _submit(client, target, "atlas_exact_search"))["result"]
        assert found["searched"] == 1
        assert found["hits"][0]["groups"][1]["control"]
        neutral = _get(client, path + "/profile", **ADDRESS, epsilon=100)["observations"]
        assert [r["direction"] for r in neutral] == ["neutral", "neutral"]
        detail = _get(client, path)
        assert detail["pending"] == detail["total"] - 2
        assert any(t["tensor"] == COORD["tensor"] for t in detail["tensors"])
        assert _context(client) == context

        edit = client.post("/api/edit", json={**context, **COORD, "value": 5.0})
        assert edit.status_code == 200, edit.text
        assert not _get(client, "/api/exact")["scans"]
        stale = client.get(path + "/profile", params=ADDRESS)
        assert stale.status_code in {404, 409}, stale.text
    assert len(calls) == 3
    assert hashlib.sha256(model_file.read_bytes()).digest() == model_hash


def test_exact_job_rejects_invalid_ranges_and_mixed_scan_options(workspace):
    factory, _ = workspace
    with TestClient(factory()) as client:
        context = _context(client)
        cases = [
            {"examples": [], "name": "No inputs"},
            {"scan_id": "../external"},
            {"scan_id": "a" * 32, "precision": "native"},
            {"examples": EXAMPLES, "max_cases": 0},
            {"examples": EXAMPLES, "worker_index": 2, "worker_count": 2},
            {"examples": EXAMPLES, "start": 9, "stop": 9},
            {"examples": EXAMPLES, "priority": [COORD], "tensor": COORD["tensor"]},
            {"examples": EXAMPLES, "example_indices": [0, 0]},
            {"examples": EXAMPLES, "only_priority": True},
        ]
        for payload in cases:
            invalid = client.post("/api/jobs", json={**context, "kind": "atlas_exact", "payload": payload})
            assert invalid.status_code == 422, (payload, invalid.text)

        valid = _wait(client, _submit(client, {
            "examples": EXAMPLES, "max_cases": 2, "tensor": COORD["tensor"],
            "start": 8, "stop": 9, "strategy": "full",
        }))["result"]
        assert valid["counts"]["full"] == 2
        assert valid["counts"]["head"] == 0
        path = f"/api/exact/{valid['id']}/profile"
        assert {r["source"] for r in _get(client, path, **ADDRESS)["observations"]} == {"full"}
        for indices in ("abc", "-1,0", "4,99999999", "3,1,0"):
            response = client.get(path, params={**ADDRESS, "indices": indices})
            assert response.status_code in {400, 422}, response.text


def test_legacy_candidates_can_be_measured_without_importing_estimates(workspace):
    factory, _ = workspace
    with TestClient(factory()) as client:
        draft = {"name": "Reusable examples", "examples": EXAMPLES}
        gradient = _wait(client, _submit(client, draft, "atlas"))["result"]
        ranked = _get(client, f"/api/atlas/{gradient['id']}/search", query="greeting", limit=1)["hits"]
        assert ranked
        seed = {key: ranked[0][key] for key in ("tensor", "indices")}
        measured = _wait(client, _submit(client, {
            **draft, "verify_every": 1, "priority": [seed], "only_priority": True,
        }))["result"]
        assert measured["examples"] == gradient["examples"]
        assert measured["completed"] == 2 and measured["pending"] == measured["total"] - 2
        assert set(measured["counts"]) == {"head", "tail", "full", "replay", "batch", "zero"}
        scan_id = measured["id"]
        profile_path = f"/api/exact/{scan_id}/profile"
        first = _get(client, profile_path, tensor=seed["tensor"], indices=",".join(map(str, seed["indices"])))
        query = {"scan_id": scan_id, "targets": ["greeting"], "example_indices": [0]}
        found = _wait(client, _submit(client, query, "atlas_exact_search"))["result"]
        assert found["searched"] == 1
        assert found["hits"][0]["tensor"] == seed["tensor"]
        assert found["hits"][0]["indices"] == seed["indices"]
        assert found["hits"][0]["score"] == first["observations"][0]["delta"]
        assert found["hits"][0]["source"] == first["observations"][0]["source"]

        analytic = _wait(client, _submit(client, {"scan_id": scan_id, "analytic_only": True}))["result"]
        assert analytic["counts"]["head"] > measured["counts"]["head"]
        assert not analytic["complete"] and analytic["counts"]["full"] == measured["counts"]["full"]
        finished = _wait(client, _submit(client, {"scan_id": scan_id}))["result"]
        assert finished["complete"] and finished["pending"] == 0
        assert finished["total"] == finished["completed"] == finished["coordinates"] * len(EXAMPLES)
        assert finished["counts"]["full"] > measured["counts"]["full"]
        assert _get(client, profile_path, tensor=seed["tensor"],
                    indices=",".join(map(str, seed["indices"]))) == first
        # Search again with a distinct evidence filter and the same frozen inputs.
        direct_only = _wait(client, _submit(client, {**query, "source": "measured"}, "atlas_exact_search"))["result"]
        assert direct_only["searched"] > 0
        assert {hit["source"] for hit in direct_only["hits"]} == {"full"}
        assert _get(client, "/api/atlas")["scans"][0]["id"] == gradient["id"]
        assert _get(client, "/api/exact")["scans"][0]["id"] == scan_id
