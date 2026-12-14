"""Exercise full-coordinate scans through the real local research job API."""
from __future__ import annotations

import hashlib
import math
import threading
import time

import pytest
from fastapi.testclient import TestClient

from neural_weight_lab import atlas
from neural_weight_lab.app import create_app
from neural_weight_lab.runtime import create_demo

pytest.importorskip("torch")


EXAMPLES = [
    {"prompt": "3 + 3 = ", "target": "6", "group": "addition"},
    {"prompt": "hello ", "target": "w", "group": "greetings"},
]


@pytest.fixture
def app_factory(tmp_path, monkeypatch):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.delenv("NWL_MEMORY_BUDGET_MB", raising=False)
    monkeypatch.delenv("NWL_MAX_RUNTIME_PARAMETERS", raising=False)
    models = tmp_path / "models"
    create_demo(models / "tiny-demo")

    def factory():
        return create_app(models, tmp_path / "work", open_model="tiny-demo", allowed_hosts=["testserver"])

    return factory, models / "tiny-demo" / "model.safetensors"


def authorized(client):
    state = client.get("/api/state").json()
    client.headers["X-NWL-Token"] = state["token"]
    return {"session_id": state["session_id"], "revision": state["model"]["revision"]}


def submit(client, payload):
    response = client.post("/api/jobs", json={"kind": "atlas", "payload": payload, **authorized(client)})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def wait_for_job(client, identifier, status="succeeded"):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{identifier}")
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] not in {"queued", "running"}:
            assert job["status"] == status, job
            return job
        time.sleep(0.02)
    pytest.fail(f"Atlas job {identifier} did not reach a terminal state")


def get(client, path, **params):
    response = client.get(path, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def test_atlas_exposes_every_demo_coordinate_and_ranks_examples(app_factory):
    factory, checkpoint = app_factory
    original_hash = hashlib.sha256(checkpoint.read_bytes()).digest()
    with TestClient(factory()) as client:
        original_context = authorized(client)
        catalog = get(client, "/api/atlas")
        assert catalog["scans"] == []
        assert catalog["free_bytes"] > 0
        assert catalog["presets"][0]["examples"]
        assert catalog["coordinates"] > 0
        result = wait_for_job(client, submit(client, {"name": "Test atlas", "examples": EXAMPLES}))["result"]
        assert result["name"] == "Test atlas"
        assert result["examples"] == EXAMPLES
        assert result["completed"] == [0, 1]
        assert result["coordinates"] == catalog["coordinates"]
        assert result["excluded"] == 0
        assert result["bytes_per_example"] == result["coordinates"] * 2
        assert authorized(client) == original_context

        path = f"/api/atlas/{result['id']}"
        detail = get(client, path)
        assert sum(tensor["count"] for tensor in detail["tensors"]) == result["coordinates"]
        assert not detail["skipped"]
        assert {cell["group"] for cell in detail["matrix"]} == {"greetings", "addition"}
        assert sum(cell["count"] for cell in detail["matrix"] if cell["group"] == "addition") == result["coordinates"]

        hits = get(client, f"{path}/search", query="addition", direction="positive", limit=5)["hits"]
        assert len(hits) == 5
        assert all(hit["score"] > 0 and hit["example_index"] == 0 for hit in hits)
        assert [hit["score"] for hit in hits] == sorted((hit["score"] for hit in hits), reverse=True)
        top = hits[0]
        profile = get(client, f"{path}/profile", tensor=top["tensor"],
                      indices=",".join(map(str, top["indices"])), example_index=0)
        assert profile["tensor"] == top["tensor"]
        assert profile["indices"] == top["indices"]
        assert profile["description"]["role"]
        assert profile["effects"][0]["score"] == top["score"]
        assert {effect["example_index"] for effect in profile["effects"]} == {0, 1}
        assert math.isfinite(profile["value"])

        # Retrieve a specific coordinate without depending on top-candidate retention.
        exact = get(client, f"{path}/search", query="head.weight[5, 1]")["hits"]
        assert [(hit["tensor"], hit["indices"]) for hit in exact] == [("head.weight", [5, 1])]
        assert get(client, f"{path}/search", query="unrecognized_capability_783")["hits"] == []

        # A real edit invalidates both catalog and direct access for the previous snapshot.
        edit = client.post("/api/edit", json={
            **original_context, "tensor": top["tensor"], "indices": top["indices"], "value": profile["value"] + 0.25,
        })
        assert edit.status_code == 200, edit.text
        assert get(client, "/api/atlas")["scans"] == []
        assert client.get(path).status_code == 409
        stale = client.post("/api/jobs", json={"kind": "atlas", "payload": {"scan_id": result["id"]},
                                               **original_context})
        assert stale.status_code == 409, stale.text
    assert hashlib.sha256(checkpoint.read_bytes()).digest() == original_hash


def test_atlas_cancels_between_examples_and_resumes_after_restart(app_factory, monkeypatch):
    factory, _ = app_factory
    actual_measure = atlas.measure
    second_started, release = threading.Event(), threading.Event()
    calls = []

    def pause_second(runtime, example, emit, cancel_check=None):
        calls.append(example["prompt"])
        if len(calls) == 2:
            second_started.set()
            if not release.wait(timeout=15):
                raise RuntimeError("Timed out waiting to test cooperative cancellation")
            cancel_check()
        return actual_measure(runtime, example, emit, cancel_check)

    monkeypatch.setattr(atlas, "measure", pause_second)
    with TestClient(factory()) as client:
        identifier = submit(client, {"name": "Resumable atlas", "examples": EXAMPLES})
        try:
            assert second_started.wait(timeout=20), get(client, f"/api/jobs/{identifier}")
            assert get(client, f"/api/jobs/{identifier}")["status"] == "running"
            cancel = client.post(f"/api/jobs/{identifier}/cancel", json={})
            assert cancel.status_code == 200, cancel.text
        finally:
            release.set()
        wait_for_job(client, identifier, status="cancelled")
        scans = get(client, "/api/atlas")["scans"]
        assert len(scans) == 1 and scans[0]["completed"] == [0]
        scan_id = scans[0]["id"]
        partial = get(client, f"/api/atlas/{scan_id}/profile", tensor="head.weight", indices="5,1")
        assert [effect["example_index"] for effect in partial["effects"]] == [0]

    with TestClient(factory()) as client:
        assert get(client, "/api/jobs")["jobs"] == []
        assert get(client, f"/api/atlas/{scan_id}")["completed"] == [0]
        resumed = wait_for_job(client, submit(client, {"scan_id": scan_id}))["result"]
        assert resumed["id"] == scan_id
        assert resumed["completed"] == [0, 1]
        profile = get(client, f"/api/atlas/{scan_id}/profile", tensor="head.weight", indices="5,1")
        assert profile["effects"][0] == partial["effects"][0]
        assert [effect["example_index"] for effect in profile["effects"]] == [0, 1]
    assert calls == [EXAMPLES[0]["prompt"], EXAMPLES[1]["prompt"], EXAMPLES[1]["prompt"]]


def test_atlas_rejects_invalid_plan_and_coordinate(app_factory):
    factory, _ = app_factory
    with TestClient(factory()) as client:
        model_context = authorized(client)
        for payload in ({"name": "Empty", "examples": []}, {"scan_id": "../outside"},
                        {"scan_id": "a" * 32, "name": "Ambiguous", "examples": EXAMPLES}):
            response = client.post("/api/jobs", json={"kind": "atlas", "payload": payload, **model_context})
            assert response.status_code == 422, response.text
        result = wait_for_job(client, submit(client, {"name": "One example", "examples": EXAMPLES[:1]}))["result"]
        path = f"/api/atlas/{result['id']}"
        for indices in ("abc", "-1,0", "0,99999999999", "0,0,0"):
            response = client.get(f"{path}/profile", params={"tensor": "head.weight", "indices": indices})
            assert response.status_code in {400, 422}, response.text
        assert client.get(f"{path}/search", params={"direction": "sideways"}).status_code in {400, 422}
        assert client.get(f"{path}/search", params={"limit": 1000}).status_code in {400, 422}


def test_atlas_all_coordinates_and_measured_evidence(app_factory):
    factory, _ = app_factory
    with TestClient(factory()) as client:
        scan = wait_for_job(client, submit(client, {"examples": EXAMPLES}))["result"]
        route = f"/api/atlas/{scan['id']}"
        end = get(client, route + "/browse", start=scan["coordinates"] - 1, limit=8)
        assert end["total"] == scan["coordinates"] and len(end["hits"]) == 1
        assert get(client, route + "/similar", query="addition") == {"matches": []}
        params = {"tensor": "head.weight", "indices": "5,1"}
        assert not get(client, route + "/evidence", **params)["hits"]
        job = client.post("/api/jobs", json={
            **authorized(client), "kind": "influence",
            "payload": {"coordinates": [{"tensor": "head.weight", "indices": [5, 1]}],
                        "examples": [{**EXAMPLES[1], "target": "different"}, EXAMPLES[0]]}
        }).json()
        result = wait_for_job(client, job["id"])["result"]
        expected = result["weights"][0]["zero"]["observations"][1]["delta"]
    # A new session can reuse an unchanged snapshot, but a different target
    # on an identical prompt must never be presented as a direct comparison.
    with TestClient(factory()) as client:
        hits = get(client, route + "/evidence", **params)["hits"]
        assert len(hits) == 1
        assert not hits[0]["current"]
        assert hits[0]["comparisons"] == [{"example_index": 0, "delta": expected}]
        assert not get(client, route + "/evidence", **{**params, "indices": "5,2"})["hits"]


def _analysis_job(client, kind, scan, **payload):
    response = client.post("/api/jobs", json={
        **authorized(client), "kind": kind, "payload": {"scan_id": scan["id"], **payload}
    })
    assert response.status_code == 202, response.text
    return wait_for_job(client, response.json()["id"])["result"]


def test_precision_jobs_evidence_filters_and_recovery(app_factory, monkeypatch):
    factory, model = app_factory
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "native")
    original = hashlib.sha256(model.read_bytes()).digest()
    with TestClient(factory()) as client:
        before = authorized(client)
        plan = {"examples": EXAMPLES, "method": "hybrid", "precision": "reference", "storage_dtype": "fp32"}
        scan = wait_for_job(client, submit(client, plan))["result"]
        assert scan["measurements"][0]["head"]["eligible_coordinates"] > 0
        assert scan["execution"]["execution_precision"] == "reference"
        assert get(client, "/api/atlas")["execution_precision"] == "native"
        base = "/api/atlas/" + scan["id"]
        item = get(client, base + "/profile", tensor="head.weight", indices="5,1")
        assert all(r["source"] == "analytic" for r in item["effects"])
        result = _analysis_job(client, "atlas_roles", scan, targets=["addition"], preserve={"greetings": 0.01})
        assert result["scanned"] == scan["coordinates"] and result["hits"]
        assert not _analysis_job(client, "atlas_roles", scan, query="nothing_matches_xyz")["hits"]
        direct = _analysis_job(client, "atlas_dose", scan,
                               coordinates=[{"tensor": "head.weight", "indices": [5, i]} for i in range(5)],
                               pairs=True, fractions=[0.5, 1])
        assert len(direct["pairs"]) == 10
        assert direct["method"]["score_reduction"] == "cpu_float64"
        assert direct["summary"]["sources"][0]["source"] == "analytic"
        assert direct["summary"]["same_execution"]
        assert direct["summary"]["observations"] == 10
        assert get(client, base + "/validations", group="addition", tensor="head.weight", indices="5,1")["total"] == 1
        sample = _analysis_job(client, "atlas_dose", scan, sample_size=4, seed=101, fractions=[1], epsilon=100)
        assert sample["summary"]["neutral"] == 8 and sample["summary"]["agreement"] is None
        assert sum(row["observations"] for row in sample["summary"]["bands"]) == 8
        assert authorized(client) == before

    with TestClient(factory()) as client:
        authorized(client)
        index = get(client, base + "/validations")
        assert index["total"] == 18 and index["run_count"] == 2
        report_path = base + "/validations/" + direct["id"]
        report = get(client, report_path)
        assert report["weights"] == direct["weights"]
        folder = model.parents[2] / "work" / "atlases" / scan["id"] / "validations" / direct["id"]
        (folder / "report.json").write_text("{}", encoding="utf-8")
        assert client.get(report_path).status_code in (400, 422)
        (folder / "index.json").write_text("{}", encoding="utf-8")
        assert get(client, base + "/validations")["invalid_indexes"] == 1
        assert get(client, base + "/validations")["total"] == 8
    assert hashlib.sha256(model.read_bytes()).digest() == original


def test_precision_job_input_and_curvature(app_factory):
    factory, _ = app_factory
    with TestClient(factory()) as client:
        ctx = authorized(client)
        plan = {"examples": EXAMPLES[:1], "method": "curvature", "storage_dtype": "fp32", "probes": 2}
        scan = wait_for_job(client, submit(client, plan))["result"]
        assert scan["measurements"][0]["curvature"]["probes"] == 2
        report = _analysis_job(client, "atlas_dose", scan, sample_size=2, fractions=[1])
        assert report["execution"]["sdpa"] == "math" and report["summary"]["same_execution"]
        for kind, bad in [
            ("atlas", {"method": "linear", "probes": 3, "examples": EXAMPLES}),
            ("atlas", {"scan_id": scan["id"], "precision": "native"}),
            ("atlas_roles", {"scan_id": scan["id"], "targets": ["x"], "preserve": {"x": 0.1}}),
            ("atlas_dose", {"scan_id": scan["id"], "sample_size": 2, "fractions": [0.25]}),
            ("atlas_dose", {"scan_id": scan["id"], "sample_size": 2, "pairs": 1}),
            ("atlas_dose", {"scan_id": scan["id"], "sample_size": 4,
                            "coordinates": [{"tensor": "head.weight", "indices": [5, 0]}]})
        ]:
            assert client.post("/api/jobs", json={**ctx, "kind": kind, "payload": bad}).status_code == 422


def test_jump_filter_searches_each_eligible_segment():
    from neural_weight_lab.atlas_analysis import _strength

    row = {"segments": [[0, .1, -.6], [.1, .5, .08], [.5, 1, .3]], "steps": 3}
    assert _strength(row, "jump", .5) == .3
    assert row["jump_start"] == .5 and row["jump_fraction"] == 1
