"""Exercise influence through local HTTP jobs and the experiment journal."""
from __future__ import annotations

import hashlib
import statistics
import threading
import time

import pytest
from fastapi.testclient import TestClient

from neural_weight_lab.app import create_app
from neural_weight_lab.runtime import create_demo

torch = pytest.importorskip("torch")


def examples():
    return [
        {"prompt": "hello ", "target": "w", "group": "greetings", "split": "control"},
        {"prompt": "3 + 3 = ", "target": "6", "group": "addition", "split": "discover"},
        {"prompt": "2 + 2 = ", "target": "4", "group": "addition", "split": "holdout"},
        {"prompt": "good ", "target": "m", "group": "greetings", "split": "discover"},
        {"prompt": "1 + 1 = ", "target": "2", "group": "addition", "split": "discover"},
    ]


def manual_plan():
    return {"examples": examples(), "coordinates": [
        {"tensor": "head.weight", "indices": [5, 1]},
        {"tensor": "head.weight", "indices": [10, 1]},
    ], "pairs": 1, "generation_tokens": 3}


@pytest.fixture(autouse=True)
def offline_cpu(monkeypatch):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.delenv("NWL_MEMORY_BUDGET_MB", raising=False)
    monkeypatch.delenv("NWL_MAX_RUNTIME_PARAMETERS", raising=False)


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    path = tmp_path_factory.mktemp("influence-models")
    create_demo(path / "tiny-demo")
    return path


def authorized(client):
    state = client.get("/api/state").json()
    client.headers["X-NWL-Token"] = state["token"]
    return client


@pytest.fixture
def client(models, tmp_path):
    app = create_app(models, tmp_path / "work", preload_demo=True, allowed_hosts=["testserver"])
    with TestClient(app) as test_client:
        yield authorized(test_client)


def context(client):
    state = client.get("/api/state").json()
    return {"session_id": state["session_id"], "revision": state["model"]["revision"]}


def submit(client, plan):
    response = client.post("/api/jobs", json={"kind": "influence", "payload": plan, **context(client)})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def finish(client, job_id, status="succeeded"):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] not in {"queued", "running"}:
            assert job["status"] == status, job
            return job
        time.sleep(0.01)
    pytest.fail("Influence job did not reach terminal status")


def test_measured_profiles_and_search_follow_revision(client, models):
    plan = manual_plan()
    original_context = context(client)
    checkpoint = models / "tiny-demo/model.safetensors"
    original_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    job = finish(client, submit(client, plan))
    result = job["result"]
    assert job["progress"] == {"phase": "completed", "task_id": None, "completed_tasks": 1, "total_tasks": 1}
    assert result["examples"] == plan["examples"]
    assert result["discovery_example_indices"] == [1, 3, 4]
    assert result["discovery"]["coverage"]["method"] == "manual"
    assert result["restoration"] == {"verified_coordinates": 2, "revision_unchanged": True}
    assert result["journal_status"] == "recorded"
    assert result["runtime_provenance"]["backend"] == "torch-demo"
    assert result["runtime_provenance"]["compute_dtype"] == "float32"
    assert result["prompt_manifest"]["prompt_format"]["mode"] == "raw"
    assert len(result["prompt_manifest"]["manifest_sha256"]) == 64
    assert context(client) == original_context
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == original_hash

    weight = result["weights"][0]
    assert weight["connection"] == {"role": "output", "token_id": 5, "token": " "}
    profile = weight["profile"]
    changed = weight["zero"]["observations"]
    assert profile["control_count"] == 1
    assert profile["control_peak_tv"] == changed[0]["tv"]
    assert profile["peak_tv"] == max(item["tv"] for item in changed)
    assert profile["top_changes"] == sum(
        before["top_id"] != after["top_id"] for before, after in zip(result["baseline"], changed)
    )
    assert profile["primary_group"] == "addition"
    discovery = next(row for row in profile["groups"] if (row["split"], row["group"]) == ("discover", "addition"))
    assert discovery["count"] == 2
    assert discovery["mean_delta"] == pytest.approx(statistics.mean(changed[i]["delta"] for i in (1, 4)))
    assert discovery["mean_abs_delta"] == pytest.approx(statistics.mean(abs(changed[i]["delta"]) for i in (1, 4)))
    assert profile["holdout_count"] == 1
    assert profile["holdout_neutral"] == (changed[2]["delta"] == 0)
    assert profile["holdout_same_direction"] == (discovery["mean_delta"] * changed[2]["delta"] > 0)
    assert isinstance(result["baseline"][1]["completion"], str) and result["baseline"][1]["completion"]
    assert result["pairs"][0]["members"] == [0, 1]
    for i, joint in enumerate(result["pairs"][0]["zero"]["observations"]):
        second = result["weights"][1]["zero"]["observations"][i]
        assert result["pairs"][0]["interaction"][i] == pytest.approx(joint["delta"] - changed[i]["delta"] - second["delta"])

    record_id = result["experiment_id"]
    record = client.get(f"/api/experiments/{record_id}").json()
    assert record["result"]["schema"] == "nwl-influence-map-v1"
    assert record["model_revision"] == original_context["revision"]
    assert record["session_id"] == original_context["session_id"]
    snapshot = client.get(f"/api/snapshots/{record['weight_snapshot_sha256']}")
    assert snapshot.status_code == 200 and snapshot.json()["edits"] == []

    query = {"query": "ADDITION HEAD.WEIGHT[5, 1]"}
    hits = client.get("/api/influence/history", params=query).json()["hits"]
    assert [(hit["id"], hit["indices"], hit["current"]) for hit in hits] == [(record_id, [5, 1], True)]
    edit = client.post("/api/edit", json={**original_context, **plan["coordinates"][0], "value": 0})
    assert edit.status_code == 200, edit.text
    stale = client.post("/api/jobs", json={"kind": "influence", "payload": plan, **original_context})
    assert stale.status_code == 409, stale.text
    past = client.get("/api/influence/history", params=query).json()["hits"]
    assert [(hit["id"], hit["current"]) for hit in past] == [(record_id, False)]
    assert client.get("/api/influence/history", params={**query, "current_only": True}).json()["hits"] == []


def test_candidate_ranking_ignores_control_and_holdout_examples(client):
    rows = examples()
    discovery = [row for row in rows if row["split"] == "discover"]
    options = {"scope": "head.weight", "top_k": 3, "pairs": 0}
    full = finish(client, submit(client, {"examples": rows, **options}))["result"]
    focused = finish(client, submit(client, {"examples": discovery, **options}))["result"]
    assert full["discovery"] == focused["discovery"]
    assert full["discovery"]["coverage"]["examples"] == 3
    assert full["discovery"]["coverage"]["observed_tensors"] == 1
    assert len(full["weights"]) == 3
    assert all(weight["tensor"] == "head.weight" for weight in full["weights"])
    assert len(full["baseline"]) == 5
    assert len(focused["baseline"]) == 3


@pytest.mark.parametrize("invalid", [
    {"top_k": 17},
    {"top_k": True},
    {"fraction": "NaN"},
    {"prompt_format": {"mode": "raw", "system": "Brief answer"}},
    {"scope": "head.weight", "coordinates": [{"tensor": "head.weight", "indices": [5, 1]}]},
    {"coordinates": [{"tensor": "head.weight", "indices": [True, 1]}]},
    {"examples": [{"prompt": "hello ", "target": "w", "split": "holdout"}]},
    {"examples": [
        {"prompt": f"Input {i}", "target": "w", "split": "discover" if i == 0 else "holdout"}
        for i in range(64)
    ], "top_k": 16, "generation_tokens": 16},
])
def test_malformed_requests_do_not_enter_queue(client, invalid):
    response = client.post("/api/jobs", json={"kind": "influence",
        "payload": {"examples": examples(), **invalid}, **context(client)})
    assert response.status_code == 422, response.text
    assert client.get("/api/jobs").json()["jobs"] == []


def test_token_identical_split_prompts_fail_without_evidence(client):
    plan = {"examples": [
        {"prompt": "hello~", "target": "w", "split": "discover"},
        {"prompt": "hello?", "target": "w", "split": "holdout"},
    ]}
    failed = finish(client, submit(client, plan), "failed")
    assert "token-identical" in failed["error"]
    assert failed["result"] is None
    assert client.get("/api/influence/history").json()["hits"] == []


def test_cancel_waits_until_active_real_sparse_intervention_restores(client, monkeypatch):
    runtime = client.app.state.lab.runtime
    runtime._ensure_model()
    tensor = runtime.model.head.weight
    before = tensor.detach().clone()
    assert before[5, 1].item() != 0
    entered, release = threading.Event(), threading.Event()
    forward = runtime._logits

    def pause_during_zeroing(ids):
        if tensor[5, 1].item() == 0:
            entered.set()
            assert release.wait(15), "Test did not release the model forward"
        return forward(ids)

    monkeypatch.setattr(runtime, "_logits", pause_during_zeroing)
    plan = {"examples": [examples()[1]], "coordinates": manual_plan()["coordinates"][:1], "pairs": 0}
    current_context = context(client)
    try:
        job_id = submit(client, plan)
        assert entered.wait(15), "The worker did not reach the intervention forward"
        response = client.post(f"/api/jobs/{job_id}/cancel", json={})
        assert response.status_code == 200, response.text
        status = response.json()
        assert status["status"] == "running" and status["cancel_requested"]
        assert status["progress"]["phase"] == "probing"
        assert tensor[5, 1].item() == 0
        overlapping = client.post("/api/edit", json={
            **current_context, **plan["coordinates"][0], "value": 1,
        })
        assert overlapping.status_code == 409, overlapping.text
    finally:
        release.set()
    cancelled = finish(client, job_id, "cancelled")
    assert cancelled["result"] is None
    assert torch.equal(tensor, before)
    assert context(client) == current_context
    assert client.get("/api/influence/history").json()["hits"] == []


def test_completed_measurements_remain_available_if_journal_write_fails(client, monkeypatch):
    def failed_write(*args):
        raise OSError("Journal unavailable")

    monkeypatch.setattr(client.app.state.lab, "record", failed_write)
    plan = {**manual_plan(), "generation_tokens": 0}
    result = finish(client, submit(client, plan))["result"]
    assert result["journal_status"] == "unconfirmed"
    assert result["experiment_id"] is None
    assert result["journal_warning"]
    assert len(result["weights"]) == 2
    assert result["restoration"]["verified_coordinates"] == 2
    assert client.get("/api/influence/history").json()["hits"] == []


def test_history_is_searchable_after_server_restart(models, tmp_path):
    def app():
        return create_app(models, tmp_path / "work", preload_demo=True, allowed_hosts=["testserver"])

    with TestClient(app()) as first:
        plan = {**manual_plan(), "generation_tokens": 0}
        earlier = finish(authorized(first), submit(first, plan))["result"]
    with TestClient(app()) as second:
        authorized(second)
        query = {"query": "greetings head.weight[5,1]"}
        assert second.get("/api/jobs").json()["jobs"] == []
        found = second.get("/api/influence/history", params=query).json()["hits"]
        assert [(hit["id"], hit["current"]) for hit in found] == [(earlier["experiment_id"], False)]
        assert second.get(f"/api/experiments/{earlier['experiment_id']}").status_code == 200


def test_native_chat_job_uses_frozen_template_input(tmp_path):
    from test_prompting import make_model

    model_path = make_model(tmp_path / "models/chat")
    app = create_app(model_path.parent, tmp_path / "work", allowed_hosts=["testserver"])
    with TestClient(app) as client:
        authorized(client)
        response = client.post("/api/open", json={"path": "chat"})
        assert response.status_code == 200, response.text
        plan = {"examples": [
            {"prompt": "blue", "target": " world", "split": "discover"},
            {"prompt": "red", "target": " green", "split": "control"},
        ], "prompt_format": {"mode": "chat", "system": "plain"},
            "scope": "transformer.h.0.attn", "top_k": 2, "pairs": 1, "generation_tokens": 2}
        result = finish(client, submit(client, plan))["result"]
        runtime = app.state.lab.runtime
        first = result["prompt_manifest"]["examples"][0]
        ids = runtime.tokenizer.apply_chat_template(
            [{"role": "system", "content": "plain"}, {"role": "user", "content": "blue"}],
            tokenize=True, return_dict=False, add_generation_prompt=True,
        )
        assert first["input_ids"] == ids
        assert result["examples"] == [
            {**row, "group": "target"} for row in plan["examples"]
        ]
        assert result["prompt_manifest"]["template_sha256"]
        assert result["discovery"]["coverage"]["observed_tensors"] == 2
        expected = runtime.evaluate([{"prompt": first["rendered_prompt"], "target": " world"}])["mean_score"]
        assert result["baseline"][0]["score"] == pytest.approx(expected, abs=1e-6)
        assert result["restoration"]["verified_coordinates"] == 2


def test_open_model_only_prepares_metadata_and_closes_on_startup_error(models, tmp_path):
    app = create_app(models, tmp_path / "work", open_model="tiny-demo", allowed_hosts=["testserver"])
    with TestClient(app) as client:
        assert client.get("/api/state").json()["model"]["name"] == "tiny-demo"
        assert app.state.lab.runtime.model is None
    unsafe = create_app(models, tmp_path / "work", open_model="../escape")
    with pytest.raises(ValueError, match="outside"):
        with TestClient(unsafe):
            pytest.fail("A checkpoint outside the configured root must never open.")
    assert unsafe.state.lab.jobs._closed
