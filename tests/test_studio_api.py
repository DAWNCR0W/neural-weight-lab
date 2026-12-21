"""Exercise prompt capture, independent replay and reviewed edits through the local API."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from neural_weight_lab.app import create_app
from neural_weight_lab.runtime import DEMO_FORMAT, _tiny_model
from neural_weight_lab.studio_api import MAX_STUDIO_TRACES
from neural_weight_lab import studio_replay

torch = pytest.importorskip("torch")


@pytest.fixture
def studio(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    checkpoint = tmp_path / "models" / "tiny"
    checkpoint.mkdir(parents=True)
    config = {"format": DEMO_FORMAT, "name": "Studio API test", "context_length": 2,
              "vocabulary": ["<pad>", "<bos>", "<unk>", "<eos>", "a", "b"],
              "embedding_dim": 2, "hidden_dim": 2}
    (checkpoint / "nwl_model.json").write_text(json.dumps(config), encoding="utf-8")
    weights = checkpoint / "model.safetensors"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(521)
        save_file(_tiny_model(config).state_dict(), weights)
    app = create_app(checkpoint.parent, tmp_path / "workspace", open_model="tiny", allowed_hosts=["testserver"])
    with TestClient(app) as client:
        state = client.get("/api/state").json()
        client.headers["X-NWL-Token"] = state["token"]
        yield client, {"session_id": state["session_id"], "revision": state["model"]["revision"]}, weights


def post(client, path, data):
    response = client.post(path, json=data)
    assert response.status_code == 200, response.text
    return response.json()


def capture(client, context):
    return post(client, "/api/studio/trace", {**context, "prompts": ["a", "b"], "target": "b"})


def test_studio_checked_value_applies_and_undoes_without_touching_source(studio):
    client, context, weights = studio
    source = weights.read_bytes()
    result = capture(client, context)
    assert result["prompts"] == ["a", "b"]
    assert result["layers"] == [0]
    assert result["options"]["selected"]["token_id"] == 5
    captured = {**context, "trace_id": result["trace_id"]}
    selected = post(client, "/api/studio/select", {**captured, "target_id": 4})["options"]
    assert selected["selected"]["token_id"] == 4
    coord = {"tensor": "head.weight", "indices": [4, 0]}
    inspected = post(client, "/api/studio/inspect", {**captured, **coord})
    assert inspected["current"] == inspected["original"]
    assert inspected["mechanism"]["token_id"] == 4
    discovered = post(client, "/api/studio/inner", {**captured, "target_id": 4, "layer": 0})
    assert discovered["method"] == "full_model_replay" and discovered["tested"] > 0
    assert all(item["tensor"] == "mlp.weight" for item in discovered["candidates"])

    requested = 1.12345678912345
    draft = post(client, "/api/studio/check", {**captured, **coord, "value": requested, "target_id": 4, "tokens": 3})
    preview, report = draft["preview"], draft["report"]
    assert report["method"] == "full_model_replay"
    assert [row["prompt"] for row in report["contexts"]] == ["a", "b"]
    assert report["generation"]["max_tokens"] == 3
    assert report["current"] == inspected["current"]
    assert preview["samples"][0]["after"] == report["value"] != requested
    assert post(client, "/api/studio/inspect", {**captured, **coord}) == inspected
    assert client.get("/api/state").json()["model"]["edits"] == 0

    applied = post(client, "/api/weight-apply", {**preview["request"], "preview_id": preview["preview_id"]})
    assert applied["changes"] == applied["edits"] == 1
    assert client.post("/api/studio/select", json={**captured, "target_id": 4}).status_code == 409
    updated = {**context, "revision": applied["revision"]}
    assert client.post("/api/studio/select", json={**captured, **updated, "target_id": 4}).status_code == 409
    reopened = capture(client, updated)
    assert post(client, "/api/studio/inspect", {
        **updated, "trace_id": reopened["trace_id"], **coord,
    })["current"] == report["value"]
    undone = post(client, "/api/undo", updated)
    assert undone["model"]["edits"] == 0
    assert weights.read_bytes() == source


def test_studio_cache_validates_sessions_and_evicts_least_recent_trace(studio):
    client, context, _ = studio
    trace_ids = [capture(client, context)["trace_id"] for _ in range(MAX_STUDIO_TRACES)]
    first = {**context, "trace_id": trace_ids[0], "target": "a"}
    post(client, "/api/studio/select", first)
    new_id = capture(client, context)["trace_id"]
    post(client, "/api/studio/select", first)
    assert client.post("/api/studio/select", json={**first, "trace_id": trace_ids[1]}).status_code == 409
    assert client.post("/api/studio/select", json={**first, "trace_id": "a" * 32}).status_code == 409
    assert client.post("/api/studio/select", json={**first, "trace_id": "../bad"}).status_code == 422
    assert client.post("/api/studio/trace", json={**context, "prompts": ["a"] * 9}).status_code == 422
    # Opening the same checkpoint still creates a new session with a new trace cache.
    switched = post(client, "/api/open", {**context, "path": "tiny"})
    latest = {"session_id": switched["session_id"], "revision": switched["model"]["revision"]}
    assert latest["session_id"] != context["session_id"]
    assert client.post("/api/studio/select", json={**first, **latest, "trace_id": new_id}).status_code == 409
    assert len(client.app.state.lab.studio_traces) == 0


def test_busy_studio_replay_blocks_simultaneous_edit(studio, monkeypatch):
    client, context, _ = studio
    capture_id = capture(client, context)["trace_id"]
    entered = threading.Event()
    proceed = threading.Event()
    verify = studio_replay.verify

    def delay_replay(*args, **kwargs):
        entered.set()
        assert proceed.wait(timeout=5), "Concurrent test did not release the replay"
        return verify(*args, **kwargs)

    monkeypatch.setattr(studio_replay, "verify", delay_replay)
    edit = {**context, "tensor": "head.weight", "indices": [4, 0], "value": 1.0}
    draft = {**edit, "trace_id": capture_id, "target_id": 4}
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(post, client, "/api/studio/check", draft)
        try:
            assert entered.wait(timeout=5), "Replay did not reach the model lock"
            assert client.post("/api/edit", json=edit).status_code == 409
        finally:
            proceed.set()
        assert result.result(timeout=5)["report"]["method"] == "full_model_replay"
    assert client.get("/api/state").json()["model"]["edits"] == 0


def sweep_request(client, context, values):
    return {**context, "trace_id": capture(client, context)["trace_id"], "target_id": 4,
            "tensor": "head.weight", "indices": [4, 0], "values": values}


def test_sweep_streams_one_fresh_baseline_and_only_distinct_stored_values(studio, monkeypatch):
    client, context, weights = studio
    source = weights.read_bytes()
    request = sweep_request(client, context, [0.5, 0.5000000001, -1.0, -0.0, 0.0])
    runtime = client.app.state.lab.runtime
    original = runtime.model.head.weight.detach().clone()
    forward = runtime._logits
    calls = []

    def count(ids):
        calls.append(ids.tolist())
        return forward(ids)

    monkeypatch.setattr(runtime, "_logits", count)
    response = client.post("/api/studio/sweep", json=request)
    assert response.status_code == 200 and response.headers["content-type"].startswith("application/x-ndjson")
    rows = [json.loads(line) for line in response.iter_lines()]
    assert len(rows) == 4 and {r["total"] for r in rows} == {4}
    assert [r["report"]["value"].hex() for r in rows] == [x.hex() for x in (0.5, -1.0, -0.0, 0.0)]
    assert len(calls) == 2 * (1 + 4)
    assert runtime.workspace.history() == [] and runtime.revision == 0
    assert torch.equal(original, runtime.model.head.weight)
    assert not runtime.model.head._forward_pre_hooks
    for row in rows:
        single = {key: value for key, value in request.items() if key != "values"}
        replay = post(client, "/api/studio/check", {**single, "value": row["preview"]["value"]})
        assert replay == {"report": row["report"], "preview": row["preview"]}
    preview = rows[1]["preview"]
    applied = post(client, "/api/weight-apply", {**preview["request"], "preview_id": preview["preview_id"]})
    assert applied["changes"] == 1
    assert client.post("/api/studio/sweep", json=request).status_code == 409
    assert weights.read_bytes() == source


def test_sweep_rejects_invalid_values_before_replay(studio, monkeypatch):
    client, context, _ = studio
    request = sweep_request(client, context, [1.0, 1e50])
    runtime = client.app.state.lab.runtime
    monkeypatch.setattr(runtime, "_logits", lambda *_: pytest.fail("Invalid plans must not run a forward"))
    assert client.post("/api/studio/sweep", json=request).status_code == 400
    for values in ([], [2] * 9, [3, True], ["2"], [None]):
        assert client.post("/api/studio/sweep", json={**request, "values": values}).status_code == 422
    assert client.post("/api/studio/sweep", json={**request, "trace_id": "a"*32}).status_code == 409


def test_sweep_failure_after_an_item_restores_runtime_and_reports_partial_status(studio, monkeypatch):
    client, context, _ = studio
    request = sweep_request(client, context, [0.5, -1.0, 1.0])
    runtime = client.app.state.lab.runtime
    original = runtime.model.head.weight.detach().clone()
    forward = runtime._logits

    def fail_on_second_value(ids):
        if runtime.model.head.weight[4, 0].item() == -1.0:
            raise RuntimeError("Interrupted sweep")
        return forward(ids)

    monkeypatch.setattr(runtime, "_logits", fail_on_second_value)
    response = client.post("/api/studio/sweep", json=request)
    rows = [json.loads(line) for line in response.iter_lines()]
    assert len(rows) == 2
    assert rows[0]["total"] == 3 and rows[0]["report"]["value"] == 0.5
    assert rows[1] == {"error": "Interrupted sweep"}
    assert not runtime.model.head._forward_pre_hooks and torch.equal(original, runtime.model.head.weight)
    assert client.get("/api/state").json()["model"]["edits"] == 0


def test_comparison_keeps_requested_order_and_distinct_previews_after_rounding(studio, monkeypatch):
    client, context, _ = studio
    request = sweep_request(client, context, [0.5, -0.5, 0.5000000001])
    runtime = client.app.state.lab.runtime
    calls = []
    forward = runtime._logits

    def count(ids):
        calls.append(ids.tolist())
        return forward(ids)

    monkeypatch.setattr(runtime, "_logits", count)
    rows = post(client, "/api/studio/compare", request)["candidates"]
    assert len(calls) == 2 * (1 + 2)
    assert [row["preview"]["value"] for row in rows] == request["values"]
    assert len({row["preview"]["preview_id"] for row in rows}) == 3
    assert rows[0]["report"] == rows[2]["report"] != rows[1]["report"]
    assert runtime.workspace.history() == []
    assert client.post("/api/studio/compare", json={**request, "tokens": 17}).status_code == 422
    assert client.post("/api/studio/compare", json={**request, "values": [0.5] * 9}).status_code == 422
    # Apply the reviewed request that rounded to an earlier candidate's value.
    draft = rows[2]["preview"]
    accepted = post(client, "/api/weight-apply", {**draft["request"], "preview_id": draft["preview_id"]})
    assert accepted["changes"] == 1
    assert runtime.workspace.view("head.weight", row=4, rows=1, cols=1)["values"] == [[0.5]]
    assert client.post("/api/studio/compare", json=request).status_code == 409
