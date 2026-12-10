"""HTTP preview/apply boundaries preserve sessions, revisions and exact scope."""
from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

from neural_weight_lab.app import create_app


@pytest.fixture
def client(tmp_path):
    models = tmp_path / "models"
    for name in ("first", "second"):
        directory = models / name
        directory.mkdir(parents=True)
        save_file({"weight": np.arange(1, 25, dtype=np.float32).reshape(4, 6),
                   "other": np.ones((2, 3), dtype=np.float32)}, str(directory / "model.safetensors"))
        (directory / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 4,
                                                          "num_hidden_layers": 1}), encoding="utf-8")
    app = create_app(models, tmp_path / "work", allowed_hosts=["testserver"], preload_demo=False)
    with TestClient(app) as connection:
        connection.headers["X-NWL-Token"] = connection.get("/api/session").json()["token"]
        yield connection


def open_model(client, name="first"):
    response = client.post("/api/open", json={"path": name})
    assert response.status_code == 200, response.text
    return response.json()


def request(state, **changes):
    return {"session_id": state["session_id"], "revision": state["model"]["revision"], "tensor": "weight",
            "scope": "window", "operation": "scale", "value": 1.05, "row": 1, "col": 2, "rows": 2, "cols": 2,
            **changes}


def apply_request(preview, **changes):
    return {**preview["request"], "preview_id": preview["preview_id"], **changes}


def test_preview_apply_require_open_model_and_token(client):
    payload = {"session_id": "not-open", "revision": 0, "tensor": "weight", "scope": "cell",
               "operation": "set", "value": 1, "indices": [0, 0]}
    assert client.post("/api/weight-preview", json=payload).status_code == 409
    assert client.post("/api/weight-apply", json={**payload, "preview_id": "0" * 64}).status_code == 409
    state = open_model(client)
    for endpoint, extra in (("/api/weight-preview", {}), ("/api/weight-apply", {"preview_id": "0" * 64})):
        response = client.post(endpoint, json={**request(state), **extra}, headers={"X-NWL-Token": "invalid"})
        assert response.status_code == 403
    assert client.app.state.lab.workspace.revision == 0


def test_preview_is_read_only_and_apply_commits_exact_values_once(client):
    state = open_model(client)
    workspace = client.app.state.lab.workspace
    before = workspace.read_tensor("weight").copy()
    response = client.post("/api/weight-preview", json=request(state))
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["count"] == preview["changed"] == 4
    assert workspace.revision == 0 and workspace.history() == []
    np.testing.assert_array_equal(workspace.read_tensor("weight"), before)
    applied = client.post("/api/weight-apply", json=apply_request(preview))
    assert applied.status_code == 200, applied.text
    assert applied.json()["applied_preview_id"] == preview["preview_id"]
    assert applied.json()["model"]["revision"] == 1 and applied.json()["changes"] == 4
    expected = before.copy()
    expected[1:3, 2:4] = (before[1:3, 2:4].astype(np.float64) * 1.05).astype(np.float32)
    np.testing.assert_array_equal(workspace.read_tensor("weight"), expected)
    np.testing.assert_array_equal(workspace.read_tensor("other"), np.ones((2, 3), dtype=np.float32))
    assert len(workspace.history()) == 1 and client.app.state.lab.runtime.model is None
    assert client.post("/api/weight-apply", json=apply_request(preview)).status_code == 400
    assert workspace.revision == 1 and len(workspace.history()) == 1
    assert client.post("/api/undo", json={}).status_code == 200
    np.testing.assert_array_equal(workspace.read_tensor("weight"), before)


@pytest.mark.parametrize("change,status", [
    ({"value": 1.1}, 400), ({"row": 0}, 400), ({"tensor": "other"}, 400),
    ({"revision": 1}, 400), ({"session_id": "another-session"}, 400),
    ({"preview_id": "0" * 64}, 400), ({"preview_id": "x" * 64}, 422), ({"preview_id": ""}, 422),
])
def test_altered_or_invalid_preview_does_not_mutate(client, change, status):
    state = open_model(client)
    preview = client.post("/api/weight-preview", json=request(state)).json()
    response = client.post("/api/weight-apply", json=apply_request(preview, **change))
    assert response.status_code == status, response.text
    workspace = client.app.state.lab.workspace
    assert workspace.revision == 0 and workspace.history() == [] and workspace.summary()["edits"] == 0


@pytest.mark.parametrize("change", [
    {"value": True}, {"value": "1.05"}, {"revision": False}, {"revision": "0"},
    {"row": True}, {"row": "1"}, {"rows": 0}, {"rows": 257}, {"cols": 257},
    {"indices": [True]}, {"indices": list(range(33))}, {"all_experts": True},
])
def test_strict_inputs_reject_coercion_and_unsupported_scope(client, change):
    state = open_model(client)
    response = client.post("/api/weight-preview", json=request(state, **change))
    assert response.status_code == 422, response.text
    assert client.app.state.lab.workspace.revision == 0


def test_new_session_invalidates_an_identical_checkpoint_preview(client):
    first = open_model(client)
    preview = client.post("/api/weight-preview", json=request(first)).json()
    second = open_model(client, "second")
    assert second["session_id"] != first["session_id"]
    assert client.post("/api/weight-apply", json=apply_request(preview)).status_code == 400
    workspace = client.app.state.lab.workspace
    assert workspace.revision == 0 and workspace.history() == [] and workspace.summary()["edits"] == 0


@pytest.mark.parametrize("filename", ["config.json", "tokenizer_config.json"])
def test_metadata_changes_invalidate_preview_and_apply(client, filename):
    state = open_model(client)
    preview = client.post("/api/weight-preview", json=request(state)).json()
    path = client.app.state.lab.runtime.directory / filename
    path.write_text(json.dumps({"model_type": "llama", "hidden_size": 8}), encoding="utf-8")
    if filename == "config.json":
        assert client.get("/api/experts").json()["status"] == "unavailable"
    for endpoint, payload in (("/api/weight-apply", apply_request(preview)), ("/api/weight-preview", request(state))):
        response = client.post(endpoint, json=payload)
        assert response.status_code == 400 and "changed" in response.json()["detail"]
    workspace = client.app.state.lab.workspace
    assert workspace.revision == 0 and workspace.history() == [] and workspace.summary()["edits"] == 0


def test_unchanged_invalid_tokenizer_assets_do_not_block_numeric_edits(client):
    directory = client.app.state.lab.models_dir / "first"
    (directory / "tokenizer_config.json").write_text(json.dumps({"tokenizer_file": "../outside.json"}), encoding="utf-8")
    state = open_model(client)
    runtime = client.app.state.lab.runtime
    assert runtime._initial_tokenizer_assets_error
    response = client.post("/api/weight-preview", json=request(state))
    assert response.status_code == 200, response.text
    preview = response.json()
    applied = client.post("/api/weight-apply", json=apply_request(preview))
    assert applied.status_code == 200, applied.text
    assert applied.json()["changes"] == 4 and runtime.model is None
    with pytest.raises(ValueError, match="Invalid declared tokenizer"):
        runtime._check_provenance()


def test_zero_default_and_cell_coordinates_keep_exact_scope(client):
    state = open_model(client)
    payload = request(state, scope="cell", operation="zero", indices=[2, 3])
    del payload["value"]
    response = client.post("/api/weight-preview", json=payload)
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["count"] == 1 and preview["samples"][0]["indices"] == [2, 3]
    assert "row" not in preview["request"] and preview["value"] == 0
    assert client.post("/api/weight-apply", json=apply_request(preview)).status_code == 200
    expected = np.arange(1, 25, dtype=np.float32).reshape(4, 6)
    expected[2, 3] = 0
    np.testing.assert_array_equal(client.app.state.lab.workspace.read_tensor("weight"), expected)


@pytest.mark.parametrize("change", [{"operation": "set"}, {"indices": []}, {"indices": [0, 0]}])
def test_window_rejects_cell_operations_and_indices(client, change):
    state = open_model(client)
    response = client.post("/api/weight-preview", json=request(state, **change))
    assert response.status_code == 400, response.text
    assert client.app.state.lab.workspace.revision == 0
