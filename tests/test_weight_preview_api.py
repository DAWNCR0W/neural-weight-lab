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


@pytest.mark.parametrize("operation", ["set", "scale", "add"])
@pytest.mark.parametrize("apply", [False, True])
def test_missing_operand_never_defaults_to_a_destructive_edit(client, operation, apply):
    state = open_model(client)
    payload = request(state, scope="cell", indices=[0, 0], operation=operation, value=0)
    endpoint = "/api/weight-preview"
    if apply:
        result = client.post(endpoint, json=payload)
        assert result.status_code == 200, result.text
        payload = apply_request(result.json())
        endpoint = "/api/weight-apply"
    del payload["value"]
    response = client.post(endpoint, json=payload)
    assert response.status_code == 422, response.text
    workspace = client.app.state.lab.workspace
    assert workspace.revision == 0 and workspace.history() == []
    np.testing.assert_array_equal(workspace.read_tensor("weight"), np.arange(1, 25).reshape(4, 6))


@pytest.mark.parametrize("operation", ["scale", "add"])
def test_advanced_transform_also_requires_its_operand(client, operation):
    open_model(client)
    response = client.post("/api/transform", json={"tensor": "weight", "operation": operation, "revision": 0})
    assert response.status_code == 422, response.text
    assert client.app.state.lab.workspace.revision == 0


@pytest.mark.parametrize("operation", [[], {}, None])
def test_unstructured_operation_is_a_validation_error(client, operation):
    state = open_model(client)
    response = client.post("/api/weight-preview", json=request(state, operation=operation))
    assert response.status_code == 422, response.text
    assert client.app.state.lab.workspace.revision == 0


@pytest.mark.parametrize("value,status", [
    (True, 422), (None, 422), (float("nan"), 400), (float("inf"), 400), (-float("inf"), 400),
])
@pytest.mark.parametrize("apply", [False, True])
def test_invalid_numeric_operands_are_rejected_without_edits(client, value, status, apply):
    state = open_model(client)
    payload = request(state)
    endpoint = "/api/weight-preview"
    if apply:
        payload = apply_request(client.post(endpoint, json=payload).json())
        endpoint = "/api/weight-apply"
    payload["value"] = value
    response = client.post(endpoint, content=json.dumps(payload), headers={"Content-Type": "application/json"})
    assert response.status_code == status, response.text
    assert response.json()["detail"]
    workspace = client.app.state.lab.workspace
    assert workspace.revision == 0 and workspace.history() == []


def test_new_invalid_template_directory_invalidates_unchanged_signature(client):
    state = open_model(client)
    preview = client.post("/api/weight-preview", json=request(state)).json()
    runtime = client.app.state.lab.runtime
    (runtime.directory / "additional_chat_templates").write_text("not a directory", encoding="utf-8")
    assert runtime._metadata_signature() == runtime._metadata
    assert runtime._chat_template_assets_error and runtime._initial_chat_template_assets_error is None
    for endpoint, payload in (("/api/weight-preview", request(state)), ("/api/weight-apply", apply_request(preview))):
        response = client.post(endpoint, json=payload)
        assert response.status_code == 400 and "metadata changed" in response.json()["detail"]
    assert runtime.workspace.revision == 0 and runtime.workspace.history() == []


def test_tokenizer_inspection_error_change_is_not_hidden_by_same_signature(client, monkeypatch):
    directory = client.app.state.lab.models_dir / "first"
    config = directory / "tokenizer_config.json"
    config.write_text("{}", encoding="utf-8")
    state = open_model(client)
    preview = client.post("/api/weight-preview", json=request(state)).json()
    runtime = client.app.state.lab.runtime
    inspect_signature = runtime._metadata_signature
    config.write_text("[]", encoding="utf-8")

    def same_signature():
        inspect_signature()
        assert runtime._tokenizer_assets_error
        return runtime._metadata.copy()

    monkeypatch.setattr(runtime, "_metadata_signature", same_signature)
    for endpoint, payload in (("/api/weight-preview", request(state)), ("/api/weight-apply", apply_request(preview))):
        response = client.post(endpoint, json=payload)
        assert response.status_code == 400 and "metadata changed" in response.json()["detail"]
    assert runtime.workspace.revision == 0 and runtime.workspace.history() == []


def test_unchanged_invalid_template_assets_keep_numeric_inspection_available(client):
    directory = client.app.state.lab.models_dir / "first"
    (directory / "additional_chat_templates").write_text("not a directory", encoding="utf-8")
    state = open_model(client)
    runtime = client.app.state.lab.runtime
    assert runtime._initial_chat_template_assets_error
    response = client.post("/api/weight-preview", json=request(state))
    assert response.status_code == 200, response.text
    applied = client.post("/api/weight-apply", json=apply_request(response.json()))
    assert applied.status_code == 200 and applied.json()["changes"] == 4
    assert runtime.model is None


@pytest.mark.parametrize("apply", [False, True])
def test_metadata_changed_during_planning_rejects_the_entire_request(client, monkeypatch, apply):
    state = open_model(client)
    runtime = client.app.state.lab.runtime
    workspace = runtime.workspace
    payload = request(state)
    endpoint = "/api/weight-preview"
    if apply:
        payload = apply_request(client.post(endpoint, json=payload).json())
        endpoint = "/api/weight-apply"
    cast = workspace._cast
    changed = False

    def change_metadata(spec, value):
        nonlocal changed
        result = cast(spec, value)
        if not changed:
            changed = True
            (runtime.directory / "additional_chat_templates").write_text("not a directory", encoding="utf-8")
        return result

    monkeypatch.setattr(workspace, "_cast", change_metadata)
    response = client.post(endpoint, json=payload)
    assert response.status_code == 400 and "metadata changed" in response.json()["detail"]
    assert changed and workspace.revision == 0 and workspace.history() == []
    np.testing.assert_array_equal(workspace.read_tensor("weight"), np.arange(1, 25).reshape(4, 6))


def test_apply_checks_metadata_after_the_preview_identity_comparison(client, monkeypatch):
    import neural_weight_lab.weight_preview as module

    state = open_model(client)
    payload = apply_request(client.post("/api/weight-preview", json=request(state)).json())
    runtime = client.app.state.lab.runtime
    compare_digest = module.hmac.compare_digest

    def change_after_comparison(left, right):
        result = compare_digest(left, right)
        (runtime.directory / "additional_chat_templates").write_text("not a directory", encoding="utf-8")
        return result

    monkeypatch.setattr(module.hmac, "compare_digest", change_after_comparison)
    response = client.post("/api/weight-apply", json=payload)
    assert response.status_code == 400 and "metadata changed" in response.json()["detail"]
    assert runtime.workspace.revision == 0 and runtime.workspace.history() == []


def test_summary_failure_after_apply_preserves_the_committed_result(client, monkeypatch):
    state = open_model(client)
    preview = client.post("/api/weight-preview", json=request(state)).json()
    workspace = client.app.state.lab.workspace

    def unavailable_summary():
        assert workspace.revision == 1
        raise ValueError("Checkpoint changed before the follow-up summary")

    monkeypatch.setattr(workspace, "summary", unavailable_summary)
    response = client.post("/api/weight-apply", json=apply_request(preview))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["revision"] == 1 and result["changes"] == 4 and result["session_id"] == state["session_id"]
    assert result["applied_preview_id"] == preview["preview_id"]
    assert result["model"] is None and result["state_refresh_required"] is True
    assert "succeeded" in result["warning"] and "Checkpoint changed" in result["model_state_error"]
    assert workspace.revision == 1 and len(workspace.history()) == 1
    for sample in preview["samples"]:
        assert workspace.read_tensor("weight")[tuple(sample["indices"])] == sample["after"]


@pytest.mark.parametrize("endpoint", ["/api/undo", "/api/redo"])
@pytest.mark.parametrize("payload", [
    {"session_id": "a"}, {"revision": 0}, {"session_id": None, "revision": None},
    {"session_id": "a", "revision": True}, {"session_id": "a", "revision": "0"},
    {"session_id": 1, "revision": 0}, {"session_id": "a", "revision": -1},
])
def test_history_context_is_complete_and_strict(client, endpoint, payload):
    open_model(client)
    response = client.post(endpoint, json=payload)
    assert response.status_code == 422, response.text
    assert client.app.state.lab.workspace.revision == 0


def test_history_guards_reject_reopened_sessions_and_stale_revisions(client):
    first = open_model(client)
    preview = client.post("/api/weight-preview", json=request(first)).json()
    assert client.post("/api/weight-apply", json=apply_request(preview)).status_code == 200
    stale = {"session_id": first["session_id"], "revision": 1}
    second = open_model(client)
    preview = client.post("/api/weight-preview", json=request(second)).json()
    assert client.post("/api/weight-apply", json=apply_request(preview)).status_code == 200
    workspace = client.app.state.lab.workspace
    edited = workspace.read_tensor("weight").copy()
    assert client.post("/api/undo", json=stale).status_code == 409
    assert workspace.revision == 1 and len(workspace.history()) == 1
    np.testing.assert_array_equal(workspace.read_tensor("weight"), edited)
    context = {"session_id": second["session_id"], "revision": 1}
    undone = client.post("/api/undo", json=context)
    assert undone.status_code == 200 and undone.json()["revision"] == 2
    assert client.post("/api/redo", json=context).status_code == 409
    context["revision"] = 2
    redone = client.post("/api/redo", json=context)
    assert redone.status_code == 200 and redone.json()["revision"] == 3
    assert client.post("/api/undo", json=context).status_code == 409
    assert workspace.revision == 3
    np.testing.assert_array_equal(workspace.read_tensor("weight"), edited)
