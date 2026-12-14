"""HTTP boundaries and end-to-end editing evidence, using real tensors."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import load_file, save_file

from neural_weight_lab.app import create_app


@pytest.fixture
def client(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    save_file({"layer.weight": np.arange(24, dtype=np.float32).reshape(4, 6)}, str(models / "sample.safetensors"))
    app = create_app(models, tmp_path / "work", allowed_hosts=["testserver", "localhost"])
    with TestClient(app) as c:
        token = c.get("/api/state").json()["token"]
        c.headers["X-NWL-Token"] = token
        yield c


def open_sample(client):
    response = client.post("/api/open", json={"path": "sample.safetensors"})
    assert response.status_code == 200, response.text
    return response.json()


def test_unopened_api_and_host_boundary(client):
    assert client.get("/api/tensors").status_code == 409
    assert client.get("/api/state", headers={"Host": "attacker.example"}).status_code == 400
    assert client.get("/api/state", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.get("/api/state", headers={"Origin": "https://attacker.example"}).status_code == 403
    assert client.post("/api/open", json={"path": "sample.safetensors"}, headers={"X-NWL-Token": "bad"}).status_code == 403


def test_model_traversal_and_absolute_paths_are_rejected(client):
    for path in ("../outside.safetensors", "/etc/passwd"):
        result = client.post("/api/open", json={"path": path})
        assert result.status_code == 400
    assert client.post("/api/open", json={"path": "missing.safetensors"}).status_code == 404


def test_real_edit_undo_redo_patch_and_export(client):
    state = open_sample(client)
    revision = state["model"]["revision"]
    assert client.get("/api/models").json()["models"][0]["path"] == "sample.safetensors"
    result = client.post("/api/edit", json={"tensor": "layer.weight", "indices": [1, 2], "value": 0.125, "revision": revision})
    assert result.status_code == 200, result.text
    current = client.get("/api/tensor", params={"name": "layer.weight"}).json()
    assert current["values"][1][2] == 0.125
    assert current["original_values"][1][2] == 8
    assert client.post("/api/edit", json={"tensor": "layer.weight", "indices": [0, 0], "value": 99, "revision": revision}).status_code == 400
    assert client.post("/api/undo", json={}).status_code == 200
    assert client.get("/api/tensor", params={"name": "layer.weight"}).json()["values"][1][2] == 8
    assert client.post("/api/redo", json={}).status_code == 200
    patch = client.get("/api/patch")
    assert patch.status_code == 200
    assert "attachment" in patch.headers["content-disposition"]
    original = client.app.state.lab.models_dir / "sample.safetensors"
    assert load_file(str(original))["layer.weight"][1, 2] == 8
    exported = client.post("/api/export", json={"name": "edited.safetensors"})
    assert exported.status_code == 200, exported.text
    new_path = client.app.state.lab.exports_dir / "edited.safetensors"
    assert load_file(str(new_path))["layer.weight"][1, 2] == 0.125
    assert client.post("/api/export", json={"name": "edited.safetensors"}).status_code == 409
    assert client.post("/api/export", json={"name": "../overwrite"}).status_code == 400


def test_bad_values_and_unknown_fields_rejected(client):
    state = open_sample(client)
    payload = {"tensor": "layer.weight", "indices": [-1, 0], "value": 1, "revision": state["model"]["revision"]}
    assert client.post("/api/edit", json=payload).status_code == 422
    payload["indices"] = [0, 0]
    payload["value"] = "nan"
    assert client.post("/api/edit", json=payload).status_code == 422
    payload["value"] = 1
    payload["execute"] = "unexpected"
    assert client.post("/api/edit", json=payload).status_code == 422


def test_matrix_view_bounds(client):
    open_sample(client)
    assert client.get("/api/tensor", params={"name": "layer.weight", "rows": 100000}).status_code == 422
    assert client.get("/api/tensor", params={"name": "layer.weight", "row": -1}).status_code == 422


def test_failed_open_preserves_current_workspace(client):
    initial = open_sample(client)
    client.post("/api/open", json={"path": "missing.safetensors"})
    assert client.get("/api/state").json()["session_id"] == initial["session_id"]


def test_empty_model_context_prevents_a_second_tab_from_replacing_the_first_open(client):
    empty = {"session_id": None, "revision": None}
    request = {"path": "sample.safetensors", **empty}
    opened = client.post("/api/open", json=request)
    assert opened.status_code == 200, opened.text
    assert client.post("/api/open", json=request).status_code == 409
    assert client.post("/api/demo", json=empty).status_code == 409
    assert client.get("/api/state").json()["session_id"] == opened.json()["session_id"]
    assert not (client.app.state.lab.models_dir / "tiny-demo").exists()


@pytest.mark.parametrize("replace_checkpoint", [False, True], ids=["new-revision", "new-session"])
def test_model_context_rejects_edits_saves_and_switches_from_a_stale_tab(client, replace_checkpoint):
    first = open_sample(client)
    initial = {"session_id": first["session_id"], "revision": 0}
    edit = {"tensor": "layer.weight", "indices": [1, 2], "value": 0.125}
    assert client.post("/api/edit", json={**edit, **initial}).status_code == 200
    revision_one = {**initial, "revision": 1}
    patch = client.get("/api/patch", params=revision_one)
    assert patch.status_code == 200, patch.text
    assert patch.json()["edits"]

    active = first
    if replace_checkpoint:
        reopened = client.post("/api/open", json={"path": "sample.safetensors", **revision_one})
        assert reopened.status_code == 200, reopened.text
        active = reopened.json()
    current = {"session_id": active["session_id"], "revision": 0 if replace_checkpoint else 1}

    for endpoint, payload in (
        ("edit", edit),
        ("transform", {"tensor": "layer.weight", "operation": "add", "value": 5}),
        ("patch", {"patch": patch.json()}),
        ("export", {"name": "stale.safetensors"}),
        ("open", {"path": "sample.safetensors"}),
        ("demo", {}),
    ):
        rejected = client.post(f"/api/{endpoint}", json={**payload, **initial})
        assert rejected.status_code == 409, (endpoint, rejected.text)
        assert "Refresh the workspace" in rejected.json()["detail"]
    assert client.get("/api/patch", params=initial).status_code == 409
    assert not (client.app.state.lab.exports_dir / "stale.safetensors").exists()

    final = client.get("/api/state").json()
    assert (final["session_id"], final["model"]["revision"]) == (current["session_id"], current["revision"])
    exported = client.post("/api/export", json={"name": "current.safetensors", **current})
    assert exported.status_code == 200, exported.text
    saved = client.app.state.lab.exports_dir / "current.safetensors"
    assert load_file(str(saved))["layer.weight"][1, 2] == (8 if replace_checkpoint else 0.125)


@pytest.mark.parametrize("partial", [{"session_id": "current"}, {"revision": 0},
                                     {"session_id": None, "revision": 0}])
def test_model_context_rejects_a_partial_guard(client, partial):
    opened = open_sample(client)
    denied = client.post("/api/export", json={"name": "partial.safetensors", **partial})
    assert denied.status_code == 422, denied.text
    query = {key: value for key, value in partial.items() if value is not None}
    assert client.get("/api/patch", params=query).status_code == 422
    assert client.get("/api/state").json()["session_id"] == opened["session_id"]


def test_experiment_evidence_persists_across_restart(client):
    pytest.importorskip("torch")
    demo = client.post("/api/demo", json={})
    assert demo.status_code == 200, demo.text
    response = client.post("/api/evaluate", json={"examples": [{"prompt": "hello", "target": " world", "group": "greeting"}]})
    assert response.status_code == 200, response.text
    experiment_id = response.json()["experiment_id"]
    records = client.get("/api/experiments").json()["experiments"]
    assert records[0]["id"] == experiment_id
    assert records[0]["inputs"]["examples"][0]["target"] == " world"
    snapshot_id = records[0]["weight_snapshot_sha256"]
    snapshot = client.get(f"/api/snapshots/{snapshot_id}")
    assert snapshot.status_code == 200
    assert snapshot.json()["base"] == records[0]["base_fingerprint"]
    lab = client.app.state.lab
    with TestClient(create_app(lab.models_dir, lab.work_dir, allowed_hosts=["testserver"])) as restarted:
        records = restarted.get("/api/experiments").json()["experiments"]
        assert records[0]["id"] == experiment_id
        assert restarted.get("/api/state").json()["model"] is None


def test_repository_does_not_need_research_for_static_assets(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert client.get("/api/state").headers["cache-control"] == "no-store"


def test_oversize_request_is_rejected_before_json_parse(client):
    response = client.post("/api/open", content=b"{}", headers={"Content-Type": "application/json", "Content-Length": str(9 * 1024 * 1024)})
    assert response.status_code == 413


def test_dangling_export_symlink_cannot_escape(client, tmp_path):
    open_sample(client)
    link = client.app.state.lab.exports_dir / "outside.safetensors"
    try:
        link.symlink_to(tmp_path / "outside.safetensors")
    except OSError:
        pytest.skip("Symlink creation is unavailable on this platform")
    response = client.post("/api/export", json={"name": "outside.safetensors"})
    assert response.status_code == 400
    assert not (tmp_path / "outside.safetensors").exists()
