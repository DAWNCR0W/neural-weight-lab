import os
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

from neural_weight_lab import import_api
from neural_weight_lab.app import create_app


@pytest.fixture
def setup(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    source = models / "source.gguf"
    source.write_bytes(b"small quantized input")
    entered, release = threading.Event(), threading.Event()
    knobs = {"pause": False, "change_source": False}

    def planner(source, dtype):
        assert source.read_bytes() == b"small quantized input"
        return {"format": "gguf", "output_bytes": 128, "runnable": False, "warnings": ["Browse weights."]}

    def converter(source, destination, dtype, progress, cancel_check):
        assert not destination.exists()
        destination.mkdir()
        save_file({"model.weight": np.asarray([[1, 2, 3]], dtype=dtype)}, destination / "model.safetensors")
        progress(1, 2, "converting")
        if knobs["pause"]:
            entered.set()
            if not release.wait(timeout=10):
                raise TimeoutError("Test did not release the converter.")
        cancel_check()
        if knobs["change_source"]:
            source.write_bytes(b"source modified")
        progress(2, 2, "converting")
        return {"warnings": ["Browse weights."]}

    lookup = import_api._lookup

    def detect(path):
        if path.name.endswith(".gguf"):
            return "gguf", planner, converter, None
        if path != models and path.is_dir():
            return None, None, None, None
        return lookup(path)

    monkeypatch.setattr(import_api, "_lookup", detect)
    if hasattr(os, "symlink"):
        try:
            (models / "alias.gguf").symlink_to(source)
        except OSError:
            pass
    return models, source, knobs, entered, release


@pytest.fixture
def client(setup, tmp_path):
    models = setup[0]
    with TestClient(create_app(models, tmp_path / "workspace", allowed_hosts=["testserver"])) as browser:
        state = browser.get("/api/state").json()
        assert state["model"] is None
        browser.headers["X-NWL-Token"] = state["token"]
        yield browser


def _wait(client, identifier, expected):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        response = client.get(f"/api/import/jobs/{identifier}")
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] not in {"queued", "running"}:
            assert job["status"] == expected, job
            return job
        time.sleep(0.02)
    pytest.fail("The conversion job did not finish before the deadline.")


def test_import_catalog_plan_and_atomic_publication(client, setup):
    models, source, *_ = setup
    catalog = client.get("/api/import").json()
    assert [row["source"] for row in catalog["sources"]] == ["source.gguf"]
    payload = {"source": "source.gguf", "dtype": "float32"}
    plan = client.post("/api/import/plan", json=payload)
    assert plan.status_code == 200, plan.text
    preview = plan.json()
    assert preview["output_bytes"] == 128 and preview["can_convert"]
    response = client.post("/api/import", json={**payload, "destination": "Converted demo"})
    assert response.status_code == 202, response.text
    completed = _wait(client, response.json()["id"], "succeeded")
    assert completed["result"]["destination"] == "Converted demo"
    assert not completed["result"]["runnable"]
    assert completed["result"]["warnings"] == ["Browse weights."]
    assert completed["progress"]["phase"] == "completed"
    assert source.read_bytes() == b"small quantized input"
    assert not list(models.glob(".nwl-import-*"))
    with import_api.TensorWorkspace(models / "Converted demo") as workspace:
        assert workspace.list_tensors()[0]["dtype"] == "F32"
        assert workspace.list_tensors()[0]["editable"]
    visible = client.get("/api/models").json()["models"]
    assert {m["path"] for m in visible} == {"source.gguf", "Converted demo/model.safetensors"}


def test_model_library_has_consistent_relative_paths_for_all_sources(client, setup):
    models = setup[0]
    nested = models / "collection" / "local"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text("{}", encoding="utf-8")
    save_file({"model.weight": np.ones((2, 3), dtype="float32")}, nested / "model.safetensors")
    (nested / "local.gguf").write_bytes(b"small quantized input")
    save_file({"model.weight": np.ones((2, 3), dtype="float32")}, nested.parent / "single.safetensors")
    visible = client.get("/api/models").json()["models"]
    assert {m["path"] for m in visible} == {
        "source.gguf", "collection/local", "collection/local/local.gguf", "collection/single.safetensors"
    }
    for entry in visible:
        if entry["format"] != "GGUF":
            assert client.post("/api/models/check", json={"path": entry["path"]}).status_code == 200


def test_conversion_job_cancel_discards_staging_and_releases_reservation(client, setup):
    models, _, knobs, entered, release = setup
    knobs["pause"] = True
    payload = {"source": "source.gguf", "destination": "partly complete"}
    response = client.post("/api/import", json=payload)
    assert response.status_code == 202, response.text
    identifier = response.json()["id"]
    try:
        assert entered.wait(timeout=10)
        assert {m["path"] for m in client.get("/api/models").json()["models"]} == {"source.gguf"}
        state = client.get(f"/api/import/jobs/{identifier}").json()
        assert state["progress"]["completed_tasks"] == 1
        assert state["progress"]["phase"] == "converting"
        assert client.post("/api/import", json=payload).status_code == 409
        assert client.post(f"/api/import/jobs/{identifier}/cancel", json={}).status_code == 200
    finally:
        release.set()
    _wait(client, identifier, "cancelled")
    assert not list(models.glob(".nwl-import-*"))
    assert not (models / payload["destination"]).exists()
    knobs["pause"] = False
    retried = client.post("/api/import", json=payload)
    assert retried.status_code == 202, retried.text
    _wait(client, retried.json()["id"], "succeeded")


def test_plan_and_conversion_reject_unsafe_paths(client, setup, tmp_path, monkeypatch):
    models, _, *_ = setup
    for label in (str(tmp_path / "external"), "../external", "group/../external", "C:\\model.gguf", "./source.gguf"):
        assert client.post("/api/import/plan", json={"source": label}).status_code == 400
    for name in ("../external", "nested/weight", "hub", ".nwl-import-fake", "NUL.data"):
        response = client.post("/api/import", json={"source": "source.gguf", "destination": name})
        assert response.status_code == 400, name
    if (models / "alias.gguf").is_symlink():
        assert client.post("/api/import/plan", json={"source": "alias.gguf"}).status_code == 400

    occupied = models / "Taken"
    occupied.mkdir()
    response = client.post("/api/import", json={"source": "source.gguf", "destination": "taken"})
    assert response.status_code == 409
    assert occupied.is_dir()
    monkeypatch.setenv("NWL_IMPORT_MAX_OUTPUT_BYTES", "64")
    response = client.post("/api/import/plan", json={"source": "source.gguf"})
    assert response.status_code == 200, response.text
    assert not response.json()["can_convert"]
    assert "size limit" in response.json()["reason"]


def test_conversion_rejects_source_changes_and_late_destination_collision(setup, monkeypatch):
    models, source, knobs, *_ = setup
    request = import_api.ImportRequest(source=source.name, destination="collision")
    knobs["change_source"] = True
    with pytest.raises(ValueError, match="source checkpoint changed"):
        import_api.convert_import(models, request)
    assert not (models / "collision").exists()
    assert not list(models.glob(".nwl-import-*"))
    knobs["change_source"] = False
    source.write_bytes(b"small quantized input")

    publish = import_api._publish

    def collide(staged, destination):
        destination.mkdir()
        # A directory created after the last availability check is preserved,
        # including if it is empty and POSIX rename would normally replace it.
        publish(staged, destination)

    monkeypatch.setattr(import_api, "_publish", collide)
    with pytest.raises(FileExistsError):
        import_api.convert_import(models, request)
    assert list((models / "collision").iterdir()) == []
    assert not list(models.glob(".nwl-import-*"))
