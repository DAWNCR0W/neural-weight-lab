"""Exercise pinned Hub downloads, cancellation and reversible cache management offline."""
from contextlib import contextmanager
import hashlib
import json
import threading
import time
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save

from neural_weight_lab import hub_api, import_api
from neural_weight_lab.app import create_app

_REPO = "org/example"
_COMMIT = "a" * 40


def _bytes(value):
    return json.dumps(value).encode()


class Remote:
    def __init__(self):
        self.files = {
            "config.json": b"{}",
            "tokenizer.json": b"{}",
            "model.safetensors.index.json": _bytes({"weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "weights/model-00002-of-00002.safetensors",
            }}),
            "model-00001-of-00002.safetensors": save({"a": np.array([1.0], dtype=np.float32)}),
            "weights/model-00002-of-00002.safetensors": save({"b": np.array([2.0], dtype=np.float32)}),
            "pytorch_model.bin": b"skipped",
            "custom_model.py": b"skipped",
            "other.safetensors": b"skipped additional weight file",
        }
        self.gated = False
        self.private = False
        self.calls = []
        self.block_on = None
        self.mismatch = None
        self.entered = threading.Event()
        self.proceed = threading.Event()

    def info(self, repo, revision, token):
        self.calls.append(("info", repo, revision, token))
        return {"id": repo, "sha": _COMMIT, "gated": self.gated, "private": self.private,
                "siblings": [{"rfilename": name, "size": len(contents),
                              "lfs": {"sha256": hashlib.sha256(contents).hexdigest()}}
                             for name, contents in self.files.items()]}

    @contextmanager
    def response(self, url, token, *, method="GET", stop_at_file_redirect=False):
        tail = unquote(urlsplit(url).path.split("/resolve/")[1])
        commit, name = tail.split("/", 1)
        self.calls.append((method, commit, name, token))
        if commit != _COMMIT or name not in self.files:
            pytest.fail("A download escaped its pinned manifest")
        body = self.files[name]
        remote = self

        class Response:
            headers = {"Content-Length": str(len(body))}

            def iter_content(self, size):
                if name == remote.block_on:
                    yield body[:1]
                    remote.entered.set()
                    assert remote.proceed.wait(6), "Cancellation test did not release the stream"
                    yield body[1:]
                elif name == remote.mismatch:
                    yield b"0" + body[1:]
                else:
                    yield body

        yield Response()


@pytest.fixture
def library(tmp_path, monkeypatch):
    remote = Remote()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(hub_api, "_model_info", remote.info)
    monkeypatch.setattr(hub_api, "_response", remote.response)
    models = tmp_path / "models"
    app = create_app(models, tmp_path / "work", allowed_hosts=["testserver"])
    with TestClient(app) as client:
        client.headers["X-NWL-Token"] = client.get("/api/session").json()["token"]
        yield client, models, remote


def _plan(client, **extras):
    response = client.post("/api/hub/plan", json={"repo_id": _REPO, **extras})
    assert response.status_code == 200, response.text
    return response.json()


def _post(client, path, payload, status=200, **kwargs):
    response = client.post(path, json=payload, **kwargs)
    assert response.status_code == status, response.text
    return response.json()


def _wait(client, job_id, status):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        response = client.get(f"/api/hub/jobs/{job_id}")
        assert response.status_code == 200, response.text
        job = response.json()["job"]
        if job["status"] not in {"queued", "running"}:
            assert job["status"] == status, job
            return job
        time.sleep(0.01)
    pytest.fail("The local Hub job did not finish before the deadline")


def test_sharded_plan_pins_files_and_trash_preserves_open_models(library):
    client, models, remote = library
    # Local user checkpoints never qualify as managed downloads.
    local = models / "untouched.safetensors"
    local.write_bytes(save({"user": np.array([1], dtype=np.float32)}))
    plan = _plan(client, revision="feature/topic")
    assert plan["ready"] and plan["commit"] == _COMMIT and plan["kind"] == "safetensors"
    assert plan["destination"].startswith("hub/")
    names = {item["path"] for item in plan["files"]}
    assert names == {"config.json", "tokenizer.json", "model.safetensors.index.json",
                     "model-00001-of-00002.safetensors", "weights/model-00002-of-00002.safetensors"}
    assert plan["bytes"] == sum(len(remote.files[name]) for name in names)
    assert remote.calls[0] == ("info", _REPO, "feature/topic", None)

    token = "hf_test_only"
    queued = _post(client, "/api/hub/download", {"plan_id": plan["plan_id"]}, status=202,
                   headers={"X-HF-Token": token})["job"]
    completed = _wait(client, queued["id"], "succeeded")
    assert completed["files_total"] == completed["files_done"] == 5
    assert completed["bytes_done"] == completed["bytes_total"] == plan["bytes"]
    destination = models / plan["destination"]
    assert all((destination / name).read_bytes() == remote.files[name] for name in names)
    assert not (destination / "pytorch_model.bin").exists()
    assert not (destination / "custom_model.py").exists()
    assert not (destination / "other.safetensors").exists()
    assert token not in (destination / ".nwl-hub.json").read_text(encoding="utf-8")
    assert token not in client.get("/api/hub/jobs").text
    assert token not in client.get("/api/hub/library").text
    assert not list((models / ".nwl-hub-staging").iterdir())
    assert _plan(client)["installed"]
    _post(client, "/api/hub/download", {"plan_id": plan["plan_id"]}, status=409)
    listed = client.get("/api/models").json()["models"]
    assert plan["destination"].replace("\\", "/") in {
        item["path"].replace("\\", "/") for item in listed
    }

    _post(client, "/api/open", {"path": plan["destination"]})
    _post(client, "/api/hub/trash", {"path": plan["destination"]}, status=409)
    _post(client, "/api/hub/trash", {"path": "untouched.safetensors"}, status=400)
    _post(client, "/api/open", {"path": "untouched.safetensors"})
    deleted = _post(client, "/api/hub/trash", {"path": plan["destination"]})["model"]
    assert deleted["trashed"] and not destination.exists() and local.is_file()
    assert _plan(client)["in_trash"]
    assert client.get("/api/hub/library").json()["models"] == [deleted]
    restored = _post(client, "/api/hub/restore", {"trash_id": deleted["trash_id"]})["model"]
    assert not restored["trashed"] and (destination / "config.json").is_file()


def test_cancel_reports_progress_blocks_overlap_and_cleans_partial_data(library):
    client, models, remote = library
    plan = _plan(client)
    remote.block_on = "model-00001-of-00002.safetensors"
    queued = _post(client, "/api/hub/download", {"plan_id": plan["plan_id"]}, status=202)["job"]
    try:
        assert remote.entered.wait(4), "Download did not reach the first shard"
        active = client.get(f"/api/hub/jobs/{queued['id']}").json()["job"]
        assert active["status"] == "running" and active["files_done"] == 1
        assert 0 < active["bytes_done"] < active["bytes_total"]
        assert not (models / plan["destination"]).exists()
        _post(client, "/api/hub/download", {"plan_id": plan["plan_id"]}, status=409)
        assert _post(client, f"/api/hub/jobs/{queued['id']}/cancel", {})["job"]["cancel_requested"]
    finally:
        remote.proceed.set()
    _wait(client, queued["id"], "cancelled")
    assert not (models / plan["destination"]).exists()
    assert not list((models / ".nwl-hub-staging").iterdir())


def test_invalid_index_and_failed_checksum_never_publish(library):
    client, models, remote = library
    index = "model.safetensors.index.json"
    original = remote.files[index]
    remote.files[index] = _bytes({"weight_map": {"a": "../../bad.safetensors"}})
    _post(client, "/api/hub/plan", {"repo_id": _REPO}, status=422)
    _post(client, "/api/hub/plan", {"repo_id": "../outside"}, status=400)
    _post(client, "/api/hub/plan", {"repo_id": _REPO, "revision": "refs/../main"}, status=400)
    _post(client, "/api/hub/restore", {"trash_id": "../../outside"}, status=422)
    remote.files[index] = original
    remote.mismatch = "model-00001-of-00002.safetensors"
    plan = _plan(client)
    job = _post(client, "/api/hub/download", {"plan_id": plan["plan_id"]}, status=202)["job"]
    failed = _wait(client, job["id"], "failed")
    assert "checksum" in failed["error"].lower()
    assert not (models / plan["destination"]).exists()
    assert not list((models / ".nwl-hub-staging").iterdir())


def test_gated_split_gguf_requires_token_and_restores_manifest(library):
    client, models, remote = library
    remote.gated = "manual"
    gguf = b"GGUF\x03\x00\x00\x00" + bytes(16)
    first, second = "model-q4-00001-of-00002.gguf", "model-q4-00002-of-00002.gguf"
    remote.files = {first: gguf, second: gguf, "unselected-q8.gguf": gguf}
    masked = _plan(client, gguf_file=second)
    assert not masked["ready"] and masked["requires_token"] and masked["plan_id"] is None
    headers = {"X-HF-Token": "hf_read_token"}
    ready = _post(client, "/api/hub/plan", {"repo_id": _REPO, "gguf_file": second}, headers=headers)
    assert ready["kind"] == "gguf" and ready["ready"] and ready["gguf_file"] == first
    assert [item["path"] for item in ready["files"]] == [first, second]
    assert ("HEAD", _COMMIT, first, "hf_read_token") in remote.calls
    _post(client, "/api/hub/download", {"plan_id": ready["plan_id"]}, status=403)
    job = _post(client, "/api/hub/download", {"plan_id": ready["plan_id"]}, status=202, headers=headers)["job"]
    assert _wait(client, job["id"], "succeeded")["gguf_file"] == first
    assert {file.name for file in (models / ready["destination"]).iterdir()} == {
        first, second, ".nwl-hub.json",
    }


def test_trash_preserves_source_of_queued_and_running_conversion(library, monkeypatch):
    client, models, remote = library
    gguf = b"GGUF\x03\x00\x00\x00" + bytes(16)
    remote.files = {"model.gguf": gguf}
    (models / "unrelated.gguf").write_bytes(gguf)
    plan = _plan(client, gguf_file="model.gguf")
    download = _post(client, "/api/hub/download", {"plan_id": plan["plan_id"]}, status=202)["job"]
    _wait(client, download["id"], "succeeded")
    managed_source = f"{plan['destination']}/model.gguf"

    first_entered, first_release = threading.Event(), threading.Event()
    managed_entered, managed_release = threading.Event(), threading.Event()

    def pause_conversion(root, request, progress, check):
        entered, release = (
            (managed_entered, managed_release) if request.source == managed_source else (first_entered, first_release)
        )
        entered.set()
        assert release.wait(8), "The test did not release the conversion"
        check()
        assert (root / request.source).read_bytes() == gguf
        return {}

    monkeypatch.setattr(import_api, "convert_import", pause_conversion)
    _post(client, "/api/import", {"source": "unrelated.gguf", "destination": "unrelated-output"}, status=202)
    try:
        assert first_entered.wait(4)
        pending = _post(client, "/api/import", {"source": managed_source, "destination": "managed-output"},
                        status=202)
        assert pending["status"] == "queued"
        request = {"path": plan["destination"]}
        queued_error = _post(client, "/api/hub/trash", request, status=409)
        assert "conversion" in queued_error["detail"]

        first_release.set()
        assert managed_entered.wait(4)
        running_error = _post(client, "/api/hub/trash", request, status=409)
        assert "conversion" in running_error["detail"]
        assert (models / managed_source).is_file()
    finally:
        first_release.set()
        managed_release.set()

    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        job = client.get(f"/api/import/jobs/{pending['id']}").json()
        if job["status"] not in {"queued", "running"}:
            assert job["status"] == "succeeded", job
            break
        time.sleep(0.01)
    else:
        pytest.fail("Conversion did not finish after the stream was released")
    assert _post(client, "/api/hub/trash", request)["model"]["trashed"]
    assert not (models / managed_source).exists()


def test_insufficient_space_never_enables_download(library, monkeypatch):
    client, _, _ = library
    from collections import namedtuple

    usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(hub_api.shutil, "disk_usage", lambda path: usage(1, 1, 0))
    plan = _plan(client)
    assert not plan["ready"] and plan["plan_id"] is None
    assert "space" in plan["reason"]


def test_redirect_does_not_forward_credentials_to_cdn_or_unsafe_host(monkeypatch):
    requests = pytest.importorskip("requests")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    seen = []
    redirect = "https://cdn.hf.co/model"

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        @contextmanager
        def request(self, method, url, **kwargs):
            seen.append((url, kwargs["headers"]))
            response = requests.Response()
            response.status_code = 302 if url.startswith("https://huggingface.co/") else 200
            response.headers["Location"] = redirect
            yield response

    monkeypatch.setattr(requests, "Session", Session)
    with hub_api._response("https://huggingface.co/model", "hf_test_only") as response:
        assert response.status_code == 200
    assert seen[0][1]["Authorization"] == "Bearer hf_test_only"
    assert "Authorization" not in seen[1][1]
    redirect = "https://localhost/internal"
    with pytest.raises(hub_api.HubFailure, match="unsupported file host"):
        with hub_api._response("https://huggingface.co/model", "hf_test_only"):
            pytest.fail("The private address should not be reached")
    assert len(seen) == 3
