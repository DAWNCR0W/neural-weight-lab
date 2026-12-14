"""Saved-result listing and single-record retrieval."""

import json
import os
from pathlib import Path

from fastapi.testclient import TestClient

from neural_weight_lab.app import MAX_EXPERIMENT_BYTES, create_app


def test_summary_omits_large_data_and_reuses_unchanged_file_metadata(tmp_path, monkeypatch):
    app = create_app(tmp_path / "models", tmp_path / "work", allowed_hosts=["testserver"])
    journal = tmp_path / "work" / "experiments"
    record_id = "a" * 32
    path = journal / f"2026-12-14T00-01-00_{record_id}.json"
    record = {
        "id": record_id,
        "kind": "sensitivity",
        "created_at": "2026-12-14T00:01:00+00:00",
        "checkpoint": "small/demo",
        "session_id": "demo-session",
        "model_revision": 7,
        "weight_snapshot_sha256": "f" * 64,
        "inputs": {"prompt": "long input\n" * 10_000},
        "result": {"actual_change": 0.125, "measured_values": [0, 1, 2]},
        "app_version": "0.9.0",
    }
    original = json.dumps(record, indent=2).encode()
    path.write_bytes(original)
    observed = []
    read_text = Path.read_text

    def track_read(self, *args, **kwargs):
        if self == path:
            observed.append(self)
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", track_read)
    with TestClient(app) as client:
        first = client.get("/api/experiments", params={"view": "summary"}).json()["experiments"]
        assert len(first) == 1
        assert first[0] == {**{key: value for key, value in record.items() if key not in {"inputs", "result"}},
                            "result": {"actual_change": 0.125}}
        assert client.get("/api/experiments?view=summary").json()["experiments"] == first
        assert observed == [path]

        detail = client.get(f"/api/experiments/{record_id}")
        assert detail.content == original
        assert detail.json() == record
        assert "content-disposition" not in detail.headers
        downloaded = client.get(f"/api/experiments/{record_id}?download=true")
        assert downloaded.content == original
        assert downloaded.headers["content-disposition"] == f'attachment; filename="neural-weight-lab-experiment-{record_id}.json"'
        assert client.get("/api/experiments").json()["experiments"] == [record]
        assert client.get("/api/experiments/export").json()["experiments"] == [record]

        before = path.stat()
        path.write_text(json.dumps({**record, "model_revision": 8}), encoding="utf-8")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        assert client.get("/api/experiments?view=summary").json()["experiments"][0]["model_revision"] == 8
        path.unlink()
        assert client.get("/api/experiments?view=summary").json()["experiments"] == []


def test_single_record_rejects_absent_oversize_and_invalid_identifiers(tmp_path):
    app = create_app(tmp_path / "models", tmp_path / "work", allowed_hosts=["testserver"])
    journal = tmp_path / "work" / "experiments"
    with (journal / f"oversize_{'b' * 32}.json").open("wb") as file:
        file.truncate(MAX_EXPERIMENT_BYTES + 1)
    with TestClient(app) as client:
        assert client.get("/api/experiments/invalid").status_code == 404
        for record_id in ("b" * 32, "c" * 32):
            assert client.get(f"/api/experiments/{record_id}").status_code == 404
        assert client.get("/api/experiments?view=summary").json()["experiments"] == []
