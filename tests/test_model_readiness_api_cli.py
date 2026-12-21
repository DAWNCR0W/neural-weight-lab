"""Real model checks, non-mutating previews, and machine-readable CLI outcomes."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import load_file, save_file

from neural_weight_lab.app import create_app
from neural_weight_lab.cli import main
from neural_weight_lab.runtime import ResearchRuntime, create_demo


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("readiness-models")
    create_demo(root / "tiny-demo")
    save_file({"layer.weight": np.ones((2, 3), dtype="float32")}, str(root / "inspection.safetensors"))
    broken = root / "incomplete-demo"
    broken.mkdir()
    (broken / "nwl_model.json").write_bytes((root / "tiny-demo/nwl_model.json").read_bytes())
    tensors = load_file(str(root / "tiny-demo/model.safetensors"))
    del tensors["head.weight"]
    save_file(tensors, str(broken / "model.safetensors"))
    return root


@pytest.fixture
def client(models, tmp_path):
    app = create_app(models, tmp_path / "work", preload_demo=True, allowed_hosts=["testserver"])
    with TestClient(app) as client:
        client.headers["X-NWL-Token"] = client.get("/api/session").json()["token"]
        yield client


def check_job(client):
    state = client.get("/api/state").json()
    response = client.post("/api/jobs", json={"kind": "runtime_check", "payload": {},
        "session_id": state["session_id"], "revision": state["model"]["revision"]})
    assert response.status_code == 202, response.text
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = client.get("/api/jobs/" + response.json()["id"]).json()
        if job["status"] not in {"queued", "running"}:
            return job
        time.sleep(0.01)
    raise AssertionError("Runtime verification timed out")


def test_model_preview_does_not_load_or_replace_edited_session(client, monkeypatch):
    lab = client.app.state.lab
    lab.workspace.edit("head.weight", [0, 0], 0.125, 0)
    before = lab.state()
    patch = lab.workspace.patch()

    def forbidden_load(*_args, **_kwargs):
        raise AssertionError("Metadata preview must not load a model")

    monkeypatch.setattr(ResearchRuntime, "_ensure_model", forbidden_load)
    response = client.post("/api/models/check", json={"path": "inspection.safetensors"})
    assert response.status_code == 200, response.text
    report = response.json()["compatibility"]
    assert report["status"] == "inspection_only" and report["blockers"]
    assert lab.runtime.model is None
    assert lab.session_id == before["session_id"]
    assert lab.workspace.summary() == before["model"]
    assert lab.workspace.patch()["edits"] == patch["edits"]
    assert client.get("/api/experiments").json()["experiments"] == []


@pytest.mark.parametrize("path", ["../outside.safetensors", "/outside.safetensors"])
def test_model_preview_keeps_models_directory_boundary(client, path):
    assert client.post("/api/models/check", json={"path": path}).status_code == 400
    assert client.get("/api/state").json()["model"]["revision"] == 0


def test_model_preview_keeps_session_authentication_and_missing_file_errors(client):
    assert client.post("/api/models/check", json={"path": "tiny-demo"},
                       headers={"X-NWL-Token": "incorrect"}).status_code == 403
    assert client.post("/api/models/check", json={"path": "missing"}).status_code == 404
    assert client.get("/api/state").json()["model"]["revision"] == 0


def test_discovery_groups_demo_and_keeps_plain_tensor_inspection(client):
    paths = {entry["path"] for entry in client.get("/api/models").json()["models"]}
    assert "tiny-demo" in paths
    assert "tiny-demo/model.safetensors" not in paths
    assert "inspection.safetensors" in paths


def test_actual_runtime_check_is_revision_bound_and_restores_source(client, models):
    source = models / "tiny-demo/model.safetensors"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    before = client.get("/api/compatibility").json()
    assert before["status"] == "ready_to_load"
    first = check_job(client)
    assert first["status"] == "succeeded", first
    assert first["result"]["status"] == "loaded"
    assert first["result"]["execution_check"]["status"] == "passed"
    assert first["result"]["journal_status"] == "recorded"
    response = client.post("/api/edit", json={"tensor": "head.weight", "indices": [0, 0],
        "value": 0.125, "revision": 0})
    assert response.status_code == 200, response.text
    current = client.get("/api/compatibility").json()
    check = current.get("execution_check") or {}
    assert check.get("status") != "passed" or check.get("checked_revision") != 1
    second = check_job(client)
    assert second["status"] == "succeeded", second
    assert second["result"]["execution_check"]["status"] == "passed"
    assert second["result"]["execution_check"]["checked_revision"] == 1
    assert client.get("/api/state").json()["model"]["revision"] == 1
    assert len(client.get("/api/patch").json()["edits"]) == 1
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


def test_readiness_failure_keeps_inspection_and_reports_failed_job(client):
    assert client.post("/api/open", json={"path": "incomplete-demo"}).status_code == 200
    job = check_job(client)
    assert job["status"] == "failed" and job["error"]
    assert client.get("/api/tensors").status_code == 200
    assert client.get("/api/state").json()["model"]["revision"] == 0
    assert client.app.state.lab.runtime.model is None


def test_runtime_check_rejects_stale_revision_and_tunable_payload(client):
    state = client.get("/api/state").json()
    request = {"kind": "runtime_check", "payload": {}, "session_id": state["session_id"], "revision": 1}
    assert client.post("/api/jobs", json=request).status_code == 409
    request.update(revision=0, payload={"trust_remote_code": True})
    assert client.post("/api/jobs", json=request).status_code == 422


def test_completed_runtime_check_remains_available_if_journal_is_full(client, monkeypatch):
    def full_disk(*_args, **_kwargs):
        raise OSError("Injected full journal disk")

    monkeypatch.setattr(client.app.state.lab, "record", full_disk)
    job = check_job(client)
    assert job["status"] == "succeeded", job
    assert job["result"]["execution_check"]["status"] == "passed"
    assert job["result"]["journal_status"] == "unconfirmed"


def test_cli_metadata_and_actual_loading_have_distinct_machine_readable_results(models, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["nwl", "check-model", str(models / "tiny-demo")])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "ready_to_load" and report["load_requested"] is False
    monkeypatch.setattr(sys, "argv", ["nwl", "check-model", str(models / "tiny-demo"), "--load"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "loaded" and report["execution_check"]["status"] == "passed"


@pytest.mark.parametrize("model,load", [("inspection.safetensors", False), ("incomplete-demo", True)])
def test_cli_non_executable_models_emit_report_and_nonzero_status(models, monkeypatch, capsys, model, load):
    monkeypatch.setattr(sys, "argv", ["nwl", "check-model", str(models / model)] + (["--load"] if load else []))
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    report = json.loads(capsys.readouterr().out)
    if load:
        assert report["execution_check"]["status"] == "failed"
    else:
        assert report["status"] == "inspection_only"


def test_cli_explicit_resource_flags_override_environment(models, monkeypatch, capsys):
    monkeypatch.setenv("NWL_MAX_RUNTIME_PARAMETERS", "1")
    monkeypatch.setenv("NWL_MEMORY_BUDGET_MB", "1")
    monkeypatch.setenv("NWL_DEVICE", "cuda")
    monkeypatch.setattr(sys, "argv", ["nwl", "check-model", str(models / "tiny-demo"), "--load",
        "--max-runtime-parameters", "1000000", "--memory-budget-mb", "256", "--device", "cpu"])
    main()
    assert json.loads(capsys.readouterr().out)["execution_check"]["status"] == "passed"


def test_cli_report_never_overwrites_existing_file(models, tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    output.write_text("existing evidence", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["nwl", "check-model", str(models / "tiny-demo"), "--load", "--output", str(output)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert output.read_text(encoding="utf-8") == "existing evidence"


def test_cli_completed_report_survives_output_failure(models, tmp_path, monkeypatch, capsys):
    output = tmp_path / "report.json"
    original_open = Path.open

    def denied(path, mode="r", *args, **kwargs):
        if path == output and mode == "x":
            raise OSError("Injected report storage failure")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied)
    monkeypatch.setattr(sys, "argv", ["nwl", "check-model", str(models / "tiny-demo"), "--load", "--output", str(output)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    error = capsys.readouterr().err
    report, _ = json.JSONDecoder().raw_decode(error)
    assert report["execution_check"]["status"] == "passed"
    assert "Could not confirm the report file" in error


def test_cli_reports_actual_native_config_validation_error(tmp_path, monkeypatch, capsys):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    path = tmp_path / "malformed-llama"
    config = transformers.LlamaConfig(vocab_size=4, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=32, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    model = transformers.LlamaForCausalLM(config)
    model.save_pretrained(path, safe_serialization=True)
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "hello": 3}, unk_token="[UNK]"))
    transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
        bos_token="[BOS]", eos_token="[EOS]").save_pretrained(path)
    saved = json.loads((path / "config.json").read_text(encoding="utf-8"))
    saved["hidden_size"] = None
    (path / "config.json").write_text(json.dumps(saved), encoding="utf-8")
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()}
    monkeypatch.setattr(sys, "argv", ["nwl", "check-model", str(path), "--load"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["execution_check"]["status"] == "failed"
    assert report["execution_check"]["error_type"] == "StrictDataclassFieldValidationError"
    assert "Traceback" not in captured.err
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()}
