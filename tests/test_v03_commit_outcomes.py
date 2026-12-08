"""Committed artifacts remain usable when their secondary evidence save fails."""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

from neural_weight_lab.app import create_app
from neural_weight_lab.campaigns import PROMPT_FINGERPRINT_SCHEME
from neural_weight_lab.cli import main
from neural_weight_lab.research_api import _saved_audit_reuse
from neural_weight_lab.runtime import create_demo

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("commit-outcome-models")
    create_demo(root / "tiny-demo")
    return root


@pytest.fixture
def client(models, tmp_path):
    app = create_app(models, tmp_path / "work", preload_demo=True, allowed_hosts=["testserver"])
    with TestClient(app) as value:
        value.headers["X-NWL-Token"] = value.get("/api/session").json()["token"]
        yield value


def _external_source(path):
    path.mkdir()
    rng = np.random.default_rng(81)
    config = {"architecture": "standard", "dtype": "float32", "d_in": 48, "d_sae": 4,
              "normalize_activations": "none", "apply_b_dec_to_input": True,
              "activation_fn_str": "relu", "activation_fn_kwargs": {},
              "model_name": "authored-commit-fixture", "hook_name": "mlp"}
    (path / "cfg.json").write_text(json.dumps(config), encoding="utf-8")
    save_file({"W_enc": rng.normal(0, 0.02, (48, 4)).astype("float32"),
               "W_dec": rng.normal(0, 0.02, (4, 48)).astype("float32"),
               "b_enc": np.ones(4, dtype="float32"), "b_dec": np.zeros(48, dtype="float32")},
              str(path / "sae_weights.safetensors"))


def _run_job(client, kind, payload):
    state = client.get("/api/state").json()
    submitted = client.post("/api/jobs", json={"kind": kind, "payload": payload,
        "session_id": state["session_id"], "revision": state["model"]["revision"]})
    assert submitted.status_code == 202, submitted.text
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = client.get("/api/jobs/" + submitted.json()["id"]).json()
        if job["status"] not in {"queued", "running"}:
            assert job["status"] == "succeeded", job
            return job["result"]
        time.sleep(0.01)
    raise AssertionError("Research worker did not complete")


@pytest.mark.parametrize("kind", ["sae_import", "sae_train"])
@pytest.mark.parametrize("failure", ["before_record", "after_record"])
def test_saved_sae_survives_unconfirmed_journal_with_downloadable_identity(client, monkeypatch, kind, failure):
    lab = client.app.state.lab
    if kind == "sae_import":
        source = lab.models_dir / ("external-" + lab.session_id)
        _external_source(source)
        payload = {"source_path": source.name, "module": "mlp",
                   "source_url": "https://example.org/authored-commit-fixture",
                   "source_revision": "1" * 40, "license_id": "LicenseRef-TestFixture", "probe_prompt": "hello"}
    else:
        payload = {"module": "mlp", "n_features": 4, "steps": 2,
                   "train_examples": [{"prompt": "hello", "target": " world"}, {"prompt": "good", "target": " morning"}],
                   "holdout_examples": [{"prompt": "the sky is", "target": " blue"}, {"prompt": "welcome", "target": " friend"}]}
    source_bytes = {path: path.read_bytes() for path in lab.models_dir.rglob("*") if path.is_file()}
    original_record = lab.record
    attempts = []

    def fail_record(record_kind, inputs, result):
        assert record_kind == kind and result["committed"] is True
        assert (Path(result["artifact_directory"]) / "sae.safetensors").is_file()
        attempts.append(result["artifact_id"])
        if failure == "after_record":
            original_record(record_kind, inputs, result)
        raise OSError("Injected journal publication/confirmation failure")

    monkeypatch.setattr(lab, "record", fail_record)
    result = _run_job(client, kind, payload)
    assert result["committed"] is True and result["experiment_id"] is None
    assert result["journal_status"] == "unconfirmed" and result["journal_warning"]
    assert attempts == [result["artifact_id"]]
    assert Path(result["artifact_directory"]) == lab.sae_dir / result["artifact_id"]
    assert client.get(f"/api/sae/{result['artifact_id']}/nwl_sae.json").status_code == 200
    assert client.get(f"/api/sae/{result['artifact_id']}/sae.safetensors").status_code == 200
    assert [item["id"] for item in client.get("/api/sae").json()["artifacts"]] == [result["artifact_id"]]
    assert len(list(lab.journal_dir.glob("*.json"))) == int(failure == "after_record")
    assert client.get("/api/patch").json()["edits"] == []
    assert client.get("/api/state").json()["model"]["revision"] == 0
    assert all(path.read_bytes() == value for path, value in source_bytes.items())


def _import_arguments(models, source, destination, report):
    return ["nwl", "import-sae", "--model", str(models / "tiny-demo"), "--source", str(source),
            "--destination", str(destination), "--module", "mlp", "--source-url", "https://example.org/authored-commit-fixture",
            "--source-revision", "1" * 40, "--license", "LicenseRef-TestFixture", "--probe-prompt", "hello", "--output", str(report)]


@pytest.mark.parametrize("failure", ["report_write", "patch_capture"])
def test_cli_import_preserves_committed_artifact_when_report_preparation_fails(models, tmp_path, monkeypatch, capsys, failure):
    from neural_weight_lab import cli_research
    from neural_weight_lab.tensors import TensorWorkspace
    source, destination, report = (tmp_path / name for name in ("source", "imported", "report.json"))
    _external_source(source)
    source_bytes = {path: path.read_bytes() for path in source.iterdir()}

    if failure == "report_write":
        def fail_write(path, value):
            assert path == report and value["committed"] is True
            assert (destination / "sae.safetensors").exists()
            raise OSError("Injected full report disk")
        monkeypatch.setattr(cli_research, "_write_json", fail_write)
    else:
        original_patch = TensorWorkspace.patch

        def fail_patch_after_commit(workspace):
            if destination.exists():
                raise ValueError("Injected source change after artifact commit")
            return original_patch(workspace)
        monkeypatch.setattr(TensorWorkspace, "patch", fail_patch_after_commit)
    monkeypatch.setattr(sys, "argv", _import_arguments(models, source, destination, report))
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 1
    output = capsys.readouterr()
    outcome = json.loads(output.err)
    assert output.out == ""
    assert outcome["committed"] is True and outcome["artifact_directory"] == str(destination)
    assert outcome["report_status"] == "unconfirmed" and outcome["report_path"] == str(report)
    assert outcome["report_error"] and outcome["report_warning"]
    assert outcome["manifest"]["origin"] == "external"
    assert (destination / "sae.safetensors").is_file() and not report.exists()
    assert all(path.read_bytes() == value for path, value in source_bytes.items())


def test_cli_report_race_never_overwrites_existing_file_after_artifact_commit(models, tmp_path, monkeypatch, capsys):
    from neural_weight_lab import sae_adapters
    source, destination, report = (tmp_path / name for name in ("source", "imported", "report.json"))
    _external_source(source)
    original_import = sae_adapters.import_saelens

    def import_then_race(*args, **kwargs):
        result = original_import(*args, **kwargs)
        report.write_text("independently created report\n", encoding="utf-8")
        return result

    monkeypatch.setattr(sae_adapters, "import_saelens", import_then_race)
    monkeypatch.setattr(sys, "argv", _import_arguments(models, source, destination, report))
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 1
    outcome = json.loads(capsys.readouterr().err)
    assert outcome["committed"] is True and outcome["report_status"] == "unconfirmed"
    assert "FileExistsError" in outcome["report_error"]
    assert (destination / "nwl_sae.json").is_file()
    assert report.read_text(encoding="utf-8") == "independently created report\n"


def test_cli_preexisting_report_rejects_before_creating_artifact(models, tmp_path, monkeypatch, capsys):
    from neural_weight_lab import sae_adapters
    source, destination, report = (tmp_path / name for name in ("source", "imported", "report.json"))
    _external_source(source)
    report.write_text("retain this file", encoding="utf-8")

    def forbidden_import(*args, **kwargs):
        raise AssertionError("An existing report must reject before artifact import")

    monkeypatch.setattr(sae_adapters, "import_saelens", forbidden_import)
    monkeypatch.setattr(sys, "argv", _import_arguments(models, source, destination, report))
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 2
    assert "output already exists" in capsys.readouterr().err
    assert not destination.exists() and report.read_text(encoding="utf-8") == "retain this file"


def test_unspent_campaign_audit_is_declared_overlap_until_it_is_evaluated(client):
    plan = json.loads((ROOT / "examples/edit-campaign-demo.json").read_text(encoding="utf-8"))
    rejected_plan = copy.deepcopy(plan)
    for step in rejected_plan["steps"]:
        step["min_target_gain"] = 100
    first = _run_job(client, "campaign", {"plan": rejected_plan})
    assert first["accepted"] is False and first["audit_evaluated"] is False
    second = _run_job(client, "campaign", {"plan": plan})
    assert second["accepted"] is True and second["audit_evaluated"] is True
    annotation = second["saved_audit_reuse"]
    assert annotation["overlapping_experiment_ids"] == []
    assert annotation["evaluated_records_checked"] == 0
    assert annotation["declared_only_overlap_experiment_ids"] == [first["experiment_id"]]
    assert not any("previous saved campaign" in warning for warning in second.get("warnings", []))
    third = _run_job(client, "campaign", {"plan": plan})
    annotation = third["saved_audit_reuse"]
    assert annotation["overlapping_experiment_ids"] == [second["experiment_id"]]
    assert annotation["evaluated_token_overlap_experiment_ids"] == [second["experiment_id"]]
    assert annotation["evaluated_normalized_text_overlap_experiment_ids"] == [second["experiment_id"]]
    assert annotation["declared_only_overlap_experiment_ids"] == [first["experiment_id"]]
    assert annotation["evaluated_records_checked"] == annotation["token_compatible_evaluated_records_checked"] == 1
    assert "zero matches is not proof" in annotation["scope"]
    assert client.get("/api/patch").json()["edits"] == []


def _campaign_result(prompt, *, tokenizer="1", token="a", evaluated=True):
    return {"audit_evaluated": evaluated, "plan": {"audit_examples": [{"prompt": prompt, "target": "answer"}]},
            "audit_prompt_token_sha256": [token * 64],
            "runtime": {"backend": "transformers", "metadata": [{"name": "tokenizer.json", "sha256": tokenizer * 64}]},
            "leakage_checks": {"prompt_fingerprint_scheme": PROMPT_FINGERPRINT_SCHEME}}


def test_audit_token_ids_require_compatible_tokenizer_but_text_overlap_crosses_models():
    current = _campaign_result("  Ｈｅｌｌｏ　WORLD ")
    records = [
        {"id": "collision", "kind": "campaign", "result": _campaign_result("different text", tokenizer="2")},
        {"id": "text", "kind": "campaign", "result": _campaign_result("hello world", tokenizer="2", token="b")},
        {"id": "tokens", "kind": "campaign", "result": _campaign_result("different token alias")},
        {"id": "declared", "kind": "campaign", "result": _campaign_result("hello world", evaluated=False)},
        {"id": "unknown", "kind": "campaign", "result": _campaign_result("hello world", evaluated=None)},
    ]
    original = copy.deepcopy((current, records))
    result = _saved_audit_reuse(current, records)
    assert result["overlapping_experiment_ids"] == ["text", "tokens"]
    assert result["evaluated_normalized_text_overlap_experiment_ids"] == ["text"]
    assert result["evaluated_token_overlap_experiment_ids"] == ["tokens"]
    assert result["declared_only_overlap_experiment_ids"] == ["declared"]
    assert result["unknown_evaluation_overlap_experiment_ids"] == ["unknown"]
    assert result["records_checked"] == 5 and result["evaluated_records_checked"] == 3
    assert result["token_compatible_evaluated_records_checked"] == 1
    assert result["tokenizer_identity_sha256"]
    assert (current, records) == original


@pytest.mark.parametrize("missing", ["runtime", "leakage_checks"])
def test_missing_token_identity_cannot_turn_matching_integer_ids_into_a_reuse_claim(missing):
    current, previous = _campaign_result("new text"), _campaign_result("old text")
    current.pop(missing)
    previous.pop(missing)
    result = _saved_audit_reuse(current, [{"id": "incomplete", "kind": "campaign", "result": previous}])
    assert result["tokenizer_identity_sha256"] is None
    assert result["evaluated_records_checked"] == 1
    assert result["overlapping_experiment_ids"] == result["evaluated_token_overlap_experiment_ids"] == []
