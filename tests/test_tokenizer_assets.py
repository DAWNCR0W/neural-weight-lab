"""Actual tokenizer loading, identity and export for explicitly named assets."""
from __future__ import annotations

import hashlib
import json

import pytest

from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.tensors import TensorWorkspace

from test_model_compatibility import make_model, torch, transformers


@pytest.fixture(autouse=True)
def cpu_runtime(monkeypatch):
    original = torch.get_num_threads()
    torch.set_num_threads(2)
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.delenv("NWL_MEMORY_BUDGET_MB", raising=False)
    monkeypatch.delenv("NWL_MAX_RUNTIME_PARAMETERS", raising=False)
    yield
    torch.set_num_threads(original)


def declare(path, **values):
    configuration = path / "tokenizer_config.json"
    payload = json.loads(configuration.read_text(encoding="utf-8"))
    payload.update(values)
    configuration.write_text(json.dumps(payload), encoding="utf-8")


def alternate_tokenizer(path, name="custom-tokenizer.json"):
    value = json.loads((path / "tokenizer.json").read_text(encoding="utf-8"))
    value["model"]["vocab"]["hello"], value["model"]["vocab"]["blue"] = 5, 3
    target = path / name
    target.write_text(json.dumps(value), encoding="utf-8")
    return target


@pytest.mark.parametrize("standard_present", [False, True])
def test_declared_basename_executes_locally_and_survives_export(tmp_path, monkeypatch, standard_present):
    path = tmp_path / "model"
    make_model(path)
    asset = alternate_tokenizer(path)
    declare(path, tokenizer_file=asset.name)
    if not standard_present:
        (path / "tokenizer.json").unlink()
    elsewhere = tmp_path / "different-working-directory"
    elsewhere.mkdir()
    # A coincidentally matching filename in the process directory must not win.
    (elsewhere / asset.name).write_text("invalid tokenizer", encoding="utf-8")
    monkeypatch.chdir(elsewhere)
    export = tmp_path / "export"
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        assert runtime.compatibility()["status"] == "ready_to_load"
        assert runtime.verify()["execution_check"]["status"] == "passed"
        assert runtime._encode("hello") == [5]
        metadata = {item["name"]: item for item in runtime.provenance()["metadata"]}
        assert metadata[asset.name]["sha256"] == hashlib.sha256(asset.read_bytes()).hexdigest()
        expected = runtime.evaluate([{"prompt": "hello", "target": " world"}])["mean_score"]
        workspace.export(export)
    assert (export / asset.name).read_bytes() == asset.read_bytes()
    assert (export / "tokenizer_config.json").read_bytes() == (path / "tokenizer_config.json").read_bytes()
    with TensorWorkspace(export) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime.verify()
        assert runtime._encode("hello") == [5]
        assert runtime.evaluate([{"prompt": "hello", "target": " world"}])["mean_score"] == expected


def test_versioned_native_tokenizer_is_tracked_and_exported(tmp_path):
    path = tmp_path / "model"
    make_model(path)
    asset = alternate_tokenizer(path, "tokenizer.4.57.0.json")
    declare(path, fast_tokenizer_files=[asset.name])
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime.verify()
        assert runtime._encode("hello") == [5]
        assert asset.name in {item["name"] for item in runtime.provenance()["metadata"]}
        export = tmp_path / "export"
        workspace.export(export)
        with TensorWorkspace(export) as copied:
            restored = ResearchRuntime(copied)
            restored.verify()
            assert restored._encode("hello") == [5]
        asset.write_text(asset.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        assert "metadata_changed" in {item["code"] for item in runtime.compatibility()["blockers"]}
        with pytest.raises(ValueError, match="changed"):
            runtime.predict("hello", 1)


@pytest.mark.parametrize("key,value", [
    ("tokenizer_file", "../external.json"),
    ("vocab_file", "nested/vocab.json"),
    ("merges_file", r"nested\merges.txt"),
    ("tokenizer_file", r"C:\models\tokenizer.json"),
    ("tokenizer_file", "https://example.invalid/tokenizer.json"),
    ("tokenizer_file", "tokenizer.py"),
    ("tokenizer_file", "missing.json"),
    ("tokenizer_file", ""),
    ("tokenizer_file", 42),
    ("fast_tokenizer_files", "tokenizer.4.57.0.json"),
    ("fast_tokenizer_files", ["../tokenizer.4.57.0.json"]),
])
def test_invalid_declarations_block_loading_and_directory_export(tmp_path, monkeypatch, key, value):
    path = tmp_path / "model"
    make_model(path)
    declare(path, **{key: value})
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Invalid tokenizer assets must be rejected before loading")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", forbidden)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        report = runtime.compatibility()
        assert report["status"] == "inspection_only"
        assert "invalid_tokenizer_assets" in {item["code"] for item in report["blockers"]}
        assert report["operations"]["inspect"]["available"]
        with pytest.raises(ValueError, match="tokenizer"):
            runtime.verify()
        with pytest.raises(ValueError, match="tokenizer"):
            workspace.export(tmp_path / "invalid-export")
        assert not (tmp_path / "invalid-export").exists()
        assert runtime.model is None


def test_absolute_external_tokenizer_is_not_accepted_as_checkpoint_identity(tmp_path):
    path = tmp_path / "model"
    make_model(path)
    external = alternate_tokenizer(path).rename(tmp_path / "external.json")
    declare(path, tokenizer_file=str(external))
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        assert "invalid_tokenizer_assets" in {item["code"] for item in runtime.compatibility()["blockers"]}
        with pytest.raises(ValueError, match="direct local filename"):
            runtime.verify()
        assert runtime.tokenizer is None


def test_declared_symlink_is_rejected_without_following_its_contents(tmp_path):
    path = tmp_path / "model"
    make_model(path)
    target = alternate_tokenizer(path).rename(tmp_path / "external.json")
    try:
        (path / "custom-tokenizer.json").symlink_to(target)
    except OSError:
        pytest.skip("This operating system does not permit symlink creation")
    declare(path, tokenizer_file="custom-tokenizer.json")
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        assert "invalid_tokenizer_assets" in {item["code"] for item in runtime.compatibility()["blockers"]}
        with pytest.raises(ValueError, match="symlink"):
            workspace.export(tmp_path / "invalid-export")


def test_tokenizer_change_during_loading_discards_executable_state(tmp_path, monkeypatch):
    path = tmp_path / "model"
    make_model(path)
    asset = alternate_tokenizer(path)
    declare(path, tokenizer_file=asset.name)
    original = transformers.PreTrainedTokenizerFast.from_pretrained
    def changing_loader(*args, **kwargs):
        result = original(*args, **kwargs)
        asset.write_text(asset.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        return result
    monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained", changing_loader)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        with pytest.raises(ValueError, match="changed"):
            runtime.verify()
        assert runtime.model is None and runtime.tokenizer is None
        assert workspace.summary()["revision"] == 0
        assert workspace.summary()["edits"] == 0


def test_tokenizer_change_during_export_leaves_no_partial_destination(tmp_path, monkeypatch):
    path = tmp_path / "model"
    make_model(path)
    asset = alternate_tokenizer(path)
    declare(path, tokenizer_file=asset.name)
    with TensorWorkspace(path) as workspace:
        original = workspace._write_overlay
        def change_after_copy(*args):
            original(*args)
            asset.write_text(asset.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        monkeypatch.setattr(workspace, "_write_overlay", change_after_copy)
        with pytest.raises(ValueError, match="tokenizer assets changed"):
            workspace.export(tmp_path / "invalid-export")
        assert not (tmp_path / "invalid-export").exists()
        assert not list(tmp_path.glob(".nwl-export-*"))


def test_asset_byte_budget_is_checked_without_loading_vocabulary(tmp_path, monkeypatch):
    from neural_weight_lab import tensors

    path = tmp_path / "model"
    make_model(path)
    asset = alternate_tokenizer(path)
    declare(path, tokenizer_file=asset.name)
    monkeypatch.setattr(tensors, "MAX_TOKENIZER_ASSET_BYTES", 16)
    with TensorWorkspace(path) as workspace:
        report = ResearchRuntime(workspace).compatibility()
        assert "invalid_tokenizer_assets" in {item["code"] for item in report["blockers"]}
        assert "128 MiB" in report["blockers"][0]["message"]


def test_binary_declared_data_exports_exact_bytes_on_all_platforms(tmp_path):
    path = tmp_path / "model"
    make_model(path)
    payload = b"binary\r\n\x1a\x00\xff\nfixture"
    (path / "lexicon.model").write_bytes(payload)
    declare(path, vocab_file="lexicon.model")
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        metadata = {item["name"]: item for item in runtime.provenance()["metadata"]}
        assert metadata["lexicon.model"]["sha256"] == hashlib.sha256(payload).hexdigest()
        workspace.export(tmp_path / "export")
    assert (tmp_path / "export" / "lexicon.model").read_bytes() == payload
