import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "package_workbench_evidence", ROOT / "scripts/package_workbench_evidence.py"
)
EVIDENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVIDENCE)


@pytest.fixture
def checkout(tmp_path):
    directory = tmp_path / "docs/evidence"
    directory.mkdir(parents=True)
    for record in (ROOT / "docs/evidence").glob("qwen-week*.json"):
        shutil.copyfile(record, directory / record.name)
    return tmp_path


def test_archive_keeps_all_original_records_and_hashes(checkout):
    archive = EVIDENCE.build_evidence(checkout, "0.10.0")
    assert archive == checkout / "dist/neural_weight_lab-0.10.0-reference-evidence.zip"
    with zipfile.ZipFile(archive) as evidence:
        manifest = json.loads(evidence.read("manifest.json"))
        assert manifest["release_version"] == "0.10.0"
        assert manifest["scope"] == "workbench examples"
        assert {record["locale"] for record in manifest["records"]} == {"en", "ko", "ja", "zh-CN", "es"}
        assert set(evidence.namelist()) == {"README.md", "manifest.json"} | {
            record["path"] for record in manifest["records"]
        }
        for record in manifest["records"]:
            content = evidence.read(record["path"])
            assert content == (ROOT / record["path"]).read_bytes()
            assert hashlib.sha256(content).hexdigest() == record["sha256"]
    original = archive.read_bytes()
    assert EVIDENCE.build_evidence(checkout, "0.10.0").read_bytes() == original


@pytest.mark.parametrize("version", ["0.9.0", "0.10.0.dev0"])
def test_rejects_versions_without_workbench_assets(checkout, version):
    with pytest.raises(ValueError):
        EVIDENCE.build_evidence(checkout, version)
    assert not (checkout / "dist").exists()


@pytest.mark.parametrize("problem", ["locale", "checkpoint", "comparison", "delta", "probability"])
def test_rejects_invalid_trial_records(checkout, problem):
    path = checkout / "docs/evidence/qwen-week-ja.json"
    trial = json.loads(path.read_bytes())
    if problem == "locale":
        trial["locale"] = "ko"
    elif problem == "checkpoint":
        trial["sha256"]["model.safetensors"] = "f" * 64
    elif problem == "comparison":
        trial["contexts"][-1]["top_changed"] = True
    elif problem == "delta":
        trial["contexts"][0]["target_change"] = float("inf")
    elif problem == "probability":
        trial["contexts"][0]["after"]["target"]["log_probability"] -= 1
    path.write_text(json.dumps(trial), encoding="utf-8")
    with pytest.raises(ValueError, match="qwen-week-ja.json"):
        EVIDENCE.build_evidence(checkout, "0.10.0")
    assert not (checkout / "dist").exists()
