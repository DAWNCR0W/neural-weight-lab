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


@pytest.fixture
def verifier(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import verify_workbench_examples
    return verify_workbench_examples


def test_verify_workbench_files_and_names_fail_closed(tmp_path, verifier):
    expected = {}
    for name in EVIDENCE.CHECKPOINT_FILES:
        payload = name.encode() * 100_000
        (tmp_path / name).write_bytes(payload)
        expected[name] = hashlib.sha256(payload).hexdigest()
    verifier.verify_files(tmp_path, expected)
    with pytest.raises(ValueError, match="three recorded"):
        verifier.verify_files(tmp_path, {**expected, "unrelated": "not recorded"})
    with (tmp_path / "model.safetensors").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verifier.verify_files(tmp_path, expected)


@pytest.mark.parametrize("kind", ["top_id", "target_text", "probability", "nonfinite", "coordinate", "prompt", "missing"])
def test_verify_workbench_compares_observations_and_contexts(kind, verifier):
    import copy

    record = EVIDENCE.load_trials(ROOT)[0][3]
    replay = copy.deepcopy(record)
    stage = replay["contexts"][-1]["after"]
    stage["target"]["probability"] += verifier.ABSOLUTE_TOLERANCE / 2
    summary = verifier.compare(record, replay)
    assert summary["prompts"] == 4 and 0 < summary["max_probability_difference"] < verifier.ABSOLUTE_TOLERANCE
    if kind == "top_id":
        stage["top"]["token_id"] += 1
    elif kind == "target_text":
        stage["target"]["token"] = "different"
    elif kind == "probability":
        stage["target"]["probability"] += verifier.ABSOLUTE_TOLERANCE
    elif kind == "nonfinite":
        stage["top"]["probability"] = float("nan")
    elif kind == "coordinate":
        replay["indices"][1] += 1
    elif kind == "prompt":
        replay["contexts"][0]["prompt"] += " "
    else:
        replay["contexts"].pop()
    with pytest.raises(ValueError):
        verifier.compare(record, replay)


def test_device_comparison_reports_winners_and_common_target_without_weakening_reference(verifier):
    import copy

    record = EVIDENCE.load_trials(ROOT)[0][3]
    replay = copy.deepcopy(record)
    row = replay["contexts"][0]
    row["after"]["top"] = copy.deepcopy(row["before"]["top"])
    row["after"]["target"]["probability"] -= 0.018
    with pytest.raises(ValueError, match="Token differs"):
        verifier.compare(record, replay)
    report = verifier.compare(record, replay, diagnostic=True)
    assert report["max_target_probability_difference"] == pytest.approx(0.018)
    assert report["different_top_tokens"] == [
        {"prompt_number": 1, "stage": "after", "recorded_token_id": 23, "observed_token_id": 22}
    ]
    assert report["first_prompt"]["after"]["top_token_id"] == 22
    assert "max_probability_difference" not in report


@pytest.mark.parametrize("field", ["token_id", "token", "weight", "negative", "nan", "prompt"])
def test_device_comparison_still_requires_identical_trial_and_valid_probabilities(verifier, field):
    import copy

    record = EVIDENCE.load_trials(ROOT)[0][3]
    replay = copy.deepcopy(record)
    row = replay["contexts"][1]
    if field == "token_id":
        row["before"]["target"]["token_id"] += 1
    elif field == "token":
        row["before"]["top"]["token"] = "different"
    elif field == "weight":
        replay["value"] += 0.1
    elif field == "prompt":
        row["prompt"] = "another prompt"
    else:
        row["before"]["top"]["probability"] = -0.1 if field == "negative" else float("nan")
    with pytest.raises(ValueError):
        verifier.compare(record, replay, diagnostic=True)


def test_device_diagnostics_are_opt_in(verifier, tmp_path, monkeypatch, capsys):
    import sys

    monkeypatch.setattr(sys, "argv", ["verify_workbench_examples.py", "--model", str(tmp_path),
                                      "--precision", "native"])
    with pytest.raises(SystemExit) as err:
        verifier.main()
    assert err.value.code == 2 and "requires --compare-device" in capsys.readouterr().err
    with pytest.raises(ValueError, match="--compare-device"):
        verifier.verify(tmp_path, precision="native")
