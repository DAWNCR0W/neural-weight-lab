"""Offline artifact assembly with real prior identity/policy validation."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil

import pytest

from test_linked_reference import _prior_attempt


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "123"
SOURCE_COMMIT = "c" * 40


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode() + b"\n")


def edit(path, change):
    value = json.loads(path.read_bytes())
    change(value)
    save(path, value)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    assembly = load("nwl_assembly_fixture", ROOT / "scripts/assemble_linked_prior.py")
    driver = load("nwl_assembly_prior_fixture", ROOT / "scripts/validate_linked_reference.py")
    monkeypatch.setattr(assembly, "driver", driver)
    assembled = tmp_path / "authored-prior"
    _prior_attempt(driver, assembled)
    # This fixture has its own explicit run/source contract and never substitutes
    # real model measurements or their hashes. Only observation locations change.
    edit(assembled / "recovery-freeze-observation.json", lambda value: value.update(repository=assembly.REPOSITORY))
    edit(assembled / "workflow-job-observation.json", lambda value: value.update(repository=assembly.REPOSITORY))
    shared_hash = driver.arc.digest(assembled / "recovery-freeze-observation.json")
    for model in driver.MODEL_KEYS:
        prefix = assembled / "worker-provenance" / model
        edit(prefix / "recovery-freeze-observation.json", lambda value: value.update(
            repository=assembly.REPOSITORY, shared_freeze={**value["shared_freeze"], "freeze_observation_sha256": shared_hash}))
        edit(prefix / "workflow-job-observation.json", lambda value: value.update(repository=assembly.REPOSITORY))
    artifacts = {}
    for key in ("shared", *driver.MODEL_KEYS):
        artifact = tmp_path / "inputs" / key
        source = assembled if key == "shared" else assembled / "worker-provenance" / key
        for name in assembly.COMMON_FILES:
            destination = artifact / "attempt" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, destination)
        shutil.copytree(source / "executed-source", artifact / "attempt/executed-source")
        shutil.copyfile(source / "workflow-job-observation.json", artifact / "workflow-job-observation.json")
        operational = artifact / "operational"
        operational.mkdir()
        stdout = assembled / "worker-provenance/shared-freeze.stdout.log" if key == "shared" else source / "freeze.stdout.log"
        shutil.copyfile(stdout, operational / "freeze.stdout.log")
        (artifact / "NOTICE.md").write_text("Authored offline assembly fixture; no real benchmark text or model.\n")
        if key != "shared":
            shutil.copytree(assembled / key, artifact / "attempt" / key)
        artifacts[key] = artifact
    return assembly, driver, artifacts, tmp_path / "output"


def run(setup, **changes):
    assembly, _, paths, output = setup
    arguments = {"run_id": RUN_ID, "source_commit": SOURCE_COMMIT, "output": output, **changes}
    return assembly.assemble(paths["shared"], paths["smollm2"], paths["qwen2.5"], **arguments)


def assert_failed(output):
    assert (output / "assembly-started.json").is_file()
    assert not (output / "assembly.json").exists()
    failure = json.loads((output / "assembly-failure.json").read_bytes())
    assert failure["status"] == "failed" and failure["model_execution_performed"] is False
    return failure


def test_exact_artifact_bytes_and_jobs_reach_the_real_prior_importer(setup, monkeypatch):
    assembly, driver, paths, output = setup
    calls, actual = [], driver.import_prior

    def inspect(path, assets):
        calls.append((path, copy.deepcopy(assets)))
        return actual(path, assets)

    monkeypatch.setattr(driver, "import_prior", inspect)
    before = {key: assembly.inventory(path) for key, path in paths.items()}
    result = run(setup)
    assert calls == [(output, [])]
    assert result["status"] == "completed" and result["model_execution_performed"] is False
    assert result["run_id"] == RUN_ID and result["source_commit"] == SOURCE_COMMIT
    assert result["prior_identity"]["recovery_attempt"] == "recovery-attempt03"
    for name, expected in result["files_sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == expected
    assert (output / "frozen-plan.json").read_bytes() == (paths["shared"] / "attempt/frozen-plan.json").read_bytes()
    assert (output / "workflow-job-observation.json").read_bytes() == (paths["shared"] / "workflow-job-observation.json").read_bytes()
    for model in driver.MODEL_KEYS:
        assert (output / model / "raw-result.json").read_bytes() == (paths[model] / "attempt" / model / "raw-result.json").read_bytes()
        for name in assembly.COMMON_FILES:
            assert (output / "worker-provenance" / model / name).read_bytes() == (paths[model] / "attempt" / name).read_bytes()
        job = f"worker-provenance/{model}/workflow-job-observation.json"
        assert result["prior_identity"]["artifact_files_sha256"][job] == result["files_sha256"][job]
    assert {key: assembly.inventory(path) for key, path in paths.items()} == before
    assert not (output / "NOTICE.md").exists(), "Only the explicit prior layout is copied"


def test_independent_assemblies_have_identical_accepted_manifests(setup):
    _, _, _, output = setup
    first = run(setup)
    second = output.with_name("second-output")
    assert run(setup, output=second) == first
    assert (output / "assembly.json").read_bytes() == (second / "assembly.json").read_bytes()


@pytest.mark.parametrize("field,value", [
    ("run_id", "456"), ("source_commit", "d" * 40), ("repository", "different/repository"),
    ("ref", "refs/heads/main"), ("run_attempt", "2"), ("job", "shared-freeze"),
])
def test_worker_observations_require_the_explicit_original_identity(setup, field, value):
    _, _, paths, output = setup
    edit(paths["qwen2.5"] / "attempt/recovery-freeze-observation.json", lambda item: item.update({field: value}))
    with pytest.raises(ValueError, match="identity"):
        run(setup)
    assert_failed(output)


@pytest.mark.parametrize("change", ["failed_job", "failed_science", "missing_dependency", "missing_shared", "extra_failed_step", "wrong_run"])
def test_successful_required_workflow_steps_are_not_inferred(setup, change):
    _, _, paths, output = setup
    path = paths["smollm2"] / "workflow-job-observation.json"
    def mutate(value):
        if change == "failed_job":
            value["job_status"] = "failure"
        elif change == "failed_science":
            value["step_outcomes"]["scientific"] = "failure"
        elif change == "missing_dependency":
            value["step_outcomes"].pop("dependencies")
        elif change == "missing_shared":
            value["step_outcomes"].pop("shared")
        elif change == "extra_failed_step":
            value["step_outcomes"]["other"] = "cancelled"
        else:
            value["run_id"] = "456"
    edit(path, mutate)
    with pytest.raises(ValueError, match="succeeded|identity"):
        run(setup)
    assert_failed(output)


@pytest.mark.parametrize("change", ["common_bytes", "source", "binding", "stdout", "boolean_zero", "foreign_model"])
def test_common_source_and_actual_shared_zero_forward_freeze_are_bound(setup, change):
    _, driver, paths, output = setup
    worker = paths["qwen2.5"]
    if change == "common_bytes":
        with (worker / "attempt/frozen-plan.json").open("ab") as stream:
            stream.write(b" ")
    elif change == "source":
        (worker / "attempt/executed-source" / driver.generation.CODE_FILES[0]).write_bytes(b"Changed source")
    elif change == "binding":
        edit(worker / "attempt/recovery-freeze-observation.json", lambda value: value["shared_freeze"].update(
            freeze_observation_sha256="0" * 64))
    elif change == "stdout":
        edit(worker / "operational/freeze.stdout.log", lambda value: value.update(public_model_forward_passes=1))
    elif change == "boolean_zero":
        edit(worker / "attempt/recovery-freeze-observation.json", lambda value: value.update(
            public_model_forward_passes_in_recovery_before_freeze=False))
    else:
        save(worker / "attempt/smollm2/unexpected.json", {})
    with pytest.raises(ValueError):
        run(setup)
    assert_failed(output)


@pytest.mark.parametrize("change", ["missing_result", "failed_summary", "candidate", "restoration"])
def test_final_importer_rejects_partial_or_changed_policy_and_retains_copied_evidence(setup, change):
    _, driver, paths, output = setup
    model = paths["qwen2.5"] / "attempt/qwen2.5"
    if change == "missing_result":
        (model / "raw-result.json").unlink()
    elif change == "failed_summary":
        edit(model / "summary.json", lambda value: value.update(status="failed"))
    elif change == "candidate":
        edit(model / "fixed-candidates.json", lambda value: value["changes"][driver.POLICY][0].update(new_value=2.0))
    else:
        edit(model / "raw-result.json", lambda value: value["restoration"].update(workspace_overlay_restored=False))
        raw = driver.read_json(model / "raw-result.json")
        edit(model / "summary.json", lambda value: value.update(
            raw_result_sha256=driver.arc.digest(model / "raw-result.json"), result=driver.generation.redact(raw)))
    with pytest.raises((ValueError, FileNotFoundError)):
        run(setup)
    failure = assert_failed(output)
    assert failure["files_sha256"] and (output / "qwen2.5/summary.json").exists()
    preserved = (output / "assembly-failure.json").read_bytes()
    with pytest.raises(FileExistsError):
        run(setup)
    assert (output / "assembly-failure.json").read_bytes() == preserved


@pytest.mark.parametrize("change", ["weight", "symlink_file", "symlink_directory", "unsafe_name", "fifo"])
def test_all_extracted_entries_are_checked_before_copying(setup, change):
    _, _, paths, output = setup
    root = paths["shared"]
    if change == "weight":
        (root / "unexpected.SAFETENSORS").write_bytes(b"Authored non-model bytes")
    elif change in {"symlink_file", "symlink_directory"}:
        target = root / ("NOTICE.md" if change == "symlink_file" else "attempt")
        try:
            (root / "unexpected-link").symlink_to(target, target_is_directory=change == "symlink_directory")
        except OSError:
            pytest.skip("Symbolic links are unavailable on this host")
    elif change == "unsafe_name":
        if os.name == "nt":
            pytest.skip("Windows cannot create this deliberately unsafe basename")
        (root / "unsafe\\name.json").write_bytes(b"{}")
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFO fixtures are unavailable on this host")
        os.mkfifo(root / "unexpected-fifo")
    with pytest.raises(ValueError):
        run(setup)
    failure = assert_failed(output)
    assert failure["files_sha256"] == {}


def test_completed_outputs_and_nested_locations_cannot_be_overwritten(setup):
    _, _, paths, output = setup
    run(setup)
    original = (output / "assembly.json").read_bytes()
    with pytest.raises(FileExistsError):
        run(setup)
    assert (output / "assembly.json").read_bytes() == original
    with pytest.raises(ValueError, match="disjoint"):
        run(setup, output=paths["shared"] / "nested")
    assert not (paths["shared"] / "nested").exists()


def test_cli_reports_the_hash_of_the_accepted_manifest(setup, capsys):
    assembly, _, paths, output = setup
    assembly.main(["--shared-artifact", str(paths["shared"]), "--smollm2-artifact", str(paths["smollm2"]),
                   "--qwen-artifact", str(paths["qwen2.5"]), "--run-id", RUN_ID,
                   "--source-commit", SOURCE_COMMIT, "--output", str(output)])
    value = json.loads(capsys.readouterr().out)
    assert value == {"status": "completed", "output": str(output),
                     "assembly_sha256": hashlib.sha256((output / "assembly.json").read_bytes()).hexdigest()}
