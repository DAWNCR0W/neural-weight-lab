"""Failure evidence and cleanup for the hosted engineering reference runner.

These bounded stubs check lifecycle behavior, not model scores. The separate
pretrained reference executes the numerical and source-binding contracts.
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(params=("v08", "v09"))
def lifecycle(tmp_path, monkeypatch, request):
    torch = pytest.importorskip("torch")
    from neural_weight_lab import evaluation, evaluation_suites, runtime, tensors

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(request.param + "_failure_runner", scripts / f"validate_{request.param}_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runner = getattr(module, "runner", module)
    source = tmp_path / "source"
    source.mkdir()
    (source / "runtime.py").write_text("# Frozen authored source fixture.\n", encoding="utf-8")
    identities = {"runtime.py": runner.contract.digest((source / "runtime.py").read_bytes())}
    assets = [{"name": "model.safetensors", "bytes": 8, "sha256": "a" * 64}]
    events, workspaces, runtimes = [], [], []

    class Workspace:
        def __init__(self, path):
            self.path, self.revision, self.active, self.closed = path, 0, False, False
            events.append("workspace_constructed")
            workspaces.append(self)

        def edit(self, _name, _indices, _value, expected_revision):
            assert expected_revision == self.revision
            events.append("edit")
            self.revision += 1
            self.active = True
            return {"revision": self.revision, "changes": 1}

        def undo(self):
            events.append("undo")
            self.revision += 1
            self.active = False

        def patch(self):
            return {"edits": [{"value": 1.02}] if self.active else []}

        def close(self):
            events.append("closed")
            self.closed = True

    class Runtime:
        def __init__(self, workspace):
            self.workspace, self.loaded = workspace, "source"
            events.append("runtime_constructed")
            runtimes.append(self)

        def verify(self):
            events.append("execution_checked")
            return {"status": "passed"}

        def _executable_parameter(self, _name):
            return [SimpleNamespace(detach=lambda: 1.0)]

        def _ensure_model(self):
            self.loaded = "edited" if self.workspace.active else "source"
            events.append("synchronized_" + self.loaded)

    monkeypatch.setattr(tensors, "TensorWorkspace", Workspace)
    monkeypatch.setattr(runtime, "ResearchRuntime", Runtime)
    for name in ("set_num_threads", "set_num_interop_threads", "use_deterministic_algorithms", "manual_seed"):
        monkeypatch.setattr(torch, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner, "ROOT", source)
    monkeypatch.setattr(runner, "rng_state", lambda: ("unchanged",))
    monkeypatch.setattr(runner.legacy, "source_assets", lambda *_args, **_kwargs: copy.deepcopy(assets))
    monkeypatch.setattr(runner.legacy, "loaded_state", lambda item: item.loaded)
    monkeypatch.setattr(runner.legacy, "workspace_state", lambda item: (item.workspace.revision, item.workspace.active))
    monkeypatch.setattr(runner.legacy, "integration", lambda *_args, **_kwargs: {"retained": "integration"})
    monkeypatch.setattr(runner.legacy.arc, "peak_rss_bytes", lambda: 12345)
    monkeypatch.setattr(runner.contract, "source_identity", lambda _root: copy.deepcopy(identities))
    monkeypatch.setattr(runner.contract, "verify_record", lambda *_args: events.append("verified"))
    monkeypatch.setattr(evaluation, "compare_evaluation", lambda *_args, **_kwargs: {"retained": "single"})
    monkeypatch.setattr(evaluation_suites, "compare_suite", lambda *_args, **_kwargs: {"retained": "linked"})
    plan = {"model_key": "gpt2", "model": {"tensor": "weight"}, "assets": assets,
            "source_code_sha256": identities, "integration": {}, "dataset": {}, "suite": {}, "generation": {}}
    return SimpleNamespace(runner=runner, release=request.param, plan=plan, cache=tmp_path / "cache", output=tmp_path / "evidence",
                           source=source, events=events, workspaces=workspaces, runtimes=runtimes,
                           workspace_type=Workspace, runtime_type=Runtime,
                           evaluation=evaluation, suites=evaluation_suites, runtime_module=runtime,
                           tensors_module=tensors)


def read_record(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("constructor", ["workspace", "runtime"])
def test_constructor_failure_retains_summary_and_closes_any_acquired_workspace(lifecycle, monkeypatch, constructor):
    state = lifecycle
    def broken_constructor(*_args):
        raise RuntimeError("injected constructor failure")
    target, name = ((state.tensors_module, "TensorWorkspace") if constructor == "workspace"
                    else (state.runtime_module, "ResearchRuntime"))
    monkeypatch.setattr(target, name, broken_constructor)
    with pytest.raises(RuntimeError, match="injected constructor failure"):
        state.runner.execute(state.cache, state.output, state.plan)
    record = read_record(state.output / "summary.json")
    assert record["status"] == "failed"
    assert record["error"] == {"type": "RuntimeError", "message": "injected constructor failure"}
    assert record["failure_cleanup"] == {"edit_cleanup_required": False, "restoration_verified": None}
    assert record["checks"]["source_files_unchanged"] is True
    assert record["checks"]["implementation_files_unchanged"] is True
    assert "single_dataset" not in record and "linked_suite" not in record
    assert (state.output / "execution-started.json").exists()
    assert "edit" not in state.events
    if constructor == "runtime":
        assert len(state.workspaces) == 1 and state.workspaces[0].closed
    else:
        assert state.workspaces == []


@pytest.mark.parametrize("comparison", ["single", "linked"])
def test_comparison_failure_retains_partial_evidence_and_restores_source(lifecycle, monkeypatch, comparison):
    state = lifecycle
    partial = {"status": "failed", "observations": [{"id": "observed-before-failure"}], "aggregate": None}
    failure = RuntimeError("injected comparison failure")
    failure.partial_result = partial
    def fail_compare(runtime, *_args, **_kwargs):
        assert runtime.workspace.active and runtime.loaded == "edited"
        runtime.loaded = "partial-intervention"
        raise failure
    module, name = ((state.evaluation, "compare_evaluation") if comparison == "single"
                    else (state.suites, "compare_suite"))
    monkeypatch.setattr(module, name, fail_compare)
    with pytest.raises(RuntimeError, match="injected comparison failure") as caught:
        state.runner.execute(state.cache, state.output, state.plan)
    assert caught.value is failure
    record = read_record(state.output / "summary.json")
    assert record["status"] == "failed" and record["partial_result"] == partial
    if state.release == "v09":
        assert record["failure_phase"] == ("single_dataset" if comparison == "single" else "linked_suite")
        assert read_record(state.output / "partial-result.json") == partial
    assert record["integration"] == read_record(state.output / "integration.json")
    assert record["failure_cleanup"] == {"edit_cleanup_required": True, "restoration_verified": True}
    assert state.events[-3:] == ["undo", "synchronized_source", "closed"]
    assert state.runtimes[0].loaded == "source"
    assert state.workspaces[0].active is False and state.workspaces[0].closed
    assert "verified" not in state.events
    assert "linked_suite" not in record
    if comparison == "linked":
        assert record["single_dataset"] == read_record(state.output / "single-dataset.json")
    else:
        assert "single_dataset" not in record


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_integration_failure_retains_its_observations_without_claiming_completed_integration(lifecycle, monkeypatch, error_type):
    state = lifecycle
    partial = {"schema": "nwl-integration-partial-v1", "status": "failed", "aggregate": None,
               "phase": "chat_template_generation", "generation": {"completion": "observed initial answer"},
               "failure_cleanup": {"edit_cleanup_required": False, "restoration_verified": True}}
    error = error_type("injected later integration generation failure")
    error.partial_result = partial

    def fail_integration(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(state.runner.legacy, "integration", fail_integration)
    with pytest.raises(error_type) as caught:
        state.runner.execute(state.cache, state.output, state.plan)
    assert caught.value is error
    record = read_record(state.output / "summary.json")
    assert record["status"] == "failed" and record["partial_result"] == partial
    assert "integration" not in record and "single_dataset" not in record and "linked_suite" not in record
    assert "edit" not in state.events and state.workspaces[0].closed
    if state.release == "v09":
        assert record["failure_phase"] == "integration"
        assert read_record(state.output / "partial-result.json") == partial


@pytest.mark.parametrize("lifecycle", ["v09"], indirect=True)
def test_partial_publication_failure_keeps_original_error_and_summary_evidence(lifecycle, monkeypatch):
    state = lifecycle
    partial = {"schema": "nwl-evaluation-report-v1", "status": "failed", "aggregate": None,
               "baseline": {"examples": [{"id": "retained-before-failure"}]}}
    error = RuntimeError("original measurement failed")
    error.partial_result = partial

    def fail_compare(*_args, **_kwargs):
        raise error

    original_write = state.runner.write

    def fail_partial(path, value):
        if path.name == "partial-result.json":
            raise OSError("partial file could not be written")
        original_write(path, value)

    monkeypatch.setattr(state.evaluation, "compare_evaluation", fail_compare)
    monkeypatch.setattr(state.runner, "write", fail_partial)
    with pytest.raises(RuntimeError) as caught:
        state.runner.execute(state.cache, state.output, state.plan)
    assert caught.value is error
    record = read_record(state.output / "summary.json")
    assert record["partial_result"] == partial
    assert record["partial_publication_error"] == {"type": "OSError", "message": "partial file could not be written"}
    assert record["failure_cleanup"]["restoration_verified"] is True
    assert state.workspaces[0].closed and not state.workspaces[0].active


def test_cleanup_failure_is_retained_without_claiming_restoration(lifecycle, monkeypatch):
    state = lifecycle
    def fail_compare(*_args, **_kwargs):
        raise RuntimeError("original comparison failure")
    def fail_undo(_workspace):
        raise OSError("cleanup could not restore edits")
    monkeypatch.setattr(state.evaluation, "compare_evaluation", fail_compare)
    monkeypatch.setattr(state.workspace_type, "undo", fail_undo)
    with pytest.raises(RuntimeError, match="original comparison failure"):
        state.runner.execute(state.cache, state.output, state.plan)
    record = read_record(state.output / "summary.json")
    assert record["error"]["message"] == "original comparison failure"
    cleanup = record["failure_cleanup"]
    assert cleanup["edit_cleanup_required"] is True and cleanup["restoration_verified"] is None
    assert cleanup["error"] == {"type": "OSError", "message": "cleanup could not restore edits"}
    assert state.workspaces[0].active is True and state.workspaces[0].closed


def test_summary_publication_failure_still_closes_restored_workspace(lifecycle, monkeypatch):
    state = lifecycle
    original = state.runner.write
    def failing_write(path, value):
        if path.name == "summary.json":
            raise OSError("summary publication failed")
        original(path, value)
    monkeypatch.setattr(state.runner, "write", failing_write)
    with pytest.raises(OSError, match="summary publication failed"):
        state.runner.execute(state.cache, state.output, state.plan)
    assert state.workspaces[0].closed and not state.workspaces[0].active
    assert state.runtimes[0].loaded == "source"
    assert state.events[-1] == "closed"
    assert (state.output / "integration.json").exists()
    assert (state.output / "single-dataset.json").exists()
    assert (state.output / "linked-suite.json").exists()
    assert not (state.output / "summary.json").exists()


@pytest.mark.parametrize("phase", ["download", "source_freeze", "plan_publication"])
def test_preflight_failure_retains_before_execution_record(lifecycle, monkeypatch, phase):
    state = lifecycle
    monkeypatch.setattr(sys, "argv", ["validate_v08_reference.py", "--cache", str(state.cache),
                                    "--output", str(state.output), "--model", "gpt2", "--download"])
    def forbidden_execute(*_args):
        raise AssertionError("Preflight failure must not begin model execution")
    monkeypatch.setattr(state.runner, "execute", forbidden_execute)
    if phase == "download":
        def failed_download(_cache, _model, download):
            assert download is True
            raise OSError("pinned model download failed")
        monkeypatch.setattr(state.runner.legacy, "source_assets", failed_download)
        error, message = OSError, "pinned model download failed"
    else:
        monkeypatch.setattr(state.runner, "make_plan", lambda *_args: copy.deepcopy(state.plan))
        if phase == "source_freeze":
            (state.source / "runtime.py").write_text("# Source changed after planning.\n", encoding="utf-8")
            error, message = ValueError, "Source changed during pre-forward archive"
        else:
            original = state.runner.write
            def failing_write(path, value):
                if path.name == "frozen-plan.json":
                    raise OSError("frozen plan publication failed")
                original(path, value)
            monkeypatch.setattr(state.runner, "write", failing_write)
            error, message = OSError, "frozen plan publication failed"
    with pytest.raises(error, match=message):
        state.runner.main()
    record = read_record(state.output / "preflight-failure.json")
    assert record == {"phase": "before_model_forward", "model_key": "gpt2", "type": error.__name__,
                      "message": message, "restoration": "No model execution started"}
    assert not (state.output / "execution-started.json").exists()
    assert not (state.output / "summary.json").exists()
    assert not state.workspaces and not state.runtimes
    if phase == "source_freeze":
        assert read_record(state.output / "frozen-plan.json") == state.plan


def test_partial_summary_write_does_not_suppress_durable_execution_failure(lifecycle, monkeypatch):
    state = lifecycle
    monkeypatch.setattr(sys, "argv", ["validate_v08_reference.py", "--cache", str(state.cache),
                                    "--output", str(state.output), "--model", "gpt2"])
    monkeypatch.setattr(state.runner, "make_plan", lambda *_args: copy.deepcopy(state.plan))
    for key in ("NWL_DEVICE", "NWL_MAX_RUNTIME_PARAMETERS", "NWL_MEMORY_BUDGET_MB",
                "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(key, state.runner.os.environ.get(key, ""))
    original = state.runner.write
    partial_bytes = b'{"status": "unfinished'
    def interrupted_summary(path, value):
        if path.name == "summary.json":
            path.write_bytes(partial_bytes)
            raise OSError("summary write was interrupted")
        original(path, value)
    monkeypatch.setattr(state.runner, "write", interrupted_summary)
    with pytest.raises(OSError, match="summary write was interrupted"):
        state.runner.main()
    assert state.workspaces[0].closed and not state.workspaces[0].active
    assert (state.output / "summary.json").read_bytes() == partial_bytes
    fallback = read_record(state.output / "execution-failure.json")
    assert fallback["model_key"] == "gpt2"
    assert fallback["type"] == "OSError"
    assert fallback["message"] == "summary write was interrupted"
    assert "No completed summary" in fallback["restoration"]
