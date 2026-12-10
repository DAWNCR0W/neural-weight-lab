"""Reference-run boundaries and actual sparse-control restoration."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def reference(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("nwl_multimodel_reference_test", ROOT / "scripts" / "validate_multimodel_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_control_preserves_real_bf16_magnitudes_and_support(reference):
    torch = pytest.importorskip("torch")
    changes = [
        {"tensor": "norm", "indices": [0], "old_value": 1.0, "new_value": 1.0078125},
        {"tensor": "norm", "indices": [1], "old_value": 2.0, "new_value": 2.015625},
        {"tensor": "norm", "indices": [2], "old_value": 1.0, "new_value": 0.99609375},
    ]
    original = copy.deepcopy(changes)
    def quantize(name, value):
        return float(torch.tensor(value, dtype=torch.bfloat16))
    result, report = reference.sign_control(changes, quantize)
    assert changes == original
    assert result != changes
    assert [row["indices"] for row in result] == [row["indices"] for row in changes]
    assert [abs(row["new_value"] - row["old_value"]) for row in result] == [
        abs(row["new_value"] - row["old_value"]) for row in changes]
    assert report["reversible_coordinates"] == 2
    assert report["effective_squared_norms_exactly_equal"]
    assert report["policy_effective_l2"] == report["control_effective_l2"]
    assert reference.sign_control(changes, quantize) == (result, report)


def test_control_retains_degenerate_dtype_case_without_fabricating_random_effect(reference):
    torch = pytest.importorskip("torch")
    changes = [{"tensor": "norm", "indices": [0], "old_value": 1.0, "new_value": 0.99609375}]
    result, report = reference.sign_control(changes, lambda name, value: float(torch.tensor(value, dtype=torch.bfloat16)))
    assert result == changes
    assert report["identical_to_policy"]
    assert report["reversible_coordinates"] == 0
    assert report["sign_flips"] == 0
    assert not report["forced_first_reversible_flip"]


def test_rejected_policy_control_remains_zero(reference):
    result, report = reference.sign_control([], lambda *args: pytest.fail("No values should be quantized"))
    assert result == [] and report["identical_to_policy"]
    assert report["policy_effective_l2"] == report["control_effective_l2"] == 0


@pytest.mark.parametrize("extra", ["added_tokens.json", "adapter_config.json", "alternate.safetensors"])
def test_unpinned_loading_overrides_rejected_before_reading_or_downloading(reference, tmp_path, monkeypatch, extra):
    directory = tmp_path / "gpt2"
    directory.mkdir()
    (directory / extra).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(reference.arc, "obtain", lambda *args: pytest.fail("No source read should occur"))
    with pytest.raises(ValueError, match="Unexpected files"):
        reference.source_assets(tmp_path, "gpt2", download=True)


@pytest.mark.parametrize("relation", ["same", "inside", "parent"])
def test_output_and_model_cache_must_not_contain_each_other(reference, tmp_path, monkeypatch, relation):
    cache = tmp_path / "cache"
    output = cache if relation == "same" else cache / "results" if relation == "inside" else tmp_path
    monkeypatch.setattr(reference, "source_assets", lambda *args: pytest.fail("Output separation precedes source access"))
    monkeypatch.setattr(sys, "argv", ["reference", "--cache", str(cache), "--output", str(output), "--model", "gpt2"])
    with pytest.raises(ValueError, match="separate"):
        reference.main()
    assert not cache.exists()


def test_redaction_removes_nested_benchmark_text_and_applicable_patch(reference):
    raw = {"campaign": {"steps": [{"candidate_changes": [{"new_value": 3}],
                                   "report": {"examples": [{"id": "fixture", "prompt": "private prompt",
                                                            "target": "private target", "score": -3.0}]}}]},
           "policy": {"examples": [{"id": "fixture", "choices": ["private choice"], "answer": 0,
                                     "scores": {"sum": [-3.0, -4.0]}}]},
           "changes": [{"old_value": 1}], "test_dataset": {"prompt": "private prompt"}}
    result = reference.redact(raw)
    text = json.dumps(result)
    assert "private" not in text and "changes" not in text
    assert result["policy"]["examples"][0]["scores"] == {"sum": [-3.0, -4.0]}
    assert result["campaign"]["steps"][0]["report"]["examples"][0] == {"id": "fixture", "score": -3.0}
    assert raw["changes"] == [{"old_value": 1}]


@pytest.fixture(scope="module")
def demo_path(tmp_path_factory):
    pytest.importorskip("torch")
    from neural_weight_lab.runtime import create_demo
    return create_demo(tmp_path_factory.mktemp("reference-control") / "model")


@pytest.mark.parametrize("fail_during_score", [False, True])
def test_control_measurement_uses_real_state_and_restores_on_error(reference, demo_path, monkeypatch, fail_during_score):
    from neural_weight_lab.lm_eval_adapter import RuntimeHarnessEngine
    from neural_weight_lab.multiple_choice import _prepare_inputs, validate_multiple_choice
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    with TensorWorkspace(demo_path) as workspace:
        runtime = ResearchRuntime(workspace)
        engine = RuntimeHarnessEngine(runtime)
        dataset = validate_multiple_choice([{"id": "fixture", "prompt": "hello", "choices": [" world", " blue"],
                                            "answer": 0, "split": "holdout", "group": "fixture"}])
        prepared, _ = _prepare_inputs(engine, dataset, "holdout", None)
        baseline = reference.measure_changes(runtime, engine, prepared, [])
        index = runtime._encode(" world")[0]
        parameter = runtime._executable_parameter("head.bias")
        old = float(parameter[index].detach())
        changes = [{"tensor": "head.bias", "indices": [index], "old_value": old, "new_value": old + 0.2}]
        before, before_ws = reference.loaded_state(runtime), reference.workspace_state(runtime)
        actual_score = engine._score_ids
        observed = []

        def observe_and_score(*args):
            observed.append(float(parameter[index].detach()))
            if fail_during_score:
                raise RuntimeError("Injected scoring failure after applying sparse control")
            return actual_score(*args)

        monkeypatch.setattr(engine, "_score_ids", observe_and_score)
        if fail_during_score:
            with pytest.raises(RuntimeError, match="Injected scoring failure"):
                reference.measure_changes(runtime, engine, prepared, changes)
        else:
            result = reference.measure_changes(runtime, engine, prepared, changes)
            assert math.isfinite(result["aggregate"]["gold_margin"])
            assert result["examples"][0]["scores"] != baseline["examples"][0]["scores"]
        assert observed and all(value == pytest.approx(old + 0.2) for value in observed)
        assert before == reference.loaded_state(runtime)
        assert before_ws == reference.workspace_state(runtime)


@pytest.mark.parametrize("phase", ["chat_template_generation", "edited"])
@pytest.mark.parametrize("error_type,status", [(RuntimeError, "failed"), (KeyboardInterrupt, "cancelled")])
def test_integration_preserves_earlier_generation_and_restores_on_later_failure(
        reference, demo_path, monkeypatch, phase, error_type, status):
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    with TensorWorkspace(demo_path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        runtime.tokenizer = SimpleNamespace(chat_template="authored fixture",
            apply_chat_template=lambda *_args, **_kwargs: "good")
        before = reference.loaded_state(runtime)
        protocol = {**reference.INTEGRATION, "examples": [{"prompt": "hello", "target": " world"}],
                    "completion_prompt": "hello", "max_new_tokens": 2}
        frozen = {"protocol": protocol, "model": {"tensor": "head.bias"}}
        evaluate, predict = runtime.evaluate, runtime.predict
        observed_scores, observed_generations = [], []
        error = error_type("injected later integration failure")

        def score(examples):
            if phase == "edited" and workspace.revision == 1:
                raise error
            result = evaluate(examples)
            observed_scores.append(copy.deepcopy(result))
            return result

        def generate(*args, **kwargs):
            if phase == "chat_template_generation" and observed_generations:
                raise error
            result = predict(*args, **kwargs)
            observed_generations.append(copy.deepcopy(result))
            return result

        monkeypatch.setattr(runtime, "evaluate", score)
        monkeypatch.setattr(runtime, "predict", generate)
        with pytest.raises(error_type) as caught:
            reference.integration(runtime, frozen)
        assert caught.value is error
        partial = caught.value.partial_result
        assert partial["status"] == status and partial["phase"] == phase
        assert partial["aggregate"] is None and "measured_mean_score_delta" not in partial
        assert partial["baseline"] == observed_scores[0]
        assert partial["generation"] == observed_generations[0]
        assert partial["chat_template_generation"]["available"] is True
        assert partial["chat_template_generation"]["rendered_prompt"] == "good"
        cleanup = partial["failure_cleanup"]
        assert cleanup["restoration_verified"] is True
        assert cleanup["edit_cleanup_required"] is (phase == "edited")
        if phase == "edited":
            assert partial["chat_template_generation"]["result"] == observed_generations[1]
            assert partial["edit"]["revision"] == 1 and cleanup["undo"]["revision"] == 2
            assert "edited" not in partial and "restored" not in partial
        else:
            assert "result" not in partial["chat_template_generation"]
            assert "edit" not in partial and workspace.history() == []
        assert workspace.patch()["edits"] == []
        assert reference.loaded_state(runtime) == before
        json.dumps(partial, allow_nan=False)


def test_integration_retains_cleanup_failure_without_masking_original_observation_error(reference, demo_path, monkeypatch):
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    with TensorWorkspace(demo_path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        runtime.tokenizer = SimpleNamespace(chat_template=None)
        protocol = {**reference.INTEGRATION, "examples": [{"prompt": "hello", "target": " world"}],
                    "completion_prompt": "hello", "max_new_tokens": 2}
        real_evaluate = runtime.evaluate
        error = RuntimeError("edited scoring failed")

        def score(examples):
            if workspace.revision == 1:
                raise error
            return real_evaluate(examples)

        def fail_undo():
            raise OSError("integration cleanup failed")

        monkeypatch.setattr(runtime, "evaluate", score)
        monkeypatch.setattr(workspace, "undo", fail_undo)
        with pytest.raises(RuntimeError) as caught:
            reference.integration(runtime, {"protocol": protocol, "model": {"tensor": "head.bias"}})
        assert caught.value is error
        partial = error.partial_result
        assert partial["generation"]["completion"] and partial["baseline"]["examples"]
        assert partial["failure_cleanup"]["restoration_verified"] is None
        assert partial["failure_cleanup"]["error"] == {"type": "OSError", "message": "integration cleanup failed"}
        assert workspace.patch()["edits"]


def test_historical_exclusions_cover_all_prior_test_and_campaign_inputs(reference):
    previous = reference.known_prior_ids()
    old = json.loads((ROOT / reference.PRIOR_RECORDS[0]).read_text())
    later = json.loads((ROOT / reference.PRIOR_RECORDS[1]).read_text())
    assert len(set(old["dataset"]["selected_ids"]["test"]) | set(later["dataset"]["test"]["selected_ids"])) == 128
    for cohort in old["dataset"]["selected_ids"].values():
        assert set(cohort).issubset(previous)
    for condition in later["dataset"]["seed_conditions"].values():
        for cohort in condition["selected_ids"].values():
            assert set(cohort).issubset(previous)


def test_scientific_predeclaration_bytes_and_integration_parameters_stay_fixed(reference):
    assert reference.arc.digest(ROOT / reference.PREDECLARATION) == reference.PREDECLARATION_SHA256
    declaration = json.loads((ROOT / reference.PREDECLARATION).read_text())
    for key, value in declaration["integration"].items():
        if key != "tensor_selection":
            assert reference.INTEGRATION[key] == value
    assert reference.QWEN_REVISION == declaration["editing"]["model_revision"]


def test_failed_source_and_readiness_checks_still_save_failed_summary(reference, tmp_path, monkeypatch):
    """Exercise the real finalization path without allocating a pretrained model."""
    torch = pytest.importorskip("torch")
    import neural_weight_lab.runtime as runtime_module
    import neural_weight_lab.tensors as tensors_module

    changed = {"value": False}

    class Workspace:
        def __init__(self, path):
            pass

        def close(self):
            pass

    class Runtime:
        def __init__(self, workspace):
            pass

        def compatibility(self):
            if changed["value"]:
                raise ValueError("Source metadata changed after measurement")
            return {"status": "ready_to_load"}

        def verify(self):
            return {"execution_check": {"status": "passed"}}

    def assets(*args):
        if changed["value"]:
            raise ValueError("Pinned source hash changed after measurement")
        return []

    def measurement(*args):
        changed["value"] = True
        return {"scope": "Offline finalization guard fixture"}

    def definition(args, source):
        return {"model": {"repository": "fixture/model", "revision": "a" * 40},
                "source_code_sha256": {}, "assets": [], "scientific_predeclaration_sha256": "b" * 64,
                "environment": {}, "packages": {}, "python": "fixture", "protocol": {}}

    monkeypatch.setattr(tensors_module, "TensorWorkspace", Workspace)
    monkeypatch.setattr(runtime_module, "ResearchRuntime", Runtime)
    monkeypatch.setattr(reference, "source_assets", assets)
    monkeypatch.setattr(reference, "definition", definition)
    monkeypatch.setattr(reference, "integration", measurement)
    monkeypatch.setattr(reference, "code_identity", lambda: {})
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda n: None)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda value: None)
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(reference.os, "environ", reference.os.environ.copy())
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["reference", "--cache", str(tmp_path / "cache"), "--output", str(output), "--model", "gpt2"])
    with pytest.raises(AssertionError, match="Source files changed"):
        reference.main()
    report = json.loads((output / "summary.json").read_text())
    assert report["status"] == "failed"
    assert report["source_files_unchanged"] is False
    assert report["compatibility_after_load"] is None
    assert report["source_verification_error"]["type"] == "ValueError"
    assert report["compatibility_after_error"]["type"] == "ValueError"
    assert report["result"] == {"scope": "Offline finalization guard fixture"}
