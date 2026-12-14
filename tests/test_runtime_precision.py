"""Native SafeTensors precision and executable checkpoint restoration."""

import math

import pytest

from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors = pytest.importorskip("safetensors.torch")

from test_model_compatibility import hashes, make_model, small_cpu  # noqa: E402,F401


def _store_dtype(path, dtype, override=None):
    make_model(path, "qwen2", sharded=True)
    for shard in path.glob("model-*.safetensors"):
        source = safetensors.load_file(shard)
        stored = {name: value.to(dtype if not override or name != override[0] else override[1])
                  for name, value in source.items()}
        safetensors.save_file(stored, shard, metadata={"format": "pt"})


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_native_half_executes_with_exact_binding_and_smaller_buffer_estimate(tmp_path, monkeypatch, dtype):
    path = tmp_path / "qwen"
    torch_dtype = getattr(torch, dtype)
    _store_dtype(path, torch_dtype)
    source_files = hashes(path)
    example = {"prompt": "hello", "target": " world"}
    name, indices = "model.norm.weight", (0,)

    monkeypatch.delenv("NWL_EXECUTION_DTYPE", raising=False)
    with TensorWorkspace(path) as workspace:
        reference = ResearchRuntime(workspace).resource_estimate()
        assert reference["compute_dtype"] == "float32"
        assert reference["execution_precision"] == "reference"

    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "native")
    with TensorWorkspace(path) as workspace:
        lab = ResearchRuntime(workspace)
        report = lab.compatibility()
        assert report["status"] == "ready_to_load"
        assert lab.model is None
        assert report["execution_precision"] == "native"
        assert report["compute_dtype"] == dtype
        assert report["resources"]["estimated_parameter_bytes"] * 2 == reference["estimated_parameter_bytes"]
        budget = (report["resources"]["estimated_known_bytes"] + reference["estimated_known_bytes"]) / (2 * 1024**2)
        monkeypatch.setenv("NWL_MEMORY_BUDGET_MB", str(budget))
        assert lab.compatibility()["resources"]["within_configured_budget"]
        assert lab.verify()["execution_check"]["status"] == "passed"
        assert all(parameter.dtype == torch_dtype for parameter in lab.model.parameters())
        assert lab.provenance()["execution_precision"] == "native"
        assert lab.provenance()["compute_dtype"] == dtype

        parameter = lab._params[name]
        original = float(workspace.read_tensor(name)[indices])
        assert parameter[indices].item() == original
        baseline = lab.evaluate([example])["mean_score"]
        assert math.isfinite(baseline)
        assert math.isfinite(lab.rank([example], name, 1)["candidates"][0]["gradient"])
        before = parameter.detach().clone()
        with pytest.raises(InterruptedError):
            with lab._temporary_sparse(parameter, [indices], [0.0]):
                assert parameter[indices].item() == 0
                raise InterruptedError
        assert torch.equal(before, parameter)
        assert lab.evaluate([example])["mean_score"] == baseline
        assert lab.revision == 0 and workspace.history() == []

        workspace.edit(name, list(indices), original + 0.314159, expected_revision=0)
        lab.evaluate([example])
        assert parameter[indices].item() == float(workspace.read_tensor(name)[indices])
        workspace.undo()
        assert lab.evaluate([example])["mean_score"] == baseline
        assert torch.equal(before, parameter)

    assert hashes(path) == source_files


@pytest.mark.parametrize("mode", ["native", "typo"])
def test_mixed_precision_and_invalid_policy_leave_inspection_available(tmp_path, monkeypatch, mode):
    path = tmp_path / "mixed"
    name = "model.norm.weight"
    _store_dtype(path, torch.bfloat16, override=(name, torch.float64))
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", mode)
    with TensorWorkspace(path) as workspace:
        lab = ResearchRuntime(workspace)
        report = lab.compatibility()
        assert report["status"] == "inspection_only"
        assert report["compute_dtype"] is None
        assert report["operations"]["inspect"]["available"]
        assert report["blockers"][0]["code"] == "invalid_execution_precision"
        with pytest.raises(ValueError, match="NWL_EXECUTION_DTYPE"):
            lab.verify()
        assert lab.model is None
        assert workspace.read_tensor(name).shape == (16,)

    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    with TensorWorkspace(path) as workspace:
        lab = ResearchRuntime(workspace)
        assert lab.compatibility()["compute_dtype"] == "float64"
        assert lab.verify()["execution_check"]["status"] == "passed"


def test_wide_native_projection_supports_patching_and_sae(tmp_path, monkeypatch):
    from neural_weight_lab.interpretability import activation_patch, evaluate_sae, train_sae

    path = tmp_path / "wide-qwen"
    make_model(path, "qwen2")
    config = transformers.Qwen2Config.from_pretrained(path, local_files_only=True)
    config.intermediate_size = 8960
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1729)
        model = transformers.Qwen2ForCausalLM(config).eval().to(torch.bfloat16)
        model.save_pretrained(path, safe_serialization=True)
    module = "model.layers.0.mlp.up_proj"
    examples = [{"prompt": p, "target": "world"} for p in ("hello", "one", "red", "green")]
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "native")
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        result = activation_patch(runtime, "hello", "one", "world", module)
        assert result["activation_width"] == len(result["features"]) == 8960
        with pytest.raises(ValueError, match="dictionary exceeds"):
            train_sae(runtime, module, examples[:2], examples[2:], tmp_path / "too-large", n_features=128)
        directory = tmp_path / "sae"
        trained = train_sae(runtime, module, examples[:2], examples[2:], directory, n_features=8, steps=2)
        assert trained["manifest"]["input_width"] == 8960
        assert evaluate_sae(runtime, directory, examples[2:], feature_index=0)["revision"] == 0
        assert workspace.history() == [] and not runtime.model.get_submodule(module)._forward_hooks
