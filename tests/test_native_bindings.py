"""Check stored coordinates against independent packed Transformers forwards."""
import json

import pytest

from neural_weight_lab.compatibility import SYNTHETICALLY_TESTED_FAMILIES, TEXT_CAUSAL_TYPES
from neural_weight_lab.expert_catalog import inspect_expert_catalog
from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.studio_readout import capture
from neural_weight_lab.studio_replay import inspect_coordinate
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_model_compatibility import FAMILIES, VOCAB, hashes, small_cpu  # noqa: E402,F401
from test_model_expansion import FAMILY_CASES, _tiny  # noqa: E402


def test_preflight_reports_exactly_the_exercised_families():
    assert SYNTHETICALLY_TESTED_FAMILIES == FAMILIES.keys() | FAMILY_CASES.keys()
    assert SYNTHETICALLY_TESTED_FAMILIES <= TEXT_CAUSAL_TYPES


@pytest.mark.parametrize("family", ["qwen3_next", "qwen3_5_moe_text", "qwen4_moe_text"])
def test_expert_projection_storage_autograd_and_undo(tmp_path, family):
    reference = _tiny(family, tmp_path)
    original = hashes(tmp_path)
    ids = torch.tensor([[VOCAB["hello"], VOCAB["the"]]])
    target = VOCAB["blue"]
    experts = reference.model.layers[0].mlp.experts

    def score():
        return reference(input_ids=ids, use_cache=False).logits[0, -1].float().log_softmax(-1)[target]

    baseline = score()
    gate_up, down = torch.autograd.grad(baseline, (experts.gate_up_proj, experts.down_proj))
    examples = [{"prompt": "hello the", "target": "blue"}]
    with TensorWorkspace(tmp_path) as workspace:
        runtime = ResearchRuntime(workspace)
        catalog = inspect_expert_catalog(runtime)
        assert catalog["status"] == "supported", catalog["issues"]
        assert catalog["layers"][0]["experts"][-1]["kind"] == "shared"
        assert runtime.evaluate(examples)["mean_score"] == pytest.approx(baseline.item(), abs=2e-6)
        packed = runtime.model.model.layers[0].mlp.experts
        for projection, gradients, native in (
            ("gate_proj", gate_up.chunk(2, dim=1)[0], packed.gate_up_proj.detach().chunk(2, dim=1)[0]),
            ("up_proj", gate_up.chunk(2, dim=1)[1], packed.gate_up_proj.detach().chunk(2, dim=1)[1]),
            ("down_proj", down, packed.down_proj.detach()),
        ):
            expert = int(gradients.abs().flatten(1).amax(-1).argmax())
            name = f"model.layers.0.mlp.experts.{expert}.{projection}.weight"
            parameter = runtime._params[name]
            assert parameter.is_leaf and parameter.data_ptr() == native[expert].data_ptr()
            actual = runtime._gradient(examples, parameter)
            expected = gradients[expert]
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-7)
            assert expected.abs().max() > 0
            row, column = divmod(int(expected.abs().argmax()), expected.shape[-1])
            trace = capture(runtime, ["hello the"])
            info = inspect_coordinate(runtime, trace, name, [row, column])
            assert info["mechanism"]["expert"] == expert
            initial = parameter.detach().clone()
            value = float(initial[row, column]) + 0.25
            workspace.edit(name, [row, column], value, workspace.revision)
            changed = runtime.evaluate(examples)["mean_score"]
            independent = experts.down_proj if projection == "down_proj" else experts.gate_up_proj
            index = (expert, row + (initial.shape[0] if projection == "up_proj" else 0), column)
            with torch.no_grad():
                saved = independent[index].clone()
                independent[index] = value
                try:
                    assert changed == pytest.approx(score().item(), abs=2e-6)
                finally:
                    independent[index] = saved
            assert torch.count_nonzero(parameter.detach() != initial) == 1
            workspace.undo()
            assert runtime.evaluate(examples)["mean_score"] == pytest.approx(baseline.item(), abs=2e-6)
            assert torch.equal(parameter, initial)
    assert hashes(tmp_path) == original


@pytest.mark.parametrize("flag,value", [("is_causal", False), ("use_bidirectional_attention", "all")])
def test_noncausal_attention_is_inspection_only(tmp_path, flag, value):
    _tiny("gemma4_text", tmp_path)
    path = tmp_path / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config[flag] = value
    path.write_text(json.dumps(config), encoding="utf-8")
    with TensorWorkspace(tmp_path) as workspace:
        runtime = ResearchRuntime(workspace)
        report = runtime.compatibility()
        assert not report["available"]
        assert "noncausal_attention" in {item["code"] for item in report["blockers"]}
        assert runtime.model is None
