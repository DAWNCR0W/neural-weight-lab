"""Real tiny native architectures; these are software checks, not quality scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from neural_weight_lab.compatibility import model_context_limit
from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

FAMILIES = {
    "gpt2": ("GPT2Config", "GPT2LMHeadModel", "transformer.ln_f.weight"),
    "llama": ("LlamaConfig", "LlamaForCausalLM", "model.norm.weight"),
    "qwen2": ("Qwen2Config", "Qwen2ForCausalLM", "model.norm.weight"),
    "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", "model.norm.weight"),
    "gemma2": ("Gemma2Config", "Gemma2ForCausalLM", "model.norm.weight"),
    "opt": ("OPTConfig", "OPTForCausalLM", "model.decoder.final_layer_norm.weight"),
    "gpt_neox": ("GPTNeoXConfig", "GPTNeoXForCausalLM", "gpt_neox.final_layer_norm.weight"),
    "phi3": ("Phi3Config", "Phi3ForCausalLM", "model.norm.weight"),
    "mixtral": ("MixtralConfig", "MixtralForCausalLM", "model.norm.weight"),
    "qwen2_moe": ("Qwen2MoeConfig", "Qwen2MoeForCausalLM", "model.norm.weight"),
    "qwen3_moe": ("Qwen3MoeConfig", "Qwen3MoeForCausalLM", "model.norm.weight"),
}
VOCAB = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "hello": 3, "world": 4, "blue": 5,
         "one": 6, "two": 7, "three": 8, "red": 9, "green": 10, "the": 11}


def make_model(path: Path, family="llama", *, sharded=False, return_dict=True):
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    common = dict(vocab_size=len(VOCAB), hidden_size=16, intermediate_size=32,
                  num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                  max_position_embeddings=64, bos_token_id=1, eos_token_id=2, pad_token_id=0,
                  attention_dropout=0.0, return_dict=return_dict)
    if family == "gpt2":
        common.update(n_embd=16, n_layer=1, n_head=2, n_positions=64, n_ctx=64,
                      resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    elif family == "opt":
        common.update(ffn_dim=32, word_embed_proj_dim=16, dropout=0.0)
    elif family in {"gemma2", "qwen3"}:
        common.update(head_dim=8)
        if family == "gemma2":
            common.update(sliding_window=32, query_pre_attn_scalar=8)
    elif family == "gpt_neox":
        common.update(rotary_pct=0.5, hidden_dropout=0.0)
    elif family == "phi3":
        common.update(original_max_position_embeddings=64, resid_pdrop=0.0, embd_pdrop=0.0)
    elif family in {"mixtral", "qwen2_moe", "qwen3_moe"}:
        common.update(num_experts_per_tok=1, num_local_experts=4, num_experts=4,
                      moe_intermediate_size=16, shared_expert_intermediate_size=16,
                      output_router_logits=False)
    config = getattr(transformers, FAMILIES[family][0])(**common)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7201)
        model = getattr(transformers, FAMILIES[family][1])(config).eval()
        ids = torch.tensor([[3, 4]], dtype=torch.long)
        config.return_dict = True
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False, return_dict=True).logits
            reference = float(torch.log_softmax(logits.float(), -1)[0, 0, 4])
        config.return_dict = return_dict
        model.save_pretrained(path, safe_serialization=True, max_shard_size="1KB" if sharded else "1GB")
    tokenizer = tokenizers.Tokenizer(WordLevel(VOCAB, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", bos_token="[BOS]",
                                         eos_token="[EOS]", pad_token="[UNK]").save_pretrained(path)
    return reference


@pytest.fixture(autouse=True)
def small_cpu(monkeypatch):
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.delenv("NWL_MEMORY_BUDGET_MB", raising=False)
    monkeypatch.delenv("NWL_MAX_RUNTIME_PARAMETERS", raising=False)
    yield
    torch.set_num_threads(old)


def hashes(path):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir() if p.is_file()}


@pytest.mark.parametrize("family", FAMILIES)
def test_native_family_executes_gradient_edit_undo_and_preserves_sources(tmp_path, family):
    path = tmp_path / family
    reference = make_model(path, family)
    before_files = hashes(path)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        report = runtime.compatibility()
        assert report["model_type"] == family
        assert report["status"] == "ready_to_load"
        assert report["synthetic_architecture_tested"]
        assert report["context"] == {"model_limit": 64, "runtime_limit": 512, "effective_limit": 64}
        assert runtime.model is None
        result = runtime.verify()
        assert result["status"] == "loaded"
        assert result["execution_check"]["checked_revision"] == 0
        assert result["execution_check"]["finite_logits"]
        example = {"prompt": "hello", "target": " world"}
        baseline = runtime.evaluate([example])["mean_score"]
        assert baseline == pytest.approx(reference, abs=2e-6)
        assert runtime.predict("hello", 2)["generated_tokens"] >= 1
        parameter_name = FAMILIES[family][2]
        flags = [parameter.requires_grad for parameter in runtime.model.parameters()]
        candidate = runtime.rank([example], parameter_name, 1)["candidates"][0]
        assert abs(candidate["gradient"]) > 1e-7
        probe = runtime.sensitivity("hello", " world", parameter_name, candidate["indices"], 0.001)
        assert probe["absolute_error"] < 5e-5
        assert [parameter.requires_grad for parameter in runtime.model.parameters()] == flags
        assert runtime.evaluate([example])["mean_score"] == baseline
        assert workspace.history() == []
        selected = tuple(candidate["indices"])
        original = float(workspace.read_tensor(parameter_name)[selected])
        workspace.edit(parameter_name, list(selected), original + 0.2, expected_revision=0)
        assert runtime.compatibility()["execution_check"] is None
        edited = runtime.evaluate([example])["mean_score"]
        assert abs(edited - baseline) > 1e-7
        assert runtime._params[parameter_name][selected].item() == float(workspace.read_tensor(parameter_name)[selected])
        assert runtime.verify()["execution_check"]["checked_revision"] == 1
        workspace.undo()
        assert runtime.compatibility()["execution_check"] is None
        assert runtime.evaluate([example])["mean_score"] == baseline
    assert hashes(path) == before_files


def test_sharded_qwen_uses_complete_workspace_and_single_shard_is_blocked(tmp_path):
    path = tmp_path / "qwen"
    reference = make_model(path, "qwen2", sharded=True)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        assert runtime.verify()["execution_check"]["status"] == "passed"
        assert runtime.evaluate([{"prompt": "hello", "target": " world"}])["mean_score"] == pytest.approx(reference, abs=2e-6)
    shard = next(path.glob("model-*.safetensors"))
    with TensorWorkspace(shard) as workspace:
        report = ResearchRuntime(workspace).compatibility()
        assert report["status"] == "inspection_only"
        assert any(item["code"] in {"single_shard", "incomplete_source"} for item in report["blockers"])


@pytest.mark.parametrize("family", ["mixtral", "qwen2_moe", "qwen3_moe"])
def test_moe_routed_and_unrouted_experts_have_measured_effects_and_restore_state(tmp_path, family):
    """A conditional expert can have zero effect without being globally unused."""
    import random
    import numpy as np

    path = tmp_path / family
    reference = make_model(path, family, sharded=family == "qwen3_moe")
    original_files = hashes(path)
    independent = getattr(transformers, FAMILIES[family][1]).from_pretrained(path, local_files_only=True).eval()
    with torch.no_grad():
        output = independent(input_ids=torch.tensor([[VOCAB["hello"]]]), use_cache=False,
                             output_router_logits=True, return_dict=True)
    router_logits = output.router_logits[0]
    assert tuple(router_logits.shape) == (1, 4)
    routed = int(router_logits.argmax(-1)[0])
    unrouted = next(index for index in range(4) if index != routed)
    expert_name = ("model.layers.0.block_sparse_moe.experts.{}.w2.weight" if family == "mixtral"
                   else "model.layers.0.mlp.experts.{}.down_proj.weight")
    example = {"prompt": "hello", "target": " world"}
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
        assert runtime.verify()["execution_check"]["status"] == "passed"
        baseline_state = {name: value.clone() for name, value in runtime.model.state_dict().items()}
        parameters = list(runtime.model.parameters())
        for index, parameter in enumerate(parameters):
            parameter.requires_grad_(index % 2 == 0)
            parameter.grad = torch.full_like(parameter, 0.25)
        flags, buffers = [parameter.requires_grad for parameter in parameters], [parameter.grad for parameter in parameters]
        baseline = runtime.evaluate([example])["mean_score"]
        assert baseline == pytest.approx(reference, abs=2e-6)
        for expert, active in ((routed, True), (unrouted, False)):
            name = expert_name.format(expert)
            candidate = runtime.rank([example], name, 1)["candidates"][0]
            if active:
                assert abs(candidate["gradient"]) > 1e-7
            else:
                assert candidate["gradient"] == 0.0
            measured = runtime.sensitivity("hello", " world", name, candidate["indices"], 0.02)
            if active:
                assert abs(measured["actual_change"]) > 1e-7
                assert measured["absolute_error"] < 5e-5
            else:
                assert measured["actual_change"] == measured["predicted_change"] == 0.0
            assert runtime.evaluate([example])["mean_score"] == baseline
            assert all(torch.equal(baseline_state[key], value) for key, value in runtime.model.state_dict().items())
            coordinate = tuple(candidate["indices"])
            original = float(workspace.read_tensor(name)[coordinate])
            workspace.edit(name, list(coordinate), original + 0.2, workspace.revision)
            changed = runtime.evaluate([example])["mean_score"]
            assert runtime._params[name][coordinate].item() == float(workspace.read_tensor(name)[coordinate])
            assert abs(changed - baseline) > 1e-7 if active else changed == baseline
            workspace.undo()
            assert runtime.evaluate([example])["mean_score"] == baseline
            assert workspace.summary()["edits"] == 0
            assert all(torch.equal(baseline_state[key], value) for key, value in runtime.model.state_dict().items())
        assert [parameter.requires_grad for parameter in parameters] == flags
        assert all(parameter.grad is original and torch.equal(original, torch.full_like(original, 0.25))
                   for parameter, original in zip(parameters, buffers))
        assert not any(module._forward_hooks or module._forward_pre_hooks for module in runtime.model.modules())
        assert random.getstate() == python_state
        current = np.random.get_state()
        assert current[0] == numpy_state[0] and np.array_equal(current[1], numpy_state[1]) and current[2:] == numpy_state[2:]
        assert torch.equal(torch.get_rng_state(), torch_state)
    assert hashes(path) == original_files


@pytest.mark.parametrize("mutation,code", [
    (lambda c: c.update(model_type="unimplemented_model"), "unsupported_architecture"),
    (lambda c: c.update(model_type=["llama"]), "unsupported_architecture"),
    (lambda c: c.update(quantization_config={"quant_method": "gptq", "bits": 4}), "quantized_execution"),
    (lambda c: c.update(is_encoder_decoder=True), "unsupported_architecture"),
    (lambda c: c.update(vision_config={}), "unsupported_architecture"),
])
def test_metadata_rejects_known_execution_blockers_without_weights(tmp_path, monkeypatch, mutation, code):
    path = tmp_path / "model"
    make_model(path)
    config = json.loads((path / "config.json").read_text())
    mutation(config)
    (path / "config.json").write_text(json.dumps(config))
    with TensorWorkspace(path) as workspace:
        def forbidden(*args, **kwargs):
            raise AssertionError("Preflight must not read tensors or allocate models")
        monkeypatch.setattr(workspace, "read_tensor", forbidden)
        monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", forbidden)
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", forbidden)
        runtime = ResearchRuntime(workspace)
        report = runtime.compatibility()
        assert not report["available"]
        assert code in {item["code"] for item in report["blockers"]}
        assert report["operations"]["inspect"]["available"]
        assert report["operations"]["edit"]["available"]
        assert runtime.model is None


@pytest.mark.parametrize("value", ["[]", "{bad", '"llama"', "x" * (1_048_576 + 1)])
def test_invalid_configuration_is_a_readiness_result(tmp_path, value):
    path = tmp_path / "model"
    make_model(path)
    (path / "config.json").write_text(value)
    with TensorWorkspace(path) as workspace:
        report = ResearchRuntime(workspace).compatibility()
        assert report["status"] == "inspection_only"
        assert "invalid_config" in {item["code"] for item in report["blockers"]}


@pytest.mark.parametrize("variable,value", [("NWL_MAX_RUNTIME_PARAMETERS", "invalid"),
                                           ("NWL_MAX_RUNTIME_PARAMETERS", "0"),
                                           ("NWL_MEMORY_BUDGET_MB", "nan"),
                                           ("NWL_MEMORY_BUDGET_MB", "-1"),
                                           ("NWL_DEVICE", "typo")])
def test_invalid_resource_configuration_is_actionable(tmp_path, monkeypatch, variable, value):
    path = tmp_path / "model"
    make_model(path)
    monkeypatch.setenv(variable, value)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        report = runtime.compatibility()
        assert report["status"] == "inspection_only"
        assert "invalid_resources" in {item["code"] for item in report["blockers"]}
        assert runtime.model is None


def test_unknown_context_and_custom_serialized_tokenizer_are_explicit(tmp_path):
    path = tmp_path / "model"
    make_model(path)
    config = json.loads((path / "config.json").read_text())
    config.pop("max_position_embeddings")
    (path / "config.json").write_text(json.dumps(config))
    (path / "tokenizer.json").rename(path / "custom-tokenizer.json")
    token_config = json.loads((path / "tokenizer_config.json").read_text())
    token_config["tokenizer_file"] = "custom-tokenizer.json"
    (path / "tokenizer_config.json").write_text(json.dumps(token_config))
    with TensorWorkspace(path) as workspace:
        report = ResearchRuntime(workspace).compatibility()
        assert report["available"]
        assert report["context"]["model_limit"] is None
        assert report["context"]["effective_limit"] == 512
        assert "unknown_context" in {item["code"] for item in report["warnings"]}
        assert report["tokenizer_files"] == ["custom-tokenizer.json"]


def test_missing_tokenizer_is_inspection_only(tmp_path):
    path = tmp_path / "model"
    make_model(path)
    (path / "tokenizer.json").unlink()
    with TensorWorkspace(path) as workspace:
        report = ResearchRuntime(workspace).compatibility()
        assert "missing_tokenizer" in {item["code"] for item in report["blockers"]}
        assert report["operations"]["inspect"]["available"]


def test_return_dict_false_checkpoint_and_generation_eos_list(tmp_path, monkeypatch):
    path = tmp_path / "model"
    make_model(path, "llama", return_dict=False)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        assert runtime.verify()["execution_check"]["status"] == "passed"
        runtime.model.generation_config.eos_token_id = [6, 7]
        def logits(ids):
            value = torch.zeros((1, ids.shape[1], len(VOCAB)))
            value[..., 7] = 10
            return value
        monkeypatch.setattr(runtime, "_logits", logits)
        prediction = runtime.predict("hello", 4)
        assert prediction["generated_tokens"] == 1
        assert prediction["completion"] == "two"


@pytest.mark.parametrize("stop", [1, 2, 3])
def test_execution_check_cancellation_preserves_existing_state(tmp_path, stop):
    path = tmp_path / "model"
    make_model(path)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime.verify()
        state = {name: value.clone() for name, value in runtime.model.state_dict().items()}
        flags = [parameter.requires_grad for parameter in runtime.model.parameters()]
        hooks = [dict(module._forward_hooks) for module in runtime.model.modules()]
        calls = 0
        def cancel():
            nonlocal calls
            calls += 1
            if calls == stop:
                raise RuntimeError("cancelled")
        with pytest.raises(RuntimeError, match="cancelled"):
            runtime.verify(cancel_check=cancel)
        assert all(torch.equal(state[name], value) for name, value in runtime.model.state_dict().items())
        assert [parameter.requires_grad for parameter in runtime.model.parameters()] == flags
        assert [dict(module._forward_hooks) for module in runtime.model.modules()] == hooks
        assert workspace.summary()["revision"] == 0
        # Cancellation before a new check starts leaves the previous check
        # valid; once started, no incomplete result is labeled successful.
        check = runtime.compatibility()["execution_check"]
        if stop > 1:
            assert check is None
        else:
            assert check["status"] == "passed"


@pytest.mark.parametrize("fail", [False, True])
def test_gradient_operations_preserve_existing_flags_and_gradient_buffers(tmp_path, monkeypatch, fail):
    path = tmp_path / "model"
    make_model(path)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime.verify()
        parameters = list(runtime.model.parameters())
        for i, parameter in enumerate(parameters):
            parameter.requires_grad_(i % 2 == 0)
            parameter.grad = torch.full_like(parameter, 0.125)
        flags = [parameter.requires_grad for parameter in parameters]
        grad_objects = [parameter.grad for parameter in parameters]
        if fail:
            def broken(*args, **kwargs):
                raise ValueError("simulated scoring failure")
            monkeypatch.setattr(runtime, "_score", broken)
            with pytest.raises(ValueError, match="simulated"):
                runtime.rank([{"prompt": "hello", "target": " world"}], "model.norm.weight", 1)
        else:
            runtime.rank([{"prompt": "hello", "target": " world"}], "model.norm.weight", 1)
            runtime.sensitivity("hello", " world", "model.norm.weight", [0], 0.01)
            runtime.ablate([{"prompt": "hello", "target": " world"}], "model.norm.weight", rows=1, cols=1)
        assert [parameter.requires_grad for parameter in parameters] == flags
        assert all(parameter.grad is original and torch.equal(parameter.grad, torch.full_like(parameter, 0.125))
                   for parameter, original in zip(parameters, grad_objects))


def test_context_keys_are_conservative_and_ignore_sentinels():
    assert model_context_limit({"n_positions": 64, "n_ctx": 128}) == 64
    assert model_context_limit({"max_seq_len": 32}) == 32
    assert model_context_limit({"seq_length": 128}) == 128
    assert model_context_limit({"max_position_embeddings": None, "n_ctx": -1}) is None
    assert model_context_limit({"max_position_embeddings": True, "n_positions": 10**30}) is None


def test_declared_tokenizer_file_changes_invalidate_runtime_identity(tmp_path):
    path = tmp_path / "model"
    make_model(path)
    (path / "tokenizer.json").rename(path / "custom-tokenizer.json")
    config = json.loads((path / "tokenizer_config.json").read_text())
    config["tokenizer_file"] = "custom-tokenizer.json"
    (path / "tokenizer_config.json").write_text(json.dumps(config))
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        assert runtime.compatibility()["available"]
        declared = path / "custom-tokenizer.json"
        declared.write_text(declared.read_text() + "\n")
        report = runtime.compatibility()
        assert report["status"] == "inspection_only"
        assert "metadata_changed" in {item["code"] for item in report["blockers"]}
        assert runtime.model is None


def test_successful_metadata_check_never_loads_model_tokenizer_or_tensor_values(tmp_path, monkeypatch):
    path = tmp_path / "model"
    make_model(path)
    with TensorWorkspace(path) as workspace:
        def forbidden(*args, **kwargs):
            raise AssertionError("Metadata checks must not allocate a model or read weight values")
        monkeypatch.setattr(workspace, "read_tensor", forbidden)
        monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", forbidden)
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", forbidden)
        runtime = ResearchRuntime(workspace)
        assert runtime.compatibility()["status"] == "ready_to_load"
        assert runtime.model is None


def test_failed_forward_clears_previous_execution_success_without_changing_weights(tmp_path, monkeypatch):
    path = tmp_path / "model"
    make_model(path)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        assert runtime.verify()["execution_check"]["status"] == "passed"
        before = {name: value.clone() for name, value in runtime.model.state_dict().items()}
        monkeypatch.setattr(runtime, "_logits", lambda ids: torch.full((1, 1, len(VOCAB)), float("nan")))
        with pytest.raises(ValueError, match="non-finite"):
            runtime.verify()
        assert runtime.compatibility()["execution_check"] is None
        assert runtime.compatibility()["status"] == "loaded"
        assert all(torch.equal(before[name], value) for name, value in runtime.model.state_dict().items())
        assert workspace.summary()["revision"] == 0


def test_execution_check_preserves_random_generators_across_lazy_load(tmp_path, monkeypatch):
    import random
    import numpy as np

    path = tmp_path / "model"
    make_model(path)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
        original = runtime._ensure_model
        def consuming_load(*args, **kwargs):
            random.random()
            np.random.random()
            torch.rand(3)
            return original(*args, **kwargs)
        monkeypatch.setattr(runtime, "_ensure_model", consuming_load)
        assert runtime.verify()["execution_check"]["status"] == "passed"
        assert random.getstate() == python_state
        current = np.random.get_state()
        assert current[0] == numpy_state[0] and np.array_equal(current[1], numpy_state[1]) and current[2:] == numpy_state[2:]
        assert torch.equal(torch.get_rng_state(), torch_state)


@pytest.mark.parametrize("global_hook", [False, True])
def test_execution_check_rejects_existing_forward_hooks_without_removing_them(tmp_path, global_hook):
    path = tmp_path / "model"
    make_model(path)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime.verify()
        called = []
        def observe(*_args):
            called.append(True)
        if global_hook:
            from torch.nn.modules.module import register_module_forward_hook
            handle = register_module_forward_hook(observe)
        else:
            handle = runtime.model.register_forward_hook(observe)
        try:
            with pytest.raises(ValueError, match="forward hooks"):
                runtime.verify()
            assert not called
            assert runtime.compatibility()["execution_check"] is None
            # The caller's hook remains registered after rejection.
            runtime._logits(torch.tensor([[1]], device=runtime._device))
            assert called
        finally:
            handle.remove()


def test_configuration_read_is_bounded_even_when_stat_size_is_stale(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from neural_weight_lab.compatibility import read_config, MAX_CONFIG_BYTES

    path = tmp_path / "config.json"
    path.write_text(" " * (MAX_CONFIG_BYTES + 1))
    original_stat = Path.stat
    def stale_stat(item, *args, **kwargs):
        if item == path:
            return SimpleNamespace(st_size=1)
        return original_stat(item, *args, **kwargs)
    monkeypatch.setattr(Path, "stat", stale_stat)
    with pytest.raises(ValueError, match="1 MiB"):
        read_config(path)
