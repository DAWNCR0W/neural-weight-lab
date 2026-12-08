"""Independent tiny-model tests for the optional framework alignment contract."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pytest

from neural_weight_lab import framework_alignment as alignment


EXAMPLES = [{"prompt": "hello world", "target": " blue one"},
            {"prompt": "one two", "target": " world"}]


@pytest.mark.parametrize("profiles", [[], ["guess"], ["raw", "raw"], "raw", [1]])
def test_alignment_rejects_unknown_or_duplicate_profiles_before_loading(profiles):
    with pytest.raises(ValueError, match="profiles"):
        alignment.verify_framework_alignment(None, EXAMPLES, profiles=profiles)


@pytest.mark.parametrize("bos", [None, 1, "true", False])
def test_alignment_rejects_implicit_or_unsupported_bos_policy_before_loading(bos):
    with pytest.raises(ValueError, match="prepend_bos"):
        alignment.verify_framework_alignment(None, EXAMPLES, prepend_bos=bos)


@pytest.mark.parametrize("examples", [[], EXAMPLES * 5, [{"prompt": "", "target": "x"}],
                                      [{"prompt": "x", "target": ""}], [{"prompt": 1, "target": "x"}]])
def test_alignment_rejects_invalid_examples_before_loading(examples):
    with pytest.raises(ValueError, match="example"):
        alignment.verify_framework_alignment(None, examples)


@pytest.fixture
def aligned_runtime(tmp_path, monkeypatch):
    pytest.importorskip("transformer_lens")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    torch = pytest.importorskip("torch")
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    path = tmp_path / "gpt2"
    vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "hello": 3,
             "world": 4, "blue": 5, "one": 6, "two": 7}
    tokenizer = tokenizers.Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer,
                                               unk_token="[UNK]", bos_token="[BOS]", eos_token="[EOS]")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
            vocab_size=len(vocab), n_positions=64, n_ctx=64, n_embd=16,
            n_layer=2, n_head=2, bos_token_id=1, eos_token_id=2))
        # Nontrivial affine LayerNorm and biased writers ensure folding/centering
        # are exercised; default GPT-2 initialization has zero biases and LN=1.
        with torch.no_grad():
            for name, value in model.named_parameters():
                if "ln_" in name or "ln_f" in name:
                    value.add_(torch.linspace(-0.12, 0.19, value.numel()).reshape(value.shape))
                elif name.endswith("bias"):
                    value.add_(0.007)
        model.save_pretrained(path, safe_serialization=True)
    fast.save_pretrained(path)
    with TensorWorkspace(path) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        yield runtime


def test_actual_independent_frameworks_align_with_bos_folding_and_intervention(aligned_runtime):
    torch = pytest.importorskip("torch")
    runtime = aligned_runtime
    runtime.tokenizer.padding_side = "left"
    runtime.tokenizer.truncation_side = "left"
    runtime.tokenizer.backend_tokenizer.enable_truncation(max_length=6, direction="left")
    runtime.tokenizer.backend_tokenizer.enable_padding(pad_id=2, pad_token="[EOS]", length=7)
    first = next(runtime.model.parameters())
    first.grad = torch.full_like(first, 0.25)
    first.requires_grad_(False)
    before = alignment._state(runtime)
    rng = torch.random.get_rng_state().clone()
    result = alignment.verify_framework_alignment(runtime, EXAMPLES)
    assert result["status"] == "passed"
    assert result["reference"]["version"] == "2.16.1"
    assert result["reference"]["implementation"] == "independent_legacy_HookedTransformer"
    assert result["tokenization"]["exact_ids_equal"] is True
    assert result["tokenization"]["prepend_bos"] is True
    assert result["tokenization"]["examples"][0]["prompt_tokens"] == 3
    assert result["sae_training_coordinate_system_verified"] is False
    assert result["external_sae_training_overlap"] is None
    assert alignment._state(runtime) == before
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert all(value is True for key, value in result["preservation"].items() if key != "scope")
    raw, centered = result["profiles"]
    assert raw["ownership"]["converter_tensors_sharing_source_storage"] > 0
    assert centered["ownership"]["reference_parameters_share_source_storage"] is False
    assert centered["examples"][0]["raw_hf_vs_reference_activation_max_absolute"] > 1e-5
    assert any(row["hf_intervention_score_change"] != 0 for row in raw["examples"])
    for profile in result["profiles"]:
        for row in profile["examples"]:
            assert row["metrics"]["hf_noop_max_absolute"] == 0
            assert row["metrics"]["reference_noop_max_absolute"] == 0


def test_foreign_hooks_and_training_flags_are_rejected_without_removal(aligned_runtime):
    runtime = aligned_runtime
    handle = runtime.model.transformer.drop.register_forward_hook(lambda module, inputs, output: output)
    before = alignment._state(runtime)
    try:
        with pytest.raises(ValueError, match="preexisting"):
            alignment.verify_framework_alignment(runtime, EXAMPLES)
        assert alignment._state(runtime) == before
        assert handle.id in runtime.model.transformer.drop._forward_hooks
    finally:
        handle.remove()
    runtime.model.transformer.drop.train()
    before = alignment._state(runtime)
    with pytest.raises(ValueError, match="training flags"):
        alignment.verify_framework_alignment(runtime, EXAMPLES)
    assert alignment._state(runtime) == before


def test_different_upstream_token_ids_fail_closed(aligned_runtime, monkeypatch):
    original = alignment._build_reference

    def wrong_tokenizer(*args, **kwargs):
        reference, ownership = original(*args, **kwargs)
        real = reference.to_tokens

        def changed(*args, **kwargs):
            ids = real(*args, **kwargs).clone()
            ids[0, 0] = (ids[0, 0] + 1) % reference.cfg.d_vocab
            return ids

        reference.to_tokens = changed
        return reference, ownership

    monkeypatch.setattr(alignment, "_build_reference", wrong_tokenizer)
    before = alignment._state(aligned_runtime)
    with pytest.raises(ValueError, match="token IDs or BOS policy differ"):
        alignment.verify_framework_alignment(aligned_runtime, EXAMPLES, profiles=["raw"])
    assert alignment._state(aligned_runtime) == before


def test_cancellation_inside_hf_hook_preserves_all_state(aligned_runtime):
    runtime = aligned_runtime
    before = alignment._state(runtime)

    def cancel():
        if runtime.model.transformer.drop._forward_hooks:
            raise InterruptedError("Cancelled inside the temporary hook")

    with pytest.raises(InterruptedError, match="temporary hook"):
        alignment.verify_framework_alignment(runtime, EXAMPLES, profiles=["raw"], cancel=cancel)
    assert alignment._state(runtime) == before


def test_finite_numerical_mismatch_is_reported_and_never_upgrades_sae(aligned_runtime, monkeypatch):
    original = alignment._coordinate_map

    def incorrect(value, profile):
        return original(value, profile) + 0.5

    monkeypatch.setattr(alignment, "_coordinate_map", incorrect)
    result = alignment.verify_framework_alignment(aligned_runtime, EXAMPLES[:1], profiles=["raw"])
    assert result["status"] == "failed"
    assert result["profiles"][0]["examples"][0]["metrics"]["activation_max_absolute"] > 0.49
    assert result["sae_training_coordinate_system_verified"] is False


def test_token_budget_and_unsupported_config_fail_closed(aligned_runtime):
    before = alignment._state(aligned_runtime)
    with pytest.raises(ValueError, match="64-token"):
        alignment.verify_framework_alignment(aligned_runtime, [{"prompt": "hello " * 64, "target": "world"}])
    assert alignment._state(aligned_runtime) == before
    aligned_runtime.model.config.scale_attn_by_inverse_layer_idx = True
    with pytest.raises(ValueError, match="outside the audited"):
        alignment.verify_framework_alignment(aligned_runtime, EXAMPLES)
    assert aligned_runtime.model.config.scale_attn_by_inverse_layer_idx is True


def test_large_vocabulary_logit_allocation_is_rejected_before_reference_or_forward(aligned_runtime, monkeypatch):
    # An executable-parameter cap alone does not bound [positions, vocabulary]
    # output tensors for every GPT-2 configuration. No huge tensor is allocated.
    monkeypatch.setattr(aligned_runtime.model.config, "vocab_size", 2_000_000)
    before = alignment._state(aligned_runtime)

    def forbidden(*args, **kwargs):
        raise AssertionError("Oversized logits must be rejected before reference construction or forward")

    monkeypatch.setattr(alignment, "_build_reference", forbidden)
    monkeypatch.setattr(aligned_runtime, "_logits", forbidden)
    with pytest.raises(ValueError, match="4,194,304-element"):
        alignment.verify_framework_alignment(aligned_runtime, EXAMPLES[:1])
    assert alignment._state(aligned_runtime) == before


def test_reference_processing_owns_copies_before_any_in_place_operation(aligned_runtime, monkeypatch):
    torch = pytest.importorskip("torch")
    dependencies = alignment._dependencies()
    cls = dependencies[0]
    real = cls.load_and_process_state_dict
    original_state = alignment._state(aligned_runtime)
    saw_processing = []

    def inspect_owned(self, state_dict, **kwargs):
        source_ptrs = {value.untyped_storage().data_ptr() for value in aligned_runtime.model.parameters()}
        assert all(value.untyped_storage().data_ptr() not in source_ptrs for value in state_dict.values())
        with torch.no_grad():
            state_dict["embed.W_E"].add_(0.123)
        assert alignment._state(aligned_runtime) == original_state
        saw_processing.append(True)
        return real(self, state_dict, **kwargs)

    monkeypatch.setattr(cls, "load_and_process_state_dict", inspect_owned)
    reference, ownership = alignment._build_reference(aligned_runtime, "legacy_centered", True, dependencies)
    assert saw_processing == [True]
    assert ownership["all_converted_tensors_cloned_before_processing"] is True
    assert reference.tokenizer is not aligned_runtime.tokenizer
    assert alignment._state(aligned_runtime) == original_state


def test_lazy_reference_import_is_inside_rng_preservation(aligned_runtime, monkeypatch):
    torch = pytest.importorskip("torch")
    original = alignment._dependencies

    def import_with_initialization():
        torch.rand(7)
        return original()

    monkeypatch.setattr(alignment, "_dependencies", import_with_initialization)
    before = torch.random.get_rng_state().clone()
    report = alignment.verify_framework_alignment(aligned_runtime, EXAMPLES[:1], profiles=["raw"])
    assert report["status"] == "passed"
    assert report["preservation"]["cpu_rng"] is True
    assert torch.equal(before, torch.random.get_rng_state())
    assert report["hf_attention_implementation"] == aligned_runtime.model.config._attn_implementation


def test_actual_alignment_http_job_persists_identity_and_restores_runtime(aligned_runtime, tmp_path):
    from fastapi.testclient import TestClient
    from neural_weight_lab.app import create_app

    source = aligned_runtime.directory
    app = create_app(source.parent, tmp_path / "alignment-http", preload_demo=False,
                     allowed_hosts=["testserver"])
    with TestClient(app) as client:
        client.headers["X-NWL-Token"] = client.get("/api/session").json()["token"]
        opened = client.post("/api/open", json={"path": source.name})
        assert opened.status_code == 200, opened.text
        state = opened.json()
        runtime = app.state.lab.require_runtime()
        runtime._ensure_model()
        before = alignment._state(runtime)
        response = client.post("/api/jobs", json={"kind": "framework_alignment",
            "payload": {"examples": EXAMPLES, "profiles": ["raw", "legacy_centered"], "prepend_bos": True},
            "session_id": state["session_id"], "revision": state["model"]["revision"]})
        assert response.status_code == 202, response.text
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            job = client.get("/api/jobs/" + response.json()["id"]).json()
            if job["status"] not in {"queued", "running"}:
                break
            time.sleep(0.01)
        else:
            raise AssertionError("Alignment HTTP job timed out")
        assert job["status"] == "succeeded", job
        result = job["result"]
        assert result["status"] == "passed"
        assert result["tokenization"]["prepend_bos"] is True
        assert result["sae_training_coordinate_system_verified"] is False
        assert alignment._state(runtime) == before
        records = client.get("/api/experiments").json()["experiments"]
        assert records[0]["id"] == result["experiment_id"]
        assert records[0]["kind"] == "framework_alignment"
        assert records[0]["result"]["model_identity"] == result["model_identity"]
        assert records[0]["base_fingerprint"]["sha256"] == result["model_identity"]["base_sha256"]
        assert client.get("/api/patch").json()["edits"] == []


def test_actual_alignment_cli_writes_new_report_and_refuses_overwrite(aligned_runtime, tmp_path, monkeypatch, capsys):
    from neural_weight_lab.cli import main
    from neural_weight_lab.runtime import ResearchRuntime

    examples = tmp_path / "alignment-examples.json"
    examples.write_text(json.dumps(EXAMPLES), encoding="utf-8")
    output = tmp_path / "alignment-report.json"
    monkeypatch.setattr(sys, "argv", ["nwl", "verify-framework", "--model", str(aligned_runtime.directory),
                                     "--examples", str(examples), "--profiles", "raw", "legacy_centered",
                                     "--output", str(output)])
    main()
    assert str(output.resolve()) in capsys.readouterr().out
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["weight_patch"]["edits"] == []
    assert report["weight_patch"]["base"]["sha256"] == report["model_identity"]["base_sha256"]
    before = output.read_bytes()

    def fail_load(*args, **kwargs):
        raise AssertionError("Existing output must be rejected before loading a model")

    monkeypatch.setattr(ResearchRuntime, "_ensure_model", fail_load)
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert output.read_bytes() == before


def test_reference_repetition_retains_failure_and_rejects_changed_scientific_choices(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from validate_framework_alignment_reference import previous_attempt

    protocol = {"schema": "nwl-framework-alignment-reference-protocol-v1", "examples": EXAMPLES,
                "tolerances": {"log_probability_max_absolute": 0.0002},
                "implementation_files_sha256": {"module.py": "1" * 64}}
    report = {"schema": "nwl-framework-alignment-reference-v1", "status": "failed",
              "prespecification": {"protocol": protocol, "protocol_sha256": alignment._json_digest(protocol)},
              "measurement": {"observed_error": 0.000202178955078125}}
    path = tmp_path / "failed-attempt.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    prior_bytes = path.read_bytes()
    current = json.loads(json.dumps(protocol))
    current["implementation_files_sha256"]["module.py"] = "2" * 64
    retained = previous_attempt(path, "implementation preservation/metadata fix", current)
    assert retained["report"] == report
    assert retained["report"]["status"] == "failed"
    assert retained["independent_samples_added"] == 0
    assert path.read_bytes() == prior_bytes
    current["tolerances"]["log_probability_max_absolute"] = 0.0003
    with pytest.raises(ValueError, match="preserve all scientific"):
        previous_attempt(path, "Changed threshold", current)
    report["prespecification"]["protocol_sha256"] = "0" * 64
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol identity"):
        previous_attempt(path, "Changed identity", protocol)
