"""Native local template inputs, exact source identities and EOS behavior.

These use tiny random/deterministic native models for software correctness;
they do not measure pretrained quality or GPU behavior.
"""
from __future__ import annotations

import hashlib
import json
import random

import numpy as np
import pytest

from neural_weight_lab.evaluation import compare_evaluation, greedy_generate, parse_dataset
from neural_weight_lab.prompting import parse_prompt_format, prepare_prompt_dataset, render_prompt
from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

VOCAB = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "hello": 3, "world": 4, "blue": 5,
         "red": 6, "green": 7, "system": 8, "user": 9, "assistant": 10, ":": 11,
         "think": 12, "plain": 13, "date": 14, "today": 15}
CHAT = ("{{ bos_token }}{% for message in messages %}{{ message['role'] }}: "
        "{{ message['content'] }} {{ eos_token }}{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}")
THINKING = CHAT + "{% if enable_thinking is defined and not enable_thinking %} plain{% else %} think{% endif %}"


def make_model(path, template=CHAT, *, extra_eos=False, vocab_size=None):
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    config = transformers.GPT2Config(vocab_size=vocab_size or len(VOCAB), n_embd=16, n_layer=1, n_head=2,
                                     n_positions=64, n_ctx=64, bos_token_id=1, eos_token_id=2,
                                     pad_token_id=0, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0,
                                     tie_word_embeddings=not extra_eos)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2205)
        model = transformers.GPT2LMHeadModel(config).eval()
        if extra_eos:
            # Every native forward deterministically selects the ordinary word
            # 'hello'. Only generation_config declares it an additional EOS.
            with torch.no_grad():
                for value in model.parameters():
                    value.zero_()
                model.transformer.ln_f.bias.fill_(1)
                model.lm_head.weight[VOCAB["hello"]].fill_(1)
            model.generation_config.eos_token_id = [2, VOCAB["hello"]]
        model.save_pretrained(path, safe_serialization=True)
    tokenizer = tokenizers.Tokenizer(WordLevel(VOCAB, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    # Enabling special tokens would duplicate the template's own markers.
    tokenizer.post_processor = TemplateProcessing(single="[BOS] $A [EOS]",
                                                  special_tokens=[("[BOS]", 1), ("[EOS]", 2)])
    native = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                                                  bos_token="[BOS]", eos_token="[EOS]", pad_token="[UNK]")
    native.chat_template = template
    native.save_pretrained(path)
    return path


@pytest.fixture(autouse=True)
def offline_cpu(monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.delenv("NWL_MEMORY_BUDGET_MB", raising=False)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def runtime(tmp_path):
    with TensorWorkspace(make_model(tmp_path / "model")) as workspace:
        yield ResearchRuntime(workspace)


def rows():
    return [{"id": "edit", "prompt": "blue", "target": " world", "split": "edit"},
            {"id": "validation", "prompt": "red", "target": " green", "split": "validation"},
            {"id": "holdout", "prompt": "hello", "target": " world", "split": "holdout",
             "answers": [" world", "world"]}]


def file_hashes(path):
    return {item.relative_to(path).as_posix(): hashlib.sha256(item.read_bytes()).hexdigest()
            for item in path.rglob("*") if item.is_file()}


def rng_state():
    return random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone()


def assert_rng_equal(before):
    current = rng_state()
    assert current[0] == before[0]
    assert current[1][0] == before[1][0] and np.array_equal(current[1][1], before[1][1])
    assert current[1][2:] == before[1][2:]
    assert torch.equal(current[2], before[2])


def forbidden(*_args, **_kwargs):
    raise AssertionError("Prompt preparation must not run model inference")


def test_canonical_format_is_explicit_and_does_not_initialize(runtime):
    assert parse_prompt_format() == {"mode": "raw", "system": "", "template_name": None, "enable_thinking": None}
    assert parse_prompt_format({"mode": "chat", "enable_thinking": False})["enable_thinking"] is False
    assert runtime.model is None and runtime.tokenizer is None


@pytest.mark.parametrize("spec,match", [
    ("chat", "object"), ({"mode": "automatic"}, "mode"), ({"extra": 1}, "Unknown"),
    ({"system": "hello"}, "Raw"), ({"template_name": "default"}, "Raw"),
    ({"enable_thinking": False}, "Raw"), ({"mode": "chat", "system": None}, "system"),
    ({"mode": "chat", "system": "x" * 2049}, "system"),
    ({"mode": "chat", "template_name": ""}, "template_name"),
    ({"mode": "chat", "enable_thinking": 0}, "boolean"),
])
def test_format_rejects_ignored_or_ambiguous_options(spec, match):
    with pytest.raises(ValueError, match=match):
        parse_prompt_format(spec)


def test_raw_is_exact_and_empty_prompt_records_bos(runtime):
    result = render_prompt(runtime, " hello  ")
    assert result["rendered_prompt"] == " hello  "
    assert result["input_ids"] == [3] and not result["bos_fallback"]
    assert result["provenance"]["template_sha256"] is None
    empty = render_prompt(runtime, "")
    assert empty["rendered_prompt"] == "" and empty["input_ids"] == [1]
    assert empty["bos_fallback"]


def test_native_chat_has_exact_ids_no_duplicate_special_tokens_or_forward(runtime, monkeypatch):
    before, source = rng_state(), file_hashes(runtime.directory)
    monkeypatch.setattr(transformers.GPT2LMHeadModel, "forward", forbidden)
    result = render_prompt(runtime, "hello", {"mode": "chat", "system": "blue"})
    expected = runtime.tokenizer.apply_chat_template(
        [{"role": "system", "content": "blue"}, {"role": "user", "content": "hello"}],
        tokenize=True, return_dict=False, add_generation_prompt=True)
    assert result["input_ids"] == expected == runtime._encode(result["rendered_prompt"])
    assert result["input_ids"].count(1) == 1
    assert runtime.tokenizer.encode(result["rendered_prompt"], add_special_tokens=True) != expected
    assert result["provenance"]["template_sha256"] == hashlib.sha256(CHAT.encode()).hexdigest()
    assert result["provenance"]["model_forward_calls"] == 0
    assert_rng_equal(before)
    assert file_hashes(runtime.directory) == source
    assert runtime.revision == 0 and runtime.workspace.history() == []


def test_dataset_freezes_all_splits_and_preserves_answers_and_execution_state(runtime, monkeypatch):
    runtime._ensure_model()
    parameter = next(runtime.model.parameters())
    parameter.requires_grad_(False)
    parameter.grad = torch.ones_like(parameter)
    values = {name: value.clone() for name, value in runtime.model.state_dict().items()}
    flags = [value.requires_grad for value in runtime.model.parameters()]
    before = rng_state()
    monkeypatch.setattr(runtime, "_logits", forbidden)
    original = parse_dataset(rows())
    effective, manifest = prepare_prompt_dataset(runtime, original, {"mode": "chat"})
    assert manifest["source_dataset_sha256"] == original["dataset_sha256"]
    assert manifest["effective_dataset_sha256"] == effective["dataset_sha256"] != original["dataset_sha256"]
    assert manifest["rendered_prompts_frozen"] and len(manifest["examples"]) == 3
    assert manifest["prompt_format"] == parse_prompt_format({"mode": "chat"})
    for original_row, effective_row, recorded in zip(original["examples"], effective["examples"], manifest["examples"]):
        assert {k: v for k, v in original_row.items() if k != "prompt"} == {k: v for k, v in effective_row.items() if k != "prompt"}
        assert effective_row["prompt"] == recorded["rendered_prompt"]
        assert runtime._encode(effective_row["prompt"]) == recorded["input_ids"]
        payload = {"scheme": "nwl-prompt-token-ids-v1", "input_ids": recorded["input_ids"]}
        expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        assert recorded["prompt_token_sha256"] == expected
    assert [value.requires_grad for value in runtime.model.parameters()] == flags
    assert torch.equal(parameter.grad, torch.ones_like(parameter))
    assert all(torch.equal(value, values[name]) for name, value in runtime.model.state_dict().items())
    assert not runtime.model.training
    assert_rng_equal(before)
    assert prepare_prompt_dataset(runtime, original)[0] == original


@pytest.mark.parametrize("mutation,match", [
    (lambda data: (data[0].update(prompt="unknownfirst"), data[1].update(prompt="unknownsecond")), "Original token-identical"),
    (lambda data: data[0].update(prompt="hello " * 63), "budget"),
    (lambda data: data[0].update(prompt="hello " * 58), "prompt plus target"),
])
def test_all_declared_split_aliases_and_budgets_fail_before_any_score(runtime, monkeypatch, mutation, match):
    data = rows()
    mutation(data)
    monkeypatch.setattr(runtime, "_logits", forbidden)
    with pytest.raises(ValueError, match=match):
        prepare_prompt_dataset(runtime, data, {"mode": "chat"})


def test_rendered_aliases_fail_before_scoring(tmp_path, monkeypatch):
    with TensorWorkspace(make_model(tmp_path / "model", "hello")) as workspace:
        runtime = ResearchRuntime(workspace)
        monkeypatch.setattr(runtime, "_logits", forbidden)
        with pytest.raises(ValueError, match="Rendered token-identical"):
            prepare_prompt_dataset(runtime, rows(), {"mode": "chat"})


@pytest.mark.parametrize("template,match", [(None, "no nonempty"), ("", "no nonempty"),
                                          ("{% if", "could not be parsed"), ("{{ '' }}", "nonempty")])
def test_missing_invalid_and_empty_templates_are_actionable(tmp_path, template, match):
    with TensorWorkspace(make_model(tmp_path / "model", template)) as workspace:
        with pytest.raises(ValueError, match=match):
            render_prompt(ResearchRuntime(workspace), "hello", {"mode": "chat"})


def test_explicit_thinking_option_is_native_and_rejects_ignored_values(tmp_path, runtime):
    with TensorWorkspace(make_model(tmp_path / "thinking", THINKING)) as workspace:
        thinking = ResearchRuntime(workspace)
        default = render_prompt(thinking, "hello", {"mode": "chat"})
        enabled = render_prompt(thinking, "hello", {"mode": "chat", "enable_thinking": True})
        disabled = render_prompt(thinking, "hello", {"mode": "chat", "enable_thinking": False})
        assert default["rendered_prompt"] == enabled["rendered_prompt"]
        assert enabled["rendered_prompt"].endswith("think")
        assert disabled["rendered_prompt"].endswith("plain")
        assert default["provenance"]["prompt_format"]["enable_thinking"] is None
    with pytest.raises(ValueError, match="does not reference enable_thinking"):
        render_prompt(runtime, "hello", {"mode": "chat", "enable_thinking": False})


def test_thinking_name_in_comment_or_literal_does_not_claim_support(tmp_path):
    template = CHAT + "{# enable_thinking #}{{ 'enable_thinking' }}"
    with TensorWorkspace(make_model(tmp_path / "model", template)) as workspace:
        with pytest.raises(ValueError, match="does not reference enable_thinking"):
            render_prompt(ResearchRuntime(workspace), "hello", {"mode": "chat", "enable_thinking": True})


def test_native_render_token_parity_is_required(runtime, monkeypatch):
    runtime._ensure_model()
    original = runtime.tokenizer.apply_chat_template
    def inconsistent(*args, **kwargs):
        result = original(*args, **kwargs)
        return result + [3] if kwargs.get("tokenize") else result
    monkeypatch.setattr(runtime.tokenizer, "apply_chat_template", inconsistent)
    with pytest.raises(ValueError, match="Native chat token IDs differ"):
        render_prompt(runtime, "hello", {"mode": "chat"})


def test_empty_target_encoding_and_out_of_vocabulary_inputs_fail_before_inference(runtime, monkeypatch):
    runtime._ensure_model()
    encode = runtime._encode
    monkeypatch.setattr(runtime, "_logits", forbidden)
    monkeypatch.setattr(runtime, "_encode", lambda text: [] if text == " world" else encode(text))
    with pytest.raises(ValueError, match="tokenization"):
        prepare_prompt_dataset(runtime, rows())
    monkeypatch.setattr(runtime, "_encode", lambda _text: [len(VOCAB)])
    with pytest.raises(ValueError, match="outside the executable model vocabulary"):
        render_prompt(runtime, "hello")


def test_invalid_input_and_named_template_budget_do_not_run_inference(runtime, monkeypatch):
    with pytest.raises(ValueError, match="Prompt must be"):
        render_prompt(runtime, None)
    assert runtime.model is None
    runtime._ensure_model()
    monkeypatch.setattr(runtime, "_logits", forbidden)
    runtime.tokenizer.chat_template = "x" * (1_048_576 + 1)
    with pytest.raises(ValueError, match="1 MiB"):
        render_prompt(runtime, "hello", {"mode": "chat"})


@pytest.mark.parametrize("mode", ["raw", "chat"])
@pytest.mark.parametrize("dropout", [None, 0.0, 0.5])
def test_native_fast_bpe_dropout_must_be_disabled(tmp_path, monkeypatch, mode, dropout):
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Whitespace
    source = make_model(tmp_path / "model")
    vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "h": 3, "e": 4, "l": 5, "o": 6,
             "he": 7, "hel": 8, "hell": 9, "hello": 10, ":": 11, "u": 12, "s": 13, "r": 14, "a": 15}
    backend = tokenizers.Tokenizer(BPE(vocab, [("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o")],
                                      dropout=dropout, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    native = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                                  bos_token="[BOS]", eos_token="[EOS]", pad_token="[UNK]")
    native.chat_template = CHAT
    native.save_pretrained(source)
    with TensorWorkspace(source) as workspace:
        runtime = ResearchRuntime(workspace)
        before = rng_state()
        monkeypatch.setattr(runtime, "_logits", forbidden)
        if dropout:
            with pytest.raises(ValueError, match="disable native BPE dropout"):
                render_prompt(runtime, "hello", {"mode": mode})
        else:
            rendered = render_prompt(runtime, "hello", {"mode": mode})
            assert rendered["input_ids"] == runtime._encode(rendered["rendered_prompt"])
        assert runtime.tokenizer.backend_tokenizer.model.dropout == dropout
        assert runtime.revision == 0 and workspace.history() == []
        assert_rng_equal(before)


@pytest.mark.parametrize("sampling", ["disabled", "configured", "processor"])
def test_native_slow_sentencepiece_sampling_must_be_disabled(tmp_path, monkeypatch, sampling):
    from io import BytesIO
    sentencepiece = pytest.importorskip("sentencepiece")
    source = make_model(tmp_path / "model", vocab_size=24)
    # GPTSw3 is a native slow tokenizer, so AutoTokenizer does not silently
    # substitute a fast conversion that happens to drop SentencePiece options.
    writer = BytesIO()
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(["hello world hello hello world red blue green"] * 10),
        model_writer=writer, model_type="bpe", vocab_size=24, hard_vocab_limit=False,
        bos_id=1, eos_id=2, unk_id=0, minloglevel=2,
    )
    (source / "tokenizer.json").unlink()
    (source / "spiece.model").write_bytes(writer.getvalue())
    native = transformers.GPTSw3Tokenizer(vocab_file=str(source / "spiece.model"),
                                          unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="<unk>",
                                          sp_model_kwargs={"enable_sampling": sampling == "configured",
                                                           "nbest_size": -1, "alpha": 0.5})
    native.save_pretrained(source)
    with TensorWorkspace(source) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime._ensure_model()
        assert not runtime.tokenizer.is_fast
        if sampling == "processor":
            runtime.tokenizer.sp_model._enable_sampling = True
        monkeypatch.setattr(runtime, "_logits", forbidden)
        if sampling == "disabled":
            assert render_prompt(runtime, "hello")["input_ids"] == runtime._encode("hello")
        else:
            with pytest.raises(ValueError, match="SentencePiece"):
                prepare_prompt_dataset(runtime, [{"prompt": "hello", "target": "world", "split": "holdout"}])
        assert runtime.revision == 0 and workspace.history() == []


def test_clock_template_records_frozen_dynamic_inputs_without_faking_time(tmp_path):
    template = CHAT + " {{ strftime_now('%Y-%m-%d') }}"
    with TensorWorkspace(make_model(tmp_path / "model", template)) as workspace:
        result = render_prompt(ResearchRuntime(workspace), "hello", {"mode": "chat"})
        assert result["provenance"]["dynamic_template_helpers"] == ["strftime_now"]
        assert result["provenance"]["warnings"]
        assert len(result["rendered_prompt"].split()[-1]) == 10
        assert result["provenance"]["rendered_prompts_frozen"]


def test_cancellation_before_load_and_during_preparation_preserves_state(runtime, monkeypatch):
    class Cancelled(Exception):
        pass
    def cancel():
        raise Cancelled()
    with pytest.raises(Cancelled):
        render_prompt(runtime, "hello", check_cancel=cancel)
    assert runtime.model is None
    runtime._ensure_model()
    before, revision = rng_state(), runtime.revision
    calls = 0
    def later():
        nonlocal calls
        calls += 1
        if calls == 4:
            raise Cancelled()
    monkeypatch.setattr(runtime, "_logits", forbidden)
    with pytest.raises(Cancelled):
        prepare_prompt_dataset(runtime, rows(), {"mode": "chat"}, check_cancel=later)
    assert runtime.revision == revision and runtime.workspace.history() == []
    assert_rng_equal(before)


def test_named_templates_export_roundtrip_and_exact_metadata_provenance(tmp_path):
    templates = {"default": CHAT, "alternate": THINKING}
    source = make_model(tmp_path / "source", templates)
    before = file_hashes(source)
    named = "additional_chat_templates/alternate.jinja"
    assert named in before
    with TensorWorkspace(source) as workspace:
        runtime = ResearchRuntime(workspace)
        rendered = render_prompt(runtime, "hello", {"mode": "chat", "template_name": "alternate", "enable_thinking": False})
        metadata = {entry["name"]: entry["sha256"] for entry in runtime.provenance()["metadata"]}
        assert metadata[named] == before[named]
        assert rendered["provenance"]["resolved_template_name"] == "alternate"
        for requested in ("missing", "../alternate", "{{ messages }}"):
            with pytest.raises(ValueError, match="existing local"):
                render_prompt(runtime, "hello", {"mode": "chat", "template_name": requested})
        value = float(workspace.read_tensor("transformer.ln_f.bias")[0])
        workspace.edit("transformer.ln_f.bias", [0], value + 0.1, expected_revision=0)
        destination = tmp_path / "exported"
        workspace.export(destination)
    assert file_hashes(source) == before
    exported = file_hashes(destination)
    assert {name: value for name, value in exported.items() if not name.endswith(".safetensors")} == {name: value for name, value in before.items() if not name.endswith(".safetensors")}
    with TensorWorkspace(destination) as workspace:
        reopened = ResearchRuntime(workspace)
        result = render_prompt(reopened, "hello", {"mode": "chat", "template_name": "alternate", "enable_thinking": False})
        assert reopened.tokenizer.chat_template == templates
        assert result["rendered_prompt"] == rendered["rendered_prompt"]
        assert result["input_ids"] == rendered["input_ids"]
        assert result["provenance"]["template_sha256"] == rendered["provenance"]["template_sha256"]


def test_unnamed_template_cannot_be_replaced_by_a_user_supplied_string(runtime):
    with pytest.raises(ValueError, match="no named"):
        render_prompt(runtime, "hello", {"mode": "chat", "template_name": "{{ messages }}"})


def test_named_templates_without_default_require_explicit_selection(tmp_path):
    with TensorWorkspace(make_model(tmp_path / "model", {"alternate": CHAT})) as workspace:
        runtime = ResearchRuntime(workspace)
        with pytest.raises(ValueError, match="existing local"):
            render_prompt(runtime, "hello", {"mode": "chat"})
        assert render_prompt(runtime, "hello", {"mode": "chat", "template_name": "alternate"})["input_ids"]


@pytest.mark.parametrize("mutation", ["change", "add", "remove"])
def test_named_metadata_changes_invalidate_execution_without_changing_weights(tmp_path, mutation):
    source = make_model(tmp_path / "model", {"default": CHAT, "alternate": THINKING})
    named = source / "additional_chat_templates" / "alternate.jinja"
    with TensorWorkspace(source) as workspace:
        runtime = ResearchRuntime(workspace)
        runtime.provenance()
        weights = hashlib.sha256((source / "model.safetensors").read_bytes()).hexdigest()
        if mutation == "change":
            named.write_text(CHAT, encoding="utf-8")
        elif mutation == "add":
            named.with_name("new.jinja").write_text(CHAT, encoding="utf-8")
        else:
            named.unlink()
        with pytest.raises(ValueError, match="files changed"):
            render_prompt(runtime, "hello", {"mode": "chat"})
        assert runtime.compatibility()["status"] == "inspection_only"
        assert hashlib.sha256((source / "model.safetensors").read_bytes()).hexdigest() == weights


@pytest.mark.parametrize("unsafe,match", [("unexpected", "direct regular"), ("nested", "direct regular"),
                                         ("file_symlink", "direct regular"), ("directory_symlink", "regular directory"),
                                         ("directory_file", "regular directory"), ("many", "64-file"),
                                         ("large", "1 MiB"), ("total", "8 MiB")])
def test_unsafe_named_assets_remain_inspectable_but_cannot_execute_or_export(tmp_path, unsafe, match):
    source = make_model(tmp_path / "model")
    folder = source / "additional_chat_templates"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.jinja").write_text("private", encoding="utf-8")
    if unsafe == "directory_symlink":
        folder.symlink_to(outside, target_is_directory=True)
    elif unsafe == "directory_file":
        folder.write_text(CHAT, encoding="utf-8")
    else:
        folder.mkdir()
        if unsafe == "unexpected":
            (folder / "private.txt").write_text("private", encoding="utf-8")
        elif unsafe == "nested":
            (folder / "nested").mkdir()
        elif unsafe == "file_symlink":
            (folder / "leak.jinja").symlink_to(outside / "private.jinja")
        elif unsafe == "many":
            for index in range(65):
                (folder / f"template-{index}.jinja").write_text(CHAT, encoding="utf-8")
        elif unsafe == "large":
            (folder / "large.jinja").write_bytes(b"x" * (1_048_576 + 1))
        elif unsafe == "total":
            for index in range(9):
                (folder / f"template-{index}.jinja").write_bytes(b"x" * 1_048_576)
    with TensorWorkspace(source) as workspace:
        runtime = ResearchRuntime(workspace)
        assert workspace.list_tensors()
        assert runtime.model is None and runtime.compatibility()["status"] == "inspection_only"
        with pytest.raises(ValueError, match=match):
            runtime._ensure_model()
        with pytest.raises(ValueError, match=match):
            workspace.export(tmp_path / "exported")
    assert not (tmp_path / "exported").exists() and not list(tmp_path.glob(".nwl-export-*"))


def test_named_template_change_during_export_never_publishes_partial_result(tmp_path, monkeypatch):
    source = make_model(tmp_path / "model", {"default": CHAT, "alternate": THINKING})
    with TensorWorkspace(source) as workspace:
        original = workspace._write_overlay
        def change_during_copy(paths):
            original(paths)
            (source / "additional_chat_templates" / "alternate.jinja").write_text(CHAT, encoding="utf-8")
        monkeypatch.setattr(workspace, "_write_overlay", change_during_copy)
        with pytest.raises(ValueError, match="changed during export"):
            workspace.export(tmp_path / "exported")
    assert not (tmp_path / "exported").exists() and not list(tmp_path.glob(".nwl-export-*"))


def test_generation_config_multiple_eos_ids_terminate_native_evaluation_and_restore(tmp_path):
    source = make_model(tmp_path / "model", extra_eos=True)
    before = file_hashes(source)
    with TensorWorkspace(source) as workspace:
        runtime = ResearchRuntime(workspace)
        result = greedy_generate(runtime, "world", max_new_tokens=4, stop=[])
        assert runtime.tokenizer.eos_token_id == 2
        assert runtime.model.generation_config.eos_token_id == [2, 3]
        assert result == {"completion": "hello", "generated_tokens": 1, "stop_reason": "eos", "matched_stop": None}
        assert runtime.predict("world", 4)["generated_tokens"] == 1
        workspace.edit("transformer.ln_f.bias", [0], 1.2, expected_revision=0)
        runtime._ensure_model()
        current = {name: value.clone() for name, value in runtime.model.state_dict().items()}
        report = compare_evaluation(runtime, [{"id": "eos", "prompt": "world", "target": "hello", "split": "holdout"}],
                                    max_new_tokens=4, stop=[], bootstrap_samples=100)
        assert report["protocol"]["eos_token_ids"] == [2, 3]
        for phase in ("baseline", "current"):
            generation = report[phase]["examples"][0]
            assert generation["generated_tokens"] == 1 and generation["stop_reason"] == "eos"
        assert runtime.revision == 1 and len(workspace.history()) == 1
        assert all(torch.equal(value, current[name]) for name, value in runtime.model.state_dict().items())
    assert file_hashes(source) == before
