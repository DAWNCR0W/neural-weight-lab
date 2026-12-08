"""Real candidate likelihoods, split audits, normalization and reversible state."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from neural_weight_lab import multiple_choice as mc
from neural_weight_lab.lm_eval_adapter import RuntimeHarnessEngine
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace


def data():
    return [
        {"id": "greeting", "prompt": "hello", "choices": [" world", " blue"], "answer": 0,
         "group": "greeting", "split": "holdout"},
        {"id": "morning", "prompt": "good", "choices": [" world", " morning"], "answer": 1,
         "group": "greeting", "split": "holdout"},
        {"id": "addition", "prompt": "1 + 1 =", "choices": [" 1", " 2", " 3"], "answer": 1,
         "group": "math", "split": "holdout"},
    ]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    pytest.importorskip("torch")
    return create_demo(tmp_path_factory.mktemp("multiple-choice") / "model")


@pytest.fixture
def runtime(demo):
    with TensorWorkspace(demo) as workspace:
        yield ResearchRuntime(workspace)


def test_canonical_jsonl_roundtrip_hash_and_source_declarations():
    canonical = mc.validate_multiple_choice(data())
    assert mc.validate_multiple_choice(canonical) == canonical
    assert mc.validate_multiple_choice("\n".join(json.dumps(row) for row in data())) == canonical
    assert canonical["split_counts"] == {"edit": 0, "validation": 0, "holdout": 3}
    forged = {**canonical, "dataset_sha256": "0" * 64, "split_counts": {"holdout": 90}}
    assert mc.validate_multiple_choice(forged) == canonical
    changed = data()
    changed[0]["answer"] = 1
    assert mc.validate_multiple_choice(changed)["dataset_sha256"] != canonical["dataset_sha256"]
    sourced = {"examples": data(), "source": {"dataset": "authored-fixture", "revision": "a" * 40,
        "file_sha256": "b" * 64, "license": "test-only", "selection": {
            "method": "provided fixed order", "seed": 1729, "population_examples": 3,
            "selected_ids": [row["id"] for row in data()]}}}
    assert mc.validate_multiple_choice(mc.validate_multiple_choice(sourced)) == mc.validate_multiple_choice(sourced)
    sourced["source"]["selection"]["selected_ids"].reverse()
    with pytest.raises(ValueError, match="selected_ids"):
        mc.validate_multiple_choice(sourced)


@pytest.mark.parametrize("change,match", [
    (lambda rows: rows[0].update(answer=True), "integer choice index"),
    (lambda rows: rows[0].update(answer=-1), "integer choice index"),
    (lambda rows: rows[0].update(answer=2), "integer choice index"),
    (lambda rows: rows[0].update(choices=["one"]), "2 to 8"),
    (lambda rows: rows[0].update(choices=[str(i) for i in range(9)]), "2 to 8"),
    (lambda rows: rows[0].update(choices=["word", "word"]), "distinct"),
    (lambda rows: rows[0].update(choices=["word", "   "]), "nonblank"),
    (lambda rows: rows[0].pop("split"), "explicit"),
    (lambda rows: rows[1].update(id="greeting"), "Duplicate example id"),
    (lambda rows: rows[1].update(prompt=" HELLO  ", split="edit"), "Cross-split"),
    (lambda rows: rows[1].update(prompt="hello"), "Repeated"),
    (lambda rows: rows[0].update(hidden="ignored"), "unknown fields"),
])
def test_ambiguous_or_leaking_datasets_rejected(change, match):
    rows = data()
    change(rows)
    with pytest.raises(ValueError, match=match):
        mc.validate_multiple_choice(rows)


def test_json_finiteness_duplicate_keys_and_canonical_size_contract(monkeypatch):
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        mc.validate_multiple_choice('{"examples":[],"examples":[]}')
    with pytest.raises(ValueError, match="Non-finite"):
        mc.validate_multiple_choice('{"examples":NaN}')
    with pytest.raises(ValueError, match="finite JSON"):
        mc.validate_multiple_choice({"examples": data(), "source": {"revision": float("inf")}})
    canonical = mc.validate_multiple_choice(data()[:1])
    payload = {key: value for key, value in canonical.items() if key not in {"dataset_sha256", "split_counts", "leakage_checks"}}
    boundary = len(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
    monkeypatch.setattr(mc, "MAX_DATASET_BYTES", boundary)
    assert mc.validate_multiple_choice(canonical) == canonical
    with pytest.raises(ValueError, match="raw text limit"):
        mc.validate_multiple_choice(json.dumps(canonical))
    monkeypatch.setattr(mc, "MAX_DATASET_BYTES", boundary - 1)
    with pytest.raises(ValueError, match="Normalized"):
        mc.validate_multiple_choice(canonical)


def test_unedited_real_likelihoods_match_direct_torch_and_disclose_overlap(runtime, demo):
    torch = pytest.importorskip("torch")
    original = {path: path.read_bytes() for path in Path(demo).rglob("*.safetensors")}
    report = mc.compare_multiple_choice(runtime, data(), bootstrap_samples=100)
    assert report["baseline"]["examples"] == report["current"]["examples"]
    assert report["difference"]["aggregate"]["accuracy"] == 0
    assert report["difference"]["aggregate"]["flips"] == 0
    assert report["runtime_token_audit"]["checked_examples"] == 3
    assert report["known_demo_training_overlap"] == [row["id"] for row in data()]
    assert report["current"]["cost"]["model_forward_calls"] == 7
    independent_correct = 0
    with torch.no_grad():
        for row in report["current"]["examples"]:
            context, independent_scores = runtime._encode(row["prompt"]), []
            for index, choice in enumerate(row["choices"]):
                target = runtime._encode(choice)
                logits = runtime.model(torch.tensor([(context + target)[:-1]]))[0, len(context) - 1:]
                manual = float(torch.log_softmax(logits, -1).gather(1, torch.tensor(target)[:, None]).sum())
                independent_scores.append(manual)
                assert row["scores"]["sum"][index] == pytest.approx(manual, abs=1e-6)
                assert row["scores"]["char"][index] == pytest.approx(manual / len(choice), abs=1e-6)
                assert row["scores"]["token"][index] == pytest.approx(manual / len(target), abs=1e-6)
            predicted = independent_scores.index(max(independent_scores))
            independent_correct += predicted == row["answer"]
    assert report["current"]["aggregate"]["accuracy"] == independent_correct / len(data())
    assert runtime.workspace.history() == [] and runtime.workspace.summary()["revision"] == 0
    assert {path: path.read_bytes() for path in original} == original
    json.dumps(report, allow_nan=False)
    changed_label = {**data()[0], "answer": 1}
    # A different gold label cannot hide a supplied candidate seen in training.
    changed_report = mc.compare_multiple_choice(runtime, [changed_label], bootstrap_samples=100)
    assert changed_report["known_demo_training_overlap"] == ["greeting"]


def test_real_edit_exposes_loss_flip_margin_and_restores_current_weights(runtime, demo):
    runtime._ensure_model()
    letter = runtime._config["vocabulary"].index("b")
    old = float(runtime.workspace.read_tensor("head.bias")[letter])
    source = {path: path.read_bytes() for path in Path(demo).rglob("*.safetensors")}
    runtime.workspace.edit("head.bias", [letter], old + 100, expected_revision=0)
    runtime._ensure_model()
    active = runtime.model.head.bias.detach().clone()
    history = runtime.workspace.history()
    report = mc.compare_multiple_choice(runtime, data()[:1], bootstrap_samples=100)
    assert report["baseline"]["examples"][0]["prediction"] == 0
    assert report["current"]["examples"][0]["prediction"] == 1
    assert report["difference"]["aggregate"]["accuracy"] == -1
    assert report["difference"]["aggregate"]["losses"] == 1
    assert report["difference"]["aggregate"]["wins"] == 0
    assert report["difference"]["aggregate"]["flips"] == 1
    assert report["difference"]["aggregate"]["worst_example_delta"]["gold_margin"] < 0
    assert report["difference"]["aggregate"]["confidence_intervals"]["accuracy"]["interval"] is None
    assert np.array_equal(active.cpu().numpy(), runtime.model.head.bias.detach().cpu().numpy())
    assert runtime.workspace.history() == history and runtime.workspace.summary()["revision"] == 1
    assert {path: path.read_bytes() for path in source} == source


@pytest.mark.parametrize("failure", ["cancel", "nan"])
def test_baseline_restores_after_cancellation_or_invalid_evidence(runtime, monkeypatch, failure):
    torch = pytest.importorskip("torch")
    runtime.workspace.edit("head.bias", [4], 19.0, expected_revision=0)
    runtime._ensure_model()
    active = runtime.model.head.bias.detach().clone()
    history = runtime.workspace.history()
    def cancelled():
        if not torch.equal(runtime.model.head.bias, active):
            raise RuntimeError("cancelled inside baseline")
    if failure == "nan":
        monkeypatch.setattr(RuntimeHarnessEngine, "_score_ids", lambda *args: (float("nan"), False))
    with pytest.raises((ValueError, RuntimeError), match="cancelled inside baseline|Non-finite"):
        mc.compare_multiple_choice(runtime, data(), bootstrap_samples=100,
                                   check_cancel=cancelled if failure == "cancel" else None)
    assert torch.equal(runtime.model.head.bias, active)
    assert runtime.workspace.history() == history
    assert runtime.workspace.summary()["revision"] == 1


def test_runtime_token_audit_rejects_prompt_and_candidate_aliases(runtime):
    rows = data()[:2]
    rows[0].update(prompt="☃", split="edit")
    rows[1].update(prompt="☄")
    mc.validate_multiple_choice(rows)  # Distinct Unicode strings pass text validation.
    with pytest.raises(ValueError, match="Repeated tokenized prompts"):
        mc.compare_multiple_choice(runtime, rows, bootstrap_samples=100)
    row = data()[0]
    row["choices"] = ["☃", "☄"]
    with pytest.raises(ValueError, match="identical token encodings"):
        mc.compare_multiple_choice(runtime, [row], bootstrap_samples=100)
    assert runtime.workspace.history() == []


def test_exact_ties_are_visible_and_choose_lowest_original_index(demo, tmp_path):
    from safetensors.numpy import load_file, save_file
    copied = tmp_path / "uniform"
    shutil.copytree(demo, copied)
    path = next(copied.glob("*.safetensors"))
    values = load_file(str(path))
    values["head.weight"] *= 0
    values["head.bias"] *= 0
    save_file(values, str(path))
    with TensorWorkspace(copied) as workspace:
        runtime = ResearchRuntime(workspace)
        rows = [{"id": "tie", "prompt": "hello", "choices": ["a", "b"], "answer": 1, "split": "holdout"}]
        report = mc.compare_multiple_choice(runtime, rows, bootstrap_samples=100)
        row = report["current"]["examples"][0]
        assert row["tie_indices"] == {"sum": [0, 1], "char": [0, 1], "token": [0, 1]}
        assert row["tie"] is True and row["prediction"] == 0
        assert row["metrics"]["gold_margin"] == 0 and row["metrics"]["accuracy"] == 0


@pytest.fixture
def hf_uniform(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    path = tmp_path / "hf"
    vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "hello": 3, "a": 4, "b": 5, "abcdef": 6, "ghijkl": 7,
             "mW": 8, "MW": 9}
    tokenizer = tokenizers.Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", bos_token="[BOS]", eos_token="[EOS]")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model = transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=len(vocab), n_positions=32,
            n_embd=16, n_layer=1, n_head=2, bos_token_id=1, eos_token_id=2))
        with torch.no_grad():
            model.get_output_embeddings().weight.zero_()
        model.save_pretrained(path, safe_serialization=True)
    fast.save_pretrained(path)
    with TensorWorkspace(path) as workspace:
        yield ResearchRuntime(workspace)


def test_actual_hf_model_normalizations_can_choose_different_answers(hf_uniform):
    rows = [{"id": "normalization", "prompt": "hello", "choices": [" a", " abcdef ghijkl"],
             "answer": 1, "split": "holdout"}]
    report = mc.compare_multiple_choice(hf_uniform, rows, normalization="char", bootstrap_samples=100)
    row = report["current"]["examples"][0]
    assert row["choice_token_counts"] == [1, 2]
    assert row["choice_character_counts"] == [2, 14]
    assert row["predictions"] == {"sum": 0, "char": 1, "token": 0}
    assert row["prediction"] == 1 and row["metrics"]["accuracy"] == 1
    assert row["metrics"]["accuracy_sum"] == 0 and row["metrics"]["accuracy_token"] == 0
    assert row["tie_indices"]["token"] == [0, 1]
    assert report["versions"]["transformers"] and report["versions"]["tokenizers"]


def test_scientific_case_is_preserved_but_token_aliases_still_rejected(hf_uniform):
    rows = [{"id": "scientific-units", "prompt": "hello", "choices": [" mW", " MW"],
             "answer": 1, "split": "holdout"}]
    canonical = mc.validate_multiple_choice(rows)
    assert canonical["examples"][0]["choices"] == [" mW", " MW"]
    report = mc.compare_multiple_choice(hf_uniform, rows, bootstrap_samples=100)
    measured = report["current"]["examples"][0]
    assert len(set(measured["choice_token_sha256"])) == 2
    assert measured["choice_token_counts"] == [1, 1]
    # Compatibility normalization would also incorrectly collapse symbols.
    symbolic = [{**rows[0], "choices": [" x²", " x2"]}]
    assert mc.validate_multiple_choice(symbolic)["examples"][0]["choices"] == [" x²", " x2"]
    # Exact strings can still be aliases under a particular actual tokenizer.
    rows[0]["choices"] = [" mW", "  mW"]
    mc.validate_multiple_choice(rows)
    with pytest.raises(ValueError, match="identical token encodings"):
        mc.compare_multiple_choice(hf_uniform, rows, bootstrap_samples=100)


def test_actual_hf_boundary_and_empty_prompt_fallback_are_audited(hf_uniform):
    rows = [{"id": "boundary", "prompt": "hello", "choices": ["a", " b"], "answer": 0, "split": "holdout"}]
    with pytest.raises(ValueError, match="boundary"):
        mc.compare_multiple_choice(hf_uniform, rows, bootstrap_samples=100)
    rows[0].update(prompt="", choices=[" a", " b"], split="edit")
    rows.append({**rows[0], "id": "fallback-alias", "prompt": "[EOS]", "split": "holdout"})
    with pytest.raises(ValueError, match="Repeated tokenized prompts"):
        mc.compare_multiple_choice(hf_uniform, rows, bootstrap_samples=100)


def test_runtime_budget_and_protocol_validation_happen_before_scoring(runtime, monkeypatch):
    calls = []
    monkeypatch.setattr(RuntimeHarnessEngine, "_score_ids", lambda *args: calls.append(True))
    with pytest.raises(ValueError, match="normalization"):
        mc.compare_multiple_choice(runtime, data(), normalization="ambiguous")
    with pytest.raises(ValueError, match="context limit"):
        mc.compare_multiple_choice(runtime, [{**data()[0], "prompt": "a" * 600}], bootstrap_samples=100)
    monkeypatch.setattr(mc, "MAX_CANDIDATE_SCORES", 1)
    with pytest.raises(ValueError, match="candidate scores"):
        mc.compare_multiple_choice(runtime, data(), bootstrap_samples=100)
    assert calls == []


def test_authored_example_is_valid_and_contains_no_external_benchmark_text():
    path = Path(__file__).resolve().parents[1] / "examples" / "multiple-choice-demo.json"
    parsed = mc.validate_multiple_choice(path.read_text(encoding="utf-8"))
    assert parsed["source"] is None
    assert "authored" in parsed["description"].lower()
    assert len(parsed["examples"]) == 3
