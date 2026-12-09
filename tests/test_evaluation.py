"""Held-out protocols, actual metrics, baseline restoration, and harness contracts."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neural_weight_lab.evaluation import (
    _checkpoint_baseline,
    answer_metrics,
    compare_evaluation,
    evaluate_dataset,
    greedy_generate,
    paired_bootstrap,
    parse_dataset,
)
from neural_weight_lab.lm_eval_adapter import RuntimeHarnessEngine
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace


def dataset():
    return [
        {"id": "edit", "prompt": "the sky is", "target": " blue", "group": "facts", "split": "edit"},
        {"id": "validation", "prompt": "the sun is", "target": " bright", "group": "facts", "split": "validation"},
        {"id": "holdout-1", "prompt": "hello", "target": " world", "group": "greeting", "split": "holdout"},
        {"id": "holdout-2", "prompt": "good", "target": " morning", "group": "greeting", "split": "holdout"},
        {"id": "holdout-3", "prompt": "1 + 1 =", "target": " 2", "group": "arithmetic", "split": "holdout"},
    ]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    pytest.importorskip("torch")
    return create_demo(tmp_path_factory.mktemp("evaluation") / "model")


@pytest.fixture
def runtime(model_dir):
    with TensorWorkspace(model_dir) as workspace:
        yield ResearchRuntime(workspace)


def test_dataset_jsonl_hash_and_explicit_splits():
    records = dataset()
    from_list = parse_dataset(records)
    from_lines = parse_dataset("\n".join(json.dumps(row) for row in records))
    assert from_list == from_lines
    assert parse_dataset(from_list) == from_list
    assert from_list["split_counts"] == {"edit": 1, "validation": 1, "holdout": 3}
    changed = json.loads(json.dumps(records))
    changed[-1]["target"] = " 3"
    assert parse_dataset(changed)["dataset_sha256"] != from_list["dataset_sha256"]
    assert parse_dataset(records[:1])["split_counts"]["holdout"] == 0


@pytest.mark.parametrize("change,match", [
    (lambda rows: rows[0].pop("split"), "explicit"),
    (lambda rows: rows[1].update(id="edit"), "Duplicate example id"),
    (lambda rows: rows[1].update(prompt="  THE  SKY IS "), "Cross-split"),
    (lambda rows: rows[1].update(prompt="ｔｈｅ ｓｋｙ ｉｓ"), "Cross-split"),
    (lambda rows: rows[0].update(answers=["other"]), "include the target"),
    (lambda rows: rows[0].update(extra="ignored?"), "Unknown fields"),
])
def test_dataset_rejects_leakage_and_ambiguous_protocol(change, match):
    rows = dataset()
    change(rows)
    with pytest.raises(ValueError, match=match):
        parse_dataset(rows)


def test_dataset_rejects_same_split_duplicate_and_invalid_json():
    records = dataset()
    records.append({**records[0], "id": "duplicate"})
    with pytest.raises(ValueError, match="Duplicate normalized"):
        parse_dataset(records)
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        parse_dataset('{"examples": [], "examples": []}')
    with pytest.raises(ValueError, match="Non-finite"):
        parse_dataset('{"examples": NaN}')
    with pytest.raises(ValueError, match="2 MiB"):
        parse_dataset(" " * (2 * 1024 * 1024 + 1))


def test_same_split_alternative_answers_share_one_sampling_unit():
    records = dataset()
    records.append({**records[2], "id": "same-question", "prompt": "  HELLO ", "target": " blue"})
    with pytest.raises(ValueError, match="Repeated normalized prompt"):
        parse_dataset(records)
    records.pop()
    records[2]["answers"] = [" world", " blue"]
    parsed = parse_dataset(records)
    assert parsed["split_counts"]["holdout"] == 3
    assert parsed["examples"][2]["answers"] == [" world", " blue"]



def test_dataset_near_limit_reparses_without_counting_generated_metadata(monkeypatch):
    from neural_weight_lab import evaluation
    monkeypatch.setattr(evaluation, "MAX_DATASET_BYTES", 4096)
    raw = json.dumps([{"prompt": "x" * 3800, "target": "y", "split": "holdout"}])
    assert len(raw.encode("utf-8")) < evaluation.MAX_DATASET_BYTES
    parsed = parse_dataset(raw)
    serialized = json.dumps(parsed, ensure_ascii=False)
    assert len(serialized.encode("utf-8")) > evaluation.MAX_DATASET_BYTES
    assert parse_dataset(parsed) == parsed
    assert parse_dataset(parse_dataset(parsed)) == parsed
    # A canonical object is idempotent; oversized raw text still fails its own limit.
    with pytest.raises(ValueError, match="dataset exceeds"):
        parse_dataset(serialized)


def test_dataset_checks_normalized_size_before_returning_expanded_defaults(monkeypatch):
    from neural_weight_lab import evaluation
    monkeypatch.setattr(evaluation, "MAX_DATASET_BYTES", 4096)
    raw = json.dumps([{"prompt": "x" * 200, "target": "y" * 1900, "split": "holdout"}])
    assert len(raw.encode("utf-8")) < evaluation.MAX_DATASET_BYTES
    with pytest.raises(ValueError, match="Normalized evaluation dataset exceeds"):
        parse_dataset(raw)


@pytest.mark.parametrize("backend,installed,expected", [
    ("torch-demo", {}, {}),
    ("transformers", {"transformers": "4.test", "tokenizers": "0.test"},
     {"transformers": "4.test", "tokenizers": "0.test"}),
    ("transformers", {"transformers": "4.test"}, {"transformers": "4.test", "tokenizers": None}),
])
def test_report_records_hf_distribution_versions_only_for_hf(backend, installed, expected, monkeypatch):
    from neural_weight_lab import evaluation
    queries = []
    def version(package):
        queries.append(package)
        if package not in installed:
            raise evaluation.metadata.PackageNotFoundError(package)
        return installed[package]
    monkeypatch.setattr(evaluation.metadata, "version", version)
    monkeypatch.setattr(evaluation, "_torch", lambda: SimpleNamespace(__version__="test-torch"))
    fake_runtime = SimpleNamespace(
        _backend=backend, _config={}, revision=0, _ensure_model=lambda: None,
        _eos_ids=lambda: {3},
        _encode=lambda text: [0] if text else [], _context_limit=lambda: 512,
        model=SimpleNamespace(state_dict=lambda: {}),
        workspace=SimpleNamespace(patch=lambda: {"base": {}, "edits": []}),
        provenance=lambda: {"backend": backend},
    )
    _, _, _, report = evaluation._prepare(fake_runtime, dataset(), "holdout", 1, [], None)
    assert {key: report["versions"][key] for key in ("transformers", "tokenizers")
            if key in report["versions"]} == expected
    assert queries == (["transformers", "tokenizers"] if backend == "transformers" else [])


def test_metrics_are_explicit_multilingual_and_multiset_based():
    assert answer_metrics("  ＨＥＬＬＯ   café", ["hello café"]) == {
        "exact_match": 0.0, "normalized_exact_match": 1.0, "token_f1": 1.0}
    assert answer_metrics("a a b", ["a b"])["token_f1"] == pytest.approx(0.8)
    assert answer_metrics("the sky", ["sky"])["normalized_exact_match"] == 0
    assert answer_metrics("world!", ["world"])["normalized_exact_match"] == 0
    assert answer_metrics("", ["", "nonempty"])["token_f1"] == 1
    assert answer_metrics("blue", ["red", "blue"])["exact_match"] == 1


def test_paired_bootstrap_reproducible_and_small_samples_qualified():
    first = paired_bootstrap([-1, 0, 1, 1], samples=500, seed=13)
    assert first == paired_bootstrap([-1, 0, 1, 1], samples=500, seed=13)
    assert first["mean_delta"] == 0.25
    assert first["interval"][0] <= 0.25 <= first["interval"][1]
    assert first["warnings"]
    singleton = paired_bootstrap([1])
    assert singleton["interval"] is None
    assert singleton["status"] == "insufficient_examples"
    zeros = paired_bootstrap([0, 0])
    assert zeros["interval"] == [0, 0]
    assert any("degenerate" in text for text in zeros["warnings"])
    with pytest.raises(ValueError):
        paired_bootstrap([0], seed=True)


def test_unedited_comparison_is_identical_and_discloses_demo_overlap(runtime):
    report = compare_evaluation(runtime, dataset(), max_new_tokens=12, bootstrap_samples=100)
    assert report["active_edit_count"] == 0
    assert report["known_demo_training_overlap"] == ["holdout-1", "holdout-2", "holdout-3"]
    assert 0 < report["baseline"]["aggregate"]["normalized_exact_match"] <= 1.0
    assert report["baseline"]["examples"][0]["completion"] == " world"
    assert report["baseline"]["examples"] == report["current"]["examples"]
    assert report["difference"]["aggregate"]["mean_target_logprob"] == 0
    assert report["difference"]["groups"]["arithmetic"]["confidence_intervals"]["exact_match"]["interval"] is None
    assert report["resources"]["model_storage_bytes"] > 0
    assert runtime.workspace.history() == []
    json.dumps(report, allow_nan=False)


def test_real_edit_changes_task_metrics_and_restores_active_model(runtime):
    runtime._ensure_model()
    letter = runtime._config["vocabulary"].index("b")
    old = runtime.workspace.read_tensor("head.bias")[letter]
    runtime.workspace.edit("head.bias", [letter], float(old) + 100, expected_revision=0)
    runtime._ensure_model()
    active = runtime.model.head.bias.detach().clone()
    history = runtime.workspace.history()
    report = compare_evaluation(runtime, dataset(), max_new_tokens=12, bootstrap_samples=100)
    baseline_accuracy = report["baseline"]["aggregate"]["normalized_exact_match"]
    assert baseline_accuracy > 0
    assert report["current"]["aggregate"]["normalized_exact_match"] == 0
    assert report["difference"]["aggregate"]["normalized_exact_match"] == -baseline_accuracy
    assert report["difference"]["aggregate"]["worst_example_delta"]["mean_target_logprob"] < 0
    assert report["revision"] == runtime.revision == 1
    assert runtime.workspace.history() == history
    assert np.array_equal(runtime.model.head.bias.detach().cpu().numpy(), active.cpu().numpy())
    assert evaluate_dataset(runtime, dataset(), max_new_tokens=12)["current"]["examples"] == report["current"]["examples"]


def test_baseline_restores_on_scoring_exception(runtime, monkeypatch):
    runtime.workspace.edit("head.bias", [4], 12, expected_revision=0)
    runtime._ensure_model()
    active = runtime.model.head.bias.detach().clone()
    def fail(*_args):
        raise RuntimeError("scoring interrupted")
    monkeypatch.setattr(runtime, "_score", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        compare_evaluation(runtime, dataset(), max_new_tokens=12)
    assert np.array_equal(runtime.model.head.bias.detach().cpu().numpy(), active.cpu().numpy())
    assert runtime.revision == 1


def test_cancellation_during_baseline_generation_restores(runtime):
    runtime.workspace.edit("head.bias", [4], 12, expected_revision=0)
    runtime._ensure_model()
    active = runtime.model.head.bias.detach().clone()
    calls = 0
    def cancel():
        nonlocal calls
        calls += 1
        if calls == 6:
            raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError, match="cancelled"):
        compare_evaluation(runtime, dataset(), max_new_tokens=12, check_cancel=cancel)
    assert calls == 6
    assert np.array_equal(runtime.model.head.bias.detach().cpu().numpy(), active.cpu().numpy())


def test_baseline_shared_storage_aliases_and_buffer_restore():
    torch = pytest.importorskip("torch")
    class Shared(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
            self.second = self.first
            self.register_buffer("buffer", torch.tensor(8.0))
    model = Shared()
    runtime = SimpleNamespace(model=model, _checkpoint_state=model.state_dict)
    edits = [{"tensor": name, "indices": [0], "old": 1.0} for name in ("first", "second")]
    edits.append({"tensor": "buffer", "indices": [], "old": 2.0})
    with _checkpoint_baseline(runtime, {"edits": edits}):
        assert float(runtime.model.first[0].detach()) == float(runtime.model.second[0].detach()) == 1
        assert float(runtime.model.buffer) == 2
    assert float(runtime.model.first[0].detach()) == float(runtime.model.second[0].detach()) == 3
    assert float(runtime.model.buffer) == 8
    edits[1]["old"] = -1
    with pytest.raises(ValueError, match="aliases disagree"):
        with _checkpoint_baseline(runtime, {"edits": edits}):
            pass
    assert float(runtime.model.first[0].detach()) == 3


def test_generation_stop_sequence_is_not_target_length_truncation(runtime):
    result = greedy_generate(runtime, "hello", max_new_tokens=12, stop=["or"])
    assert result["completion"] == " w"
    assert result["stop_reason"] == "stop_sequence"
    assert result["generated_tokens"] == 4
    with pytest.raises(ValueError, match="token budget"):
        compare_evaluation(runtime, [{"prompt": "x" * 510, "target": "y", "split": "holdout"}], max_new_tokens=12)


def test_harness_uses_sum_log_probability_and_greedy_flags(runtime):
    adapter = RuntimeHarnessEngine(runtime)
    request = SimpleNamespace(args=("hello", " world"))
    score, greedy = adapter.loglikelihood([request])[0]
    direct, tokens = runtime._score("hello", " world")
    assert score == pytest.approx(float(direct.detach()) * tokens, abs=2e-7)
    assert greedy is True
    score2, greedy2 = adapter.loglikelihood([SimpleNamespace(args=("hello", " blue"))])[0]
    assert score2 < score
    assert greedy2 is False
    assert adapter.loglikelihood([SimpleNamespace(args=("hello", ""))]) == [(0, True)]
    assert adapter.generate_until([SimpleNamespace(args=("hello", {"until": ["\n"], "max_gen_toks": 12}))]) == [" world"]
    with pytest.raises(ValueError, match="greedy"):
        adapter.generate_until([SimpleNamespace(args=("hello", {"temperature": 0.7}))])
    with pytest.raises(ValueError, match="Unsupported"):
        adapter.generate_until([SimpleNamespace(args=("hello", {"top_p": 1}))])


def test_harness_detects_revision_drift_and_boundary_merges(runtime, monkeypatch):
    adapter = RuntimeHarnessEngine(runtime)
    runtime.workspace.edit("head.bias", [4], 12, expected_revision=0)
    with pytest.raises(ValueError, match="revision changed"):
        adapter.loglikelihood([SimpleNamespace(args=("h", "e"))])
    adapter = RuntimeHarnessEngine(runtime)
    original = runtime._encode
    monkeypatch.setattr(runtime, "_encode", lambda text: [4] if text == "ab" else original(text))
    with pytest.raises(ValueError, match="boundary"):
        adapter.loglikelihood([SimpleNamespace(args=("a", "b"))])


def test_harness_rolling_scores_each_token_once_with_full_final_window(runtime, monkeypatch):
    adapter = RuntimeHarnessEngine(runtime)
    monkeypatch.setattr(runtime, "_context_limit", lambda: 4)
    calls = []
    actual_score = adapter._score_ids
    def capture(prefix, target):
        calls.append((list(prefix), list(target)))
        return actual_score(prefix, target)
    monkeypatch.setattr(adapter, "_score_ids", capture)
    text = "hello worl"
    tokens = runtime._encode(text)
    result = adapter.loglikelihood_rolling([SimpleNamespace(args=(text,))])
    assert [item for _, target in calls for item in target] == tokens
    assert [len(target) for _, target in calls] == [4, 4, 2]
    assert calls[-1][0] == tokens[5:8]
    expected = sum(actual_score(prefix, target)[0] for prefix, target in calls)
    assert result[0] == pytest.approx(expected)


def test_real_harness_factory_when_optional_dependency_present(runtime):
    pytest.importorskip("lm_eval.api.model")
    from lm_eval.api.model import LM
    from neural_weight_lab.lm_eval_adapter import create_lm_eval_adapter
    adapter = create_lm_eval_adapter(runtime)
    assert isinstance(adapter, LM)
    assert adapter.rank == 0 and adapter.world_size == 1
    assert adapter.loglikelihood([SimpleNamespace(args=("hello", " world"))])[0][1]


def test_real_harness_evaluator_with_local_in_memory_tasks(runtime, monkeypatch):
    evaluator = pytest.importorskip("lm_eval.evaluator")
    datasets = pytest.importorskip("datasets")
    from lm_eval.api.task import ConfigurableTask
    from neural_weight_lab.lm_eval_adapter import create_lm_eval_adapter
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    records = [{"prompt": "hello", "target": " world"}, {"prompt": "hello", "target": " blue"}]
    def local_data(**_kwargs):
        return datasets.DatasetDict({"test": datasets.Dataset.from_list(records)})
    task = ConfigurableTask(config={
        "task": "nwl_offline", "custom_dataset": local_data, "test_split": "test", "num_fewshot": 0,
        "output_type": "generate_until", "doc_to_text": "prompt", "doc_to_target": "target",
        "generation_kwargs": {"until": ["\n"], "max_gen_toks": 12, "do_sample": False},
        "process_results": lambda doc, results: {"nwl_accuracy": float(results[0] == doc["target"])},
        "metric_list": [{"metric": "nwl_accuracy", "aggregation": "mean", "higher_is_better": True}],
    })
    adapter = create_lm_eval_adapter(runtime)
    result = evaluator.evaluate(adapter, {"nwl_offline": task}, bootstrap_iters=0, log_samples=True)
    assert result["results"]["nwl_offline"]["nwl_accuracy,none"] == 0.5
    assert len(result["samples"]["nwl_offline"]) == 2
    assert runtime.revision == 0 and runtime.workspace.history() == []
