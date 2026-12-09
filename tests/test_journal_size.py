"""Bound journal publication to the same bytes that saved-result retrieval reads."""
import hashlib
import json

import pytest

from neural_weight_lab.app import Lab, MAX_EXPERIMENT_BYTES


@pytest.fixture(scope="module")
def model_directory(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    root = tmp_path_factory.mktemp("journal-native-model")
    destination = root / "authored"
    vocabulary = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "aaa": 3, "end": 4,
                  **{f"id{i:04d}": i + 5 for i in range(1024)}}
    tokenizer = tokenizers.Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer,
        unk_token="[UNK]", bos_token="[BOS]", eos_token="[EOS]")
    fast.save_pretrained(destination)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
            vocab_size=len(vocabulary), n_positions=512, n_ctx=512,
            n_embd=4, n_layer=1, n_head=1, bos_token_id=1, eos_token_id=2))
        model.save_pretrained(destination, safe_serialization=True)
    return root


@pytest.fixture
def lab(model_directory, tmp_path, monkeypatch):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    workspace = Lab(model_directory, tmp_path / "work")
    workspace.open("authored")
    try:
        yield workspace
    finally:
        workspace.jobs.close()
        workspace.workspace.close()


def test_real_suite_manifest_survives_journal_round_trip(lab):
    from neural_weight_lab.evaluation_suites import MAX_SUITE_BYTES, compare_suite, parse_suite

    # Every declared row fits the actual 512-token research bound. Only one
    # holdout row is scored; the other rows exercise frozen manifest retention.
    suite = {"schema": "nwl-evaluation-suite-v1", "name": "Valid bounded journal fixture",
             "tasks": [{"id": "task", "name": "Bounded task", "max_new_tokens": 1,
                        "stop": [], "dataset": {"name": "Bounded declarations", "examples": [
                            {"id": str(i), "prompt": "aaa " * 486 + f"id{i:04d}",
                             "target": " end", "split": "holdout" if i == 0 else "edit"}
                            for i in range(1024)]}}]}
    source = json.dumps(suite, separators=(",", ":"))
    assert len(source.encode("utf-8")) < MAX_SUITE_BYTES
    frozen = parse_suite(source)
    assert frozen["counts"] == {"tasks": 1, "selected_examples": 1, "declared_examples": 1024}
    report = compare_suite(lab.runtime, frozen, bootstrap_samples=100)
    assert report["status"] == "completed" and report["restoration"]["restored"] is True
    assert max(row["input_tokens"] for row in report["tasks"][0]["prompt_manifest"]["examples"]) == 487

    record = lab.record("evaluation_suite", {"suite": source, "bootstrap_samples": 100, "seed": 1729}, report)
    # This valid measured record exceeded the reader's limit when indented.
    assert len(json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8")) > MAX_EXPERIMENT_BYTES
    path = next(lab.journal_dir.glob("*.json"))
    assert path.stat().st_size <= MAX_EXPERIMENT_BYTES
    assert lab.experiments() == [record]

    patch = lab.workspace.patch()
    patch.pop("created_at", None)
    canonical = json.dumps(patch, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert record["weight_snapshot_sha256"] == hashlib.sha256(canonical).hexdigest()
    snapshot = lab.snapshots_dir / f"{record['weight_snapshot_sha256']}.json"
    assert snapshot.read_text(encoding="utf-8") == json.dumps(patch, ensure_ascii=False, indent=2)


def test_limit_counts_the_complete_record_before_publishing_files(lab):
    assert MAX_EXPERIMENT_BYTES == 16 * 1024 * 1024
    # Neither half exceeds the budget; their combined record plus metadata does.
    half = "x" * (MAX_EXPERIMENT_BYTES // 2)
    with pytest.raises(ValueError, match="Complete experiment journal record exceeds"):
        lab.record("size-check", {"input": half}, {"result": half})
    assert list(lab.journal_dir.iterdir()) == []
    assert list(lab.snapshots_dir.iterdir()) == []
    assert lab.workspace.revision == 0
    saved = lab.record("size-check", {"input": "bounded"}, {"result": "retained"})
    assert lab.experiments() == [saved]


def test_limit_counts_utf8_bytes_and_keeps_existing_evidence(lab):
    existing = lab.record("size-check", {}, {"result": "already retained"})
    snapshots = {path.name: path.read_bytes() for path in lab.snapshots_dir.iterdir()}
    # A Unicode serialization fixture: character count alone understates bytes.
    large = "\u00e9" * (MAX_EXPERIMENT_BYTES // 2)
    assert len(large) < MAX_EXPERIMENT_BYTES
    with pytest.raises(ValueError, match="16 MiB storage and retrieval budget"):
        lab.record("size-check", {}, {"result": large})
    assert lab.experiments() == [existing]
    assert {path.name: path.read_bytes() for path in lab.snapshots_dir.iterdir()} == snapshots


def test_existing_indented_journals_remain_readable(lab):
    record = lab.record("format-check", {}, {"result": "new compact record"})
    legacy = {**record, "id": "a" * 32, "result": {"result": "existing indented record"}}
    (lab.journal_dir / "legacy-format.json").write_text(
        json.dumps(legacy, ensure_ascii=False, indent=2), encoding="utf-8")
    records = {item["id"]: item for item in lab.experiments()}
    assert records == {record["id"]: record, legacy["id"]: legacy}
    assert len(list(lab.snapshots_dir.glob("*.json"))) == 1
