"""Run exact interventions on every executable scalar of a small native Qwen2."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from neural_weight_lab.exact import ExactPlan, list_exact, merge_exact, open_exact, run_exact
from neural_weight_lab.exact_query import ExactSearch, profile_exact, search_exact
from neural_weight_lab.exact_store import SOURCES
from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.tensors import TensorWorkspace

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

EXAMPLES = [
    {"group": "greeting", "prompt": "hi", "target": "there friend"},
    {"group": "control", "prompt": "one two", "target": "there"},
]


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.delenv("NWL_MEMORY_BUDGET_MB", raising=False)
    monkeypatch.delenv("NWL_MAX_RUNTIME_PARAMETERS", raising=False)
    try:
        words = ["[UNK]", "[BOS]", "[EOS]", "hi", "there", "friend", "one", "two"]
        backend = tokenizers.Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        config = transformers.Qwen2Config(
            vocab_size=len(words), hidden_size=2, intermediate_size=3,
            num_hidden_layers=2, num_attention_heads=1, num_key_value_heads=1,
            max_position_embeddings=32, bos_token_id=1, eos_token_id=2, pad_token_id=0,
            tie_word_embeddings=True, attention_dropout=0,
        )
        path = tmp_path / "qwen"
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(7234)
            model = transformers.Qwen2ForCausalLM(config).eval()
            for param in model.parameters():
                param.uniform_(-0.35, 0.35)
            # One mathematically unchanged intervention exercises explicit zeros.
            model.model.layers[0].self_attn.q_proj.bias[0] = 0.0
            model.save_pretrained(path, safe_serialization=True)
        transformers.PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token=words[0], bos_token=words[1], eos_token=words[2],
        ).save_pretrained(path)
        yield path
    finally:
        torch.set_num_threads(previous)


def test_complete_without_gradients_and_compare_every_coordinate(checkpoint, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Exact plans must not use gradients, Hessians or attribution")

    monkeypatch.setattr(torch.autograd, "grad", forbidden)
    monkeypatch.setattr(torch.autograd, "backward", forbidden)
    root = tmp_path / "evidence"
    model_file = checkpoint / "model.safetensors"
    original_hash = hashlib.sha256(model_file.read_bytes()).digest()
    with TensorWorkspace(checkpoint) as workspace:
        runtime = ResearchRuntime(workspace)
        revision = runtime.revision
        scan_info = run_exact(runtime, root, ExactPlan(
            name="Full coverage on Qwen", examples=EXAMPLES, verify_every=3,
        ))
        direct_info = run_exact(runtime, root, ExactPlan(examples=EXAMPLES, strategy="full"))

        for info in (scan_info, direct_info):
            assert info["coordinates"] > 100
            assert info["total"] == info["completed"] == info["coordinates"] * len(EXAMPLES)
            assert info["complete"] and info["pending"] == 0
            assert info["completed"] == sum(info["counts"].values())
            assert sum(x["completed"] for x in info["by_example"]) == info["total"]
            assert sum(x["completed"] for x in info["layers"]) == info["total"]
        assert scan_info["id"] != direct_info["id"]
        assert scan_info["checked"] > 0
        assert 0 <= scan_info["max_error"] < 2e-6

        with open_exact(workspace, root, scan_info["id"]) as scan, \
                open_exact(workspace, root, direct_info["id"]) as direct:
            assert len(scan.tensors) == len(direct.tensors)
            assert sum(t["count"] for t in scan.tensors) == scan_info["coordinates"]
            for row in scan.tensors:
                for index in range(len(EXAMPLES)):
                    finite, source = scan.store.read(index, row["tensor"], 0, row["count"])
                    measured, baseline_source = direct.store.read(index, row["tensor"], 0, row["count"])
                    assert finite.size == measured.size == row["count"]
                    assert set(source) <= {1, 2, 3, 4, 5, 6}
                    assert {SOURCES[s] for s in baseline_source} <= {"full", "zero"}
                    np.testing.assert_allclose(finite, measured, rtol=0, atol=2e-6)

            tied = next(row for row in scan.tensors if "lm_head.weight" in [row["tensor"], *row["aliases"]])
            one = profile_exact(scan, "lm_head.weight", [0, 0])
            used = profile_exact(scan, tied["tensor"], [3, 0])
            assert {r["source"] for r in one["observations"]} == {"head"}
            assert [r["source"] for r in used["observations"]] == ["full", "head"]
            zero = profile_exact(scan, "model.layers.0.self_attn.q_proj.bias", [0])
            assert all(r["delta"] == 0 and r["source"] == "zero" for r in zero["observations"])
            original = profile_exact(direct, "model.layers.0.self_attn.q_proj.bias", [0])
            assert all(r["source"] == "zero" for r in original["observations"])

            query = ExactSearch(scan_id=scan.id, targets=["greeting"],
                                preserve={"control": 1.0}, limit=5)
            found = search_exact(scan, query)
            assert found["searched"] == found["total"] == scan_info["coordinates"]
            assert len(found["hits"]) == 5
            assert all(r["source"] in SOURCES[1:] for r in found["hits"])
            assert all(g["observed"] == 1 for hit in found["hits"] for g in hit["groups"])
        repeated = run_exact(runtime, root, ExactPlan(scan_id=scan_info["id"]))
        assert repeated["added"] == 0 and repeated["complete"]
        assert runtime.revision == revision
        assert workspace.patch()["edits"] == []
    assert hashlib.sha256(model_file.read_bytes()).digest() == original_hash


def test_independent_workers_resume_and_merge_one_evidence_set(checkpoint, tmp_path):
    first, second, union = (tmp_path / name for name in ("first", "second", "union"))
    parameters = {
        "name": "Distributed finite scan", "examples": EXAMPLES, "strategy": "full",
        "worker_count": 2,
    }
    with TensorWorkspace(checkpoint) as workspace:
        runtime = ResearchRuntime(workspace)
        a = run_exact(runtime, first, ExactPlan(**parameters, max_cases=5))
        assert 0 < a["added"] <= 5
        assert a["completed"] == a["added"] and not a["complete"]
        assert sum(row["completed"] > 0 for row in a["by_example"]) == 2

        identifier = a["id"]
        a = run_exact(runtime, first, ExactPlan(scan_id=identifier, worker_index=0, worker_count=2))
        b = run_exact(runtime, second, ExactPlan(**parameters, worker_index=1))
        assert b["id"] == identifier
        assert 0 < a["completed"] < a["total"]
        assert 0 < b["completed"] < b["total"]
        assert a["completed"] + b["completed"] == a["total"]

        combined_a = merge_exact(workspace, union, first, identifier)
        assert combined_a["completed"] == a["completed"]
        combined = merge_exact(workspace, union, second, identifier)
        assert combined["complete"] and combined["completed"] == combined["total"]
        retried = merge_exact(workspace, union, second, identifier)
        assert retried["completed"] == combined["completed"]
        assert list_exact(workspace, union)[0]["id"] == identifier

        # A local weight overlay invalidates the immutable original run.
        workspace.edit("model.layers.0.self_attn.q_proj.bias", [0], 0.125, workspace.revision)
        assert list_exact(workspace, union) == []
        with pytest.raises(ValueError):
            with open_exact(workspace, union, identifier):
                pytest.fail("Stale exact scan opened for a different model revision")
        with pytest.raises(ValueError):
            merge_exact(workspace, tmp_path / "invalid", second, identifier)
