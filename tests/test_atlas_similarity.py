from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from neural_weight_lab.atlas_similarity import similar
from neural_weight_lab.tensors import TensorWorkspace


EMBEDDING = "model.embed_tokens.weight"


@pytest.fixture
def checkpoint(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    names = ("[UNK]", "music", "melody", "airplane", "flight", "weather")
    vocab = {name: index for index, name in enumerate(names)}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(["[UNK]"])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    rows = np.asarray([[0, 0], [1, 0], [20, 0], [0, 1], [0, 9], [-2, 0]], dtype=np.float32)
    save_file({EMBEDDING: rows}, tmp_path / "model.safetensors")
    return tmp_path


@pytest.fixture
def scan():
    return SimpleNamespace(completed=[0, 1, 3], examples=[
        {"group": "flight", "prompt": "airplane", "target": " flight"},
        {"group": "melody", "prompt": "melody", "target": " melody"},
        {"group": "music", "prompt": "music", "target": " music"},
        {"group": "weather", "prompt": "weather", "target": " weather"},
    ])


def test_suggestions_score_unseen_synonyms_and_only_completed_examples(checkpoint, scan, monkeypatch):
    with TensorWorkspace(checkpoint) as workspace:
        def fail_full_read(*_args):
            raise AssertionError("Similarity must read selected rows instead of the whole table.")

        monkeypatch.setattr(workspace, "read_tensor", fail_full_read)
        assert similar(workspace, scan, "music", limit=3) == [
            {"example_index": 1, "similarity": 1.0},
            {"example_index": 0, "similarity": 0.0},
            {"example_index": 3, "similarity": -1.0},
        ]
        assert similar(workspace, scan, "not-in-vocabulary") == []
        assert similar(workspace, scan, " " * 5000) == []
        with pytest.raises(ValueError, match="similar examples"):
            similar(workspace, scan, "music", limit=1000)


def test_suggestions_respect_overlay_and_keep_source_read_only(checkpoint, scan):
    with TensorWorkspace(checkpoint) as workspace:
        workspace.edit(EMBEDDING, [1, 0], 0)
        workspace.edit(EMBEDDING, [1, 1], 1)
        assert similar(workspace, scan, "music", limit=1) == [{"example_index": 0, "similarity": 1.0}]
        assert workspace.revision == 2
        workspace.undo()
        workspace.undo()
        assert similar(workspace, scan, "music", limit=1) == [{"example_index": 1, "similarity": 1.0}]


def test_suggestions_are_optional_for_missing_tokenizers_and_demo(checkpoint, scan):
    with TensorWorkspace(checkpoint) as workspace:
        demo = checkpoint / "nwl_model.json"
        demo.write_text("{}", encoding="utf-8")
        assert similar(workspace, scan, "music") == []
        demo.unlink()
        (checkpoint / "tokenizer.json").write_text("not a tokenizer", encoding="utf-8")
        assert similar(workspace, scan, "music") == []
        (checkpoint / "tokenizer.json").unlink()
        assert similar(workspace, scan, "music") == []


def test_suggestions_ignore_missing_dense_embeddings(checkpoint, scan):
    save_file({EMBEDDING: np.ones((6, 2), dtype=np.int32)}, checkpoint / "model.safetensors")
    with TensorWorkspace(checkpoint) as workspace:
        assert similar(workspace, scan, "music") == []
