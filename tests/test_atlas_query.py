import numpy as np
import pytest
from safetensors.numpy import save_file

from neural_weight_lab.atlas_query import matrix, profile, search
from neural_weight_lab.atlas_scores import ScoreReader, ScoreWriter
from neural_weight_lab.tensors import TensorWorkspace


UP = "model.layers.0.mlp.up_proj.weight"
DOWN = "model.layers.0.mlp.down_proj.weight"
EMBED = "model.embed_tokens.weight"
ALIAS = "lm_head.weight"


class _Scan:
    def __init__(self, path):
        self.tensors = [
            {"tensor": UP, "shape": [2, 2], "count": 4, "offset": 0, "aliases": []},
            {"tensor": DOWN, "shape": [2, 2], "count": 4, "offset": 4, "aliases": []},
            {"tensor": EMBED, "shape": [2, 1], "count": 2, "offset": 8, "aliases": [ALIAS]},
        ]
        self.examples = [
            {"prompt": "1 + 2 =", "target": " 3", "group": "addition"},
            {"prompt": "3 + 4 =", "target": " 7", "group": "addition"},
            {"prompt": "May I come in?", "target": " Please do.", "group": "style"},
            {"prompt": "How is the weather?", "target": " Sunny.", "group": "weather"},
        ]
        self.completed = [2, 1, 0]
        self.summaries, self.paths = [], []
        for index, arrays in enumerate((
            ([2, 1, 0, 0], [0, 0, 0, -5], [4, 0]),
            ([-3, 0, 0, 0], [0, 6, 0, -3], None),
            ([1, 0, 0, 0], [0, 0, 0, 0], [9, -2]),
        )):
            dest = path / f"{index}.scores"
            with ScoreWriter(dest, self.tensors) as writer:
                unused = []
                for layout, data in zip(self.tensors, arrays):
                    if data is None:
                        unused.append(layout["tensor"])
                    else:
                        writer.emit(layout["tensor"], 0, np.array(data, dtype=np.float32))
                self.summaries.append(writer.finish(unused))
            self.paths.append(dest)

    def reader(self, index):
        return ScoreReader(self.paths[index], self.tensors)

    def summary(self, index):
        return self.summaries[index]


@pytest.fixture
def scan(tmp_path):
    return _Scan(tmp_path)


def test_layer_group_matrix_counts_unique_coordinates(scan):
    rows = {(row["layer"], row["group"]): row for row in matrix(scan)}
    assert list(rows) == [("0", "addition"), ("0", "style"), ("other", "addition"), ("other", "style")]
    assert rows["0", "addition"] == {
        "layer": "0", "group": "addition", "count": 8, "mean_abs": 20 / 16, "peak": 6,
    }
    # The embedding is unused on one of the two addition examples.
    assert rows["other", "addition"]["mean_abs"] == 1.0
    assert rows["other", "addition"]["count"] == 2


def test_search_deduplicates_and_filters_by_behavior_structure_and_sign(scan):
    hits = search(scan, "addition layer 0", direction="negative")
    assert [(hit["tensor"], hit["indices"], hit["score"], hit["example_index"]) for hit in hits] == [
        (DOWN, [1, 1], -5, 0), (UP, [0, 0], -3, 1),
    ]
    assert search(scan, "weather") == []
    assert search(scan, "output head", group="addition") == [
        {"tensor": EMBED, "indices": [0, 0], "score": 4, "example_index": 0, "layer": "other"},
    ]
    assert search(scan, group="style", limit=1)[0]["score"] == 9


def test_search_exact_alias_returns_covered_zero_and_checks_indices(scan):
    assert search(scan, f"{ALIAS}[1, 0]", group="addition") == [
        {"tensor": EMBED, "indices": [1, 0], "score": 0, "example_index": 0, "layer": "other"},
    ]
    assert search(scan, f"{ALIAS}[1, 0]", group="addition", direction="negative") == []
    assert search(scan, f"{ALIAS}[1, 0]", layer="0") == []
    with pytest.raises(ValueError, match="outside this tensor"):
        search(scan, f"{ALIAS}[2, 0]")
    with pytest.raises(ValueError, match="limit"):
        search(scan, limit=33)


def test_profile_reads_selected_scores_and_structural_neighbor(scan, tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")
    model = tmp_path / "model.safetensors"
    save_file({
        UP: np.ones((2, 2), dtype=np.float32),
        DOWN: np.ones((2, 2), dtype=np.float32),
        EMBED: np.ones((2, 1), dtype=np.float32),
    }, model)
    with TensorWorkspace(model) as workspace:
        workspace.edit(UP, [0, 0], 4)
        row = profile(scan, workspace, UP, [0, 0])
        assert row["value"] == 4
        assert row["example_index"] == 1
        assert [effect["score"] for effect in row["effects"]] == [2, -3, 1]
        assert row["description"]["neuron"] == 0
        assert any(neighbor["tensor"] == DOWN for neighbor in row["neighbors"])
        alias = profile(scan, workspace, ALIAS, [1, 0], example_index=0)
        assert alias["tensor"] == EMBED
        assert alias["effects"][1] == {"example_index": 1, "score": 0, "unused": True}
        with pytest.raises(ValueError, match="no completed scores"):
            profile(scan, workspace, UP, [0, 0], example_index=3)


def test_browse_ranges_cross_tensors_and_reach_zeroes(scan):
    from neural_weight_lab.atlas_query import browse
    first = browse(scan, "addition", start=3, limit=4)
    assert first["total"] == 10
    assert [(r["tensor"], r["indices"], r["score"]) for r in first["hits"]] == [
        (UP, [1, 1], 0), (DOWN, [0, 0], 0), (DOWN, [0, 1], 6), (DOWN, [1, 0], 0)]
    assert browse(scan, "layer 0")["total"] == 8
    assert browse(scan, "output head", start=1)["hits"][0]["score"] == -2
    assert browse(scan, "weather")["total"] == 0
    assert browse(scan, start=10)["hits"] == []
    assert browse(scan, f"{ALIAS}[1, 0]")["hits"] == search(scan, f"{ALIAS}[1, 0]")
    with pytest.raises(ValueError):
        browse(scan, start=-1)
