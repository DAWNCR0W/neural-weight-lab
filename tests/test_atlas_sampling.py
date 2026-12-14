from contextlib import nullcontext

import numpy as np
import pytest

from neural_weight_lab.atlas_sampling import sample_coordinates
from neural_weight_lab.atlas_scores import ScoreReader, ScoreWriter


ATTN = "model.layers.0.self_attn.q_proj.weight"
MLP = "model.layers.1.mlp.down_proj.weight"
EMBED = "model.embed_tokens.weight"
UNUSED = "model.layers.2.mlp.gate_proj.weight"


class _FixtureAtlas:
    completed = [0, 1]
    tensors = [
        {"tensor": ATTN, "count": 4, "shape": [2, 2], "offset": 0, "aliases": []},
        {"tensor": MLP, "count": 4, "shape": [4], "offset": 4, "aliases": []},
        {"tensor": EMBED, "count": 2, "shape": [2], "offset": 8, "aliases": ["lm_head.weight"]},
        {"tensor": UNUSED, "count": 1, "shape": [], "offset": 10, "aliases": []},
    ]

    def __init__(self, path):
        self.paths = [path / f"{i}.scores" for i in self.completed]
        self.summaries = []
        self.values = [
            [[0, 1e-6, 1e-3, -0.1], [0, 1e-6, -1e-3, 0.1], [0, 1e-3], None],
            [[1e-6, 0, 1e-3, 0], None, [0, 1e-3], None],
        ]
        for filename, values in zip(self.paths, self.values):
            with ScoreWriter(filename, self.tensors) as writer:
                unused = []
                for layout, scores in zip(self.tensors, values):
                    tensor = layout["tensor"]
                    if scores is None:
                        unused.append(tensor)
                    else:
                        writer.emit(tensor, 0, np.asarray(scores, dtype=np.float32))
                self.summaries.append(writer.finish(unused))

    def summary(self, index):
        return self.summaries[index]

    def reader(self, index):
        return ScoreReader(self.paths[index], self.tensors)


def test_reproducible_sample_covers_families_layers_and_sizes(tmp_path):
    atlas = _FixtureAtlas(tmp_path)
    first = sample_coordinates(atlas, [0, 1], 6, 42)
    assert first == sample_coordinates(atlas, [1, 0], 6, 42)
    assert {row["stratum"]["magnitude"] for row in first} == {"zero", "small", "medium", "large"}
    assert {row["stratum"]["family"] for row in first} == {"attention", "feedforward", "embedding"}
    assert {row["stratum"]["layer"] for row in first} == {None, 0, 1}
    assert all(row["observed_examples"] == (1 if row["tensor"] == MLP else 2) for row in first)
    assert all(row["candidate_source"] == "uniform" for row in first)
    assert len({(row["tensor"], tuple(row["indices"])) for row in first}) == 6
    assert len(sample_coordinates(atlas, [0, 1], 16, 9)) == 10


class _LargeAtlas:
    completed = [0]
    tensors = [
        {"tensor": f"model.layers.{i}.mlp.down_proj.weight", "count": 1, "shape": [1]}
        for i in range(50)
    ] + [{"tensor": EMBED, "count": 1_600_000_000, "shape": [1_600_000_000]}]

    def __init__(self):
        self.reads = 0

    def summary(self, _index):
        return [{"tensor": row["tensor"], "unused": False, "negative": [],
                 "positive": [[1_599_999_999, 0.5]] if row["tensor"] == EMBED else []}
                for row in self.tensors]

    def reader(self, _index):
        return nullcontext(self)

    def value(self, tensor, indices):
        self.reads += 1
        if tensor == EMBED and indices == [1_599_999_999]:
            return 0.5
        return 1e-6 if indices[0] % 2 else 0


def test_sparse_signal_uses_ranked_candidates_and_bounded_reads():
    atlas = _LargeAtlas()
    result = sample_coordinates(atlas, [0], 128, 7)
    assert len(result) == 128
    assert 1024 <= atlas.reads <= 1280
    assert {row["candidate_source"] for row in result} == {"uniform", "ranking"}
    hit = next(row for row in result if row["candidate_source"] == "ranking")
    assert hit["indices"] == [1_599_999_999]
    assert hit["peak_abs_score"] == 0.5
    assert hit["stratum"] == {"layer": None, "family": "embedding", "magnitude": "large"}


@pytest.mark.parametrize(("indices", "count", "seed", "match"), [
    ([], 8, 0, "completed examples"), ([0, 0], 8, 0, "completed examples"),
    ([1], 8, 0, "completed examples"), ([True], 8, 0, "completed examples"),
    ([0], 0, 0, "sample size"), ([0], 129, 0, "sample size"),
    ([0], 8, True, "seed"),
])
def test_rejects_invalid_sample_requests(indices, count, seed, match):
    with pytest.raises(ValueError, match=match):
        sample_coordinates(_LargeAtlas(), indices, count, seed)


def test_cancellation_stops_during_coordinate_reads():
    atlas = _LargeAtlas()

    class Cancelled(Exception):
        pass

    def cancel():
        if atlas.reads == 5:
            raise Cancelled()

    with pytest.raises(Cancelled):
        sample_coordinates(atlas, [0], 8, 42, cancel)
    assert atlas.reads == 5
