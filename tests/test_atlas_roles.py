import math

import numpy as np
import pytest

from neural_weight_lab import atlas_roles
from neural_weight_lab.atlas_roles import RoleSearch, roles
from neural_weight_lab.atlas_scores import ScoreReader, ScoreWriter


UP = "model.layers.0.mlp.up_proj.weight"
DOWN = "model.layers.0.mlp.down_proj.weight"
EMBED = "model.embed_tokens.weight"
ALIAS = "lm_head.weight"


@pytest.fixture
def scan(tmp_path):
    class Scan:
        plan = {"method": "First-order zeroing delta"}
        tensors = [
            {"tensor": UP, "shape": [2, 2], "count": 4, "offset": 0, "aliases": []},
            {"tensor": DOWN, "shape": [2, 2], "count": 4, "offset": 4, "aliases": []},
            {"tensor": EMBED, "shape": [2, 1], "count": 2, "offset": 8, "aliases": [ALIAS]},
        ]
        examples = [
            {"prompt": "\uc0c1\uc0ac\uc5d0\uac8c \uc778\uc0ac\ud558\uc138\uc694", "target": "\uc548\ub155\ud558\uc138\uc694", "group": "Korean politeness"},
            {"prompt": "\uace0\uac1d\uc5d0\uac8c \uc0ac\uacfc\ud558\uc138\uc694", "target": "\uc8c4\uc1a1\ud569\ub2c8\ub2e4", "group": "Korean politeness"},
            {"prompt": "1 + 2 =", "target": " 3", "group": "Addition"},
            {"prompt": "They", "target": " are", "group": "English grammar"},
            {"prompt": "Water freezes", "target": " at zero degrees", "group": "Science facts"},
            {"prompt": "The sky", "target": " is blue", "group": "Science facts"},
        ]
        completed = [3, 0, 4, 1, 2]
        paths = []
        summaries = []

        def reader(self, index):
            return ScoreReader(self.paths[index], self.tensors)

        def summary(self, index):
            return self.summaries[index]

    scan = Scan()
    for i, arrays in enumerate((
        ([2, 4, 0, -2], [9, -4, 2, 2], [4, 1]),
        ([2, -6, 0, -2], [1, -4, 2, 2], [1, 1]),
        ([0, 1, 0, 0], [0, -6, 0, 0], None),
        ([0, 0, 0, 0], [1, 0, 0, 0], [0, 0]),
        ([3, -6, 0, -7], [6, -4, 1, 1], [0, 0]),
    )):
        file = tmp_path / f"{i}.bf16"
        with ScoreWriter(file, scan.tensors) as writer:
            for layout, values in zip(scan.tensors, arrays):
                if values is not None:
                    writer.emit(layout["tensor"], 0, np.asarray(values, dtype=np.float32))
            scan.summaries.append(writer.finish([layout["tensor"] for layout, values
                                                 in zip(scan.tensors, arrays) if values is None]))
        scan.paths.append(file)
    return scan


def test_bilingual_role_and_control_search(scan):
    query = "\ud55c\uad6d\uc5b4 \uc874\ub313\ub9d0 \uc0dd\uc131\uc5d0 \uc601\ud5a5\uc744 \uc8fc\uba74\uc11c \uc601\uc5b4\uc640 \uc218\ud559 \uc131\ub2a5\uc5d0\ub294 \uc601\ud5a5\uc774 \uc801\uc740 \uac00\uc911\uce58"
    for text in (query, "politeness while keeping English and math performance unchanged"):
        result = roles(scan, RoleSearch(query=text))
        assert result["targets"] == ["Korean politeness"]
        assert result["preserve"] == {"Addition": 0.01, "English grammar": 0.01}
        assert result["inferred_preserve"] == result["preserve"]
        assert result["total"] == result["scanned"] == 10
        assert result["matched"] == 4
        assert [(r["tensor"], r["indices"], r["rank"]) for r in result["hits"]] == [
            (DOWN, [1, 0], 2.), (DOWN, [1, 1], 2.), (UP, [0, 0], 2.), (UP, [1, 1], 2.),
        ]
        profile = result["hits"][-1]["groups"]
        assert profile[0]["negative"] == 2
        assert profile[0]["mean"] == -2.
        assert profile[0]["stability"] == 1.
        assert profile[1]["control"] and profile[1]["observed"] == 1
        assert profile[1]["peak_abs"] == 0.


def test_infer_direction_only_with_removal_phrase(scan):
    result = roles(scan, RoleSearch(query="\uc81c\uac70\ud558\uba74 \uc218\ud559 \uc815\ub2f5\ub960\uc774 \uc62c\ub77c\uac00\ub294 \uac00\uc911\uce58"))
    assert result["direction"] == "positive"
    assert result["targets"] == ["Addition"]
    assert [r["score"] for r in result["hits"]] == [1.]
    explicit = roles(scan, RoleSearch(query="weights whose removal improves math accuracy", direction="negative"))
    assert explicit["direction"] == "negative"
    assert [r["score"] for r in explicit["hits"]] == [-6.]


def test_exhaustive_rank_uses_weakest_target_and_deterministic_ties(scan, monkeypatch):
    monkeypatch.setattr(atlas_roles, "CHUNK_ELEMENTS", 2)
    request = RoleSearch(targets=["korean politeness", "Science facts"], direction="negative", limit=2)
    result = roles(scan, request)
    assert result["matched"] == 3
    assert [(r["tensor"], r["indices"], r["rank"]) for r in result["hits"]] == [
        (DOWN, [0, 1], 4.), (UP, [1, 1], 2.),
    ]
    the_top_hit = result["hits"][0]
    assert the_top_hit["groups"][1]["completed"] == 1
    assert the_top_hit["groups"][1]["scheduled"] == 2
    assert roles(scan, request.model_copy(update={"min_effect": 3.}))["matched"] == 1
    stable = roles(scan, request.model_copy(update={"min_stability": .75}))
    assert stable["matched"] == 2
    with pytest.raises(ValueError, match="fewer than 2"):
        roles(scan, request.model_copy(update={"min_examples": 2}))


def test_preservation_peak_does_not_cancel_and_missing_evidence_cannot_pass(scan):
    result = roles(scan, RoleSearch(targets=["Addition"], preserve={"Korean politeness": 5.}))
    assert result["matched"] == 1
    assert result["hits"][0]["tensor"] == DOWN
    assert result["hits"][0]["groups"][1]["peak_abs"] == 4.
    assert roles(scan, RoleSearch(targets=["Addition"], preserve={"Korean politeness": 4.}))["matched"] == 1
    below_four = math.nextafter(4., 0.)
    assert roles(scan, RoleSearch(targets=["Addition"], preserve={"Korean politeness": below_four}))["matched"] == 0
    with pytest.raises(ValueError, match="Complete every example"):
        roles(scan, RoleSearch(targets=["Addition"], preserve={"Science facts": 6.}))
    with pytest.raises(ValueError, match="different target and control"):
        roles(scan, RoleSearch(targets=["addition"], preserve={"Addition": 5.}))


def test_lookup_by_alias_and_limit_filters(scan):
    request = RoleSearch(query=f"{ALIAS}[0,0]", targets=["Korean politeness"], layer="other", tensor="lm_head")
    result = roles(scan, request)
    assert result["total"] == result["matched"] == 1
    assert result["hits"][0]["tensor"] == EMBED
    assert result["hits"][0]["rank"] == 2.5
    assert result["hits"][0]["example_index"] == 0
    with pytest.raises(ValueError, match="outside this tensor"):
        roles(scan, RoleSearch(query=f"{ALIAS}[2,0]"))
    with pytest.raises(ValueError, match="outside this scan"):
        roles(scan, RoleSearch(layer="5"))
    for bad in (math.inf, math.nan, -.001):
        with pytest.raises(ValueError):
            RoleSearch(preserve={"Addition": bad})


def test_progress_and_cancellation(scan, monkeypatch):
    monkeypatch.setattr(atlas_roles, "CHUNK_ELEMENTS", 2)
    progress = []

    def check():
        if len(progress) > 1:
            raise InterruptedError("cancelled")

    check.report_progress = progress.append
    with pytest.raises(InterruptedError, match="cancelled"):
        roles(scan, RoleSearch(targets=["Korean politeness"]), check)
    assert [item["completed_tasks"] for item in progress] == [0, 2]
    assert all(item["total_tasks"] == 10 for item in progress)


def test_zero_matches_have_valid_progress_and_keep_zero_search_coverage(scan):
    progress = []

    def check():
        pass

    check.report_progress = progress.append
    result = roles(scan, RoleSearch(query="unavailable behavior"), check)
    assert result["hits"] == []
    assert result["scanned"] == result["total"] == result["matched"] == 0
    assert [status["total_tasks"] for status in progress] == [1, 1]
    assert [status["completed_tasks"] for status in progress] == [0, 1]


def test_top_k_is_stable_across_chunks_and_cutoff_ties(scan, monkeypatch):
    request = RoleSearch(targets=["Korean politeness"], min_stability=.75)
    expected = roles(scan, request)["hits"][:2]
    monkeypatch.setattr(atlas_roles, "CHUNK_ELEMENTS", 3)
    actual = roles(scan, request.model_copy(update={"limit": 2}))["hits"]
    assert actual == expected



def test_signed_rank_opens_an_example_in_the_requested_direction(scan):
    scan.examples = [{**example, "group": "one behavior"} for example in scan.examples]
    # Values at UP[0, 1] are +4, -6, +1. Reuse the first example twice
    # so the mean is positive while the absolute peak is negative.
    scan.completed = [0, 1, 2, 5]
    scan.paths.append(scan.paths[0])
    scan.summaries.append(scan.summaries[0])
    found = roles(scan, RoleSearch(query=UP + "[0,1]", direction="positive"))["hits"][0]
    assert found["score"] == 4
    assert found["example_index"] == 0
