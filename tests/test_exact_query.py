from types import SimpleNamespace

import numpy as np
import pytest

from neural_weight_lab.exact_query import ExactSearch, profile_exact, search_exact
from neural_weight_lab.exact_store import ExactStore


SCAN_ID = "d" * 32
UP = "model.layers.0.mlp.up_proj.weight"
HEAD = "model.embed_tokens.weight"
POLITE = "Korean politeness"
ADDITION = "Addition"


def _plan(tensors, examples):
    return {"coordinates": sum(tensor["count"] for tensor in tensors), "tensors": tensors, "examples": examples}


@pytest.fixture
def scan(tmp_path):
    tensors = [
        {"tensor": UP, "shape": [2, 4], "count": 8, "offset": 0, "aliases": []},
        {"tensor": HEAD, "shape": [2, 1], "count": 2, "offset": 8, "aliases": ["lm_head.weight"]},
    ]
    examples = [
        {"prompt": "Please greet politely", "target": "Good evening", "group": POLITE},
        {"prompt": "Thank the guest formally", "target": "Thank you", "group": POLITE},
        {"prompt": "1+2=", "target": "3", "group": ADDITION},
        {"prompt": "2+2=", "target": "4", "group": ADDITION},
    ]
    plan = _plan(tensors, examples)
    with ExactStore(tmp_path, plan) as store:
        def publish(example, start, values, source, *, tensor=UP, checks=None):
            store.publish(example, tensor, start, np.array(values, dtype=np.float64), source, checks=checks)

        publish(0, 0, [0.7, 1.5], "tail", checks=[{"offset": 0, "direct": -0.3}])
        publish(1, 0, [0.8, 2.1], "replay")
        publish(0, 2, [-0.6], "batch")
        publish(1, 2, [-0.8], "full")
        publish(0, 3, [0.0], "zero")
        publish(1, 3, [0.0], "full")
        publish(2, 0, [0.002, 0.003, 0.0, 0.0], "full")
        publish(3, 0, [0.006], "full")
        publish(3, 2, [0.0, 0.0], "replay")
        publish(0, 1, [-2.0], "head", tensor=HEAD)
        yield SimpleNamespace(id=SCAN_ID, store=store, plan=plan, tensors=tensors, examples=examples)


def _search(scan, **kwargs):
    return search_exact(scan, ExactSearch(scan_id=SCAN_ID, **kwargs))


def test_role_search_coverage_and_required_controls(scan):
    result = _search(scan, targets=[POLITE], preserve={ADDITION: 0.01}, min_examples=2)
    assert result["searched"] == 3
    assert result["total"] == 10
    assert result["matched"] == 2
    assert [hit["indices"] for hit in result["hits"]] == [[0, 0], [0, 2]]
    first = result["hits"][0]
    assert first["score"] == 0.8
    assert first["source"] == "replay"
    assert first["example_index"] == 1
    assert first["checked"] == 1
    assert first["observed"] == 4
    assert first["groups"][0]["score_sources"] == {"tail": 1, "replay": 1}
    assert first["groups"][1]["peak_abs"] == 0.006

    subset = _search(scan, targets=[POLITE], preserve={ADDITION: 0.01}, min_examples=2, example_indices=[0, 1, 2])
    assert subset["hits"][0]["indices"] == [0, 1]
    assert subset["hits"][0]["groups"][1]["scheduled"] == 1


def test_natural_korean_query_direction_and_positive_negative_filters(scan):
    query = "\ud55c\uad6d\uc5b4 \uc874\ub313\ub9d0 \uc0dd\uc131\uc5d0 \uc601\ud5a5\uc744 \uc8fc\uba74\uc11c \ub367\uc148\uc5d0\ub294 \uc601\ud5a5\uc774 \uc801\uc740 \uac00\uc911\uce58 \ucc3e\uc544\uc918"
    result = _search(scan, query=query, min_examples=2, direction="negative")
    assert result["targets"] == [POLITE]
    assert result["preserve"] == {ADDITION: 0.01}
    assert [hit["indices"] for hit in result["hits"]] == [[0, 2]]
    assert result["hits"][0]["score"] == -0.8
    assert result["hits"][0]["groups"][0]["stability"] == 1


def test_sources_zero_paired_and_analytic(scan):
    exact_zero = _search(scan, targets=[POLITE], source="zero", min_examples=2)
    assert exact_zero["searched"] == 1
    assert exact_zero["hits"][0]["source"] == "zero"
    assert exact_zero["hits"][0]["score"] == 0
    checked = _search(scan, targets=[POLITE], source="checked", direction="negative")
    assert checked["hits"][0]["score"] == -0.3
    assert checked["hits"][0]["checked"] == 1
    calculated = _search(scan, targets=[POLITE], source="analytic")
    assert calculated["hits"][0]["tensor"] == HEAD
    assert calculated["hits"][0]["source"] == "head"
    assert calculated["hits"][1]["source"] == "tail"
    observed = _search(scan, targets=[POLITE], source="measured", min_examples=2)
    assert observed["searched"] == 1
    assert observed["hits"][0]["source"] == "full"


def test_alias_coordinates_threshold_and_unmeasured_profile(scan):
    selected = _search(scan, query="lm_head.weight[1,0]")
    assert selected["hits"][0]["tensor"] == HEAD
    assert selected["total"] == 1
    assert selected["searched"] == 1
    result = profile_exact(scan, "lm_head.weight", [1, 0], epsilon=2)
    assert result["tensor"] == HEAD
    assert result["observations"][0] == {
        "example_index": 0, "source": "head", "delta": -2, "direct": None, "error": None, "direction": "neutral",
    }
    assert result["observations"][1] == {
        "example_index": 1, "source": "pending", "delta": None, "direct": None, "error": None, "direction": "pending",
    }
    paired = profile_exact(scan, UP, [0, 0])
    assert paired["observations"][0]["error"] == pytest.approx(1)
    with pytest.raises(ValueError, match="outside"):
        profile_exact(scan, UP, [0, 4])
    with pytest.raises(ValueError, match="Example index"):
        _search(scan, example_indices=[127])


def test_sparse_search_visits_published_ranges_only(tmp_path, monkeypatch):
    size = 2_000_000_000
    tensors = [{"tensor": UP, "shape": [size], "count": size, "aliases": [], "offset": 0}]
    examples = [{"group": POLITE, "prompt": "", "target": "Hello"}] * 2
    plan = _plan(tensors, examples)
    with ExactStore(tmp_path, plan) as store:
        scan = SimpleNamespace(id=SCAN_ID, store=store, plan=plan, tensors=tensors, examples=examples)
        store.publish(0, UP, 0, np.array([0.2, 0.3]), "full")
        store.publish(0, UP, size - 10, np.array([-0.8, 0.2]), "full")
        store.publish(1, UP, size - 11, np.array([-0.9, 0.2]), "full")
        original = store.read
        ranges = []

        def read(example, tensor, start, stop):
            ranges.append((start, stop))
            return original(example, tensor, start, stop)

        monkeypatch.setattr(store, "read", read)
        result = _search(scan, targets=[POLITE], min_examples=2)
        assert result["total"] == size
        assert result["searched"] == 1
        assert result["hits"][0]["indices"] == [size - 10]
        assert set(ranges) == {(size - 10, size - 9)}


def test_sparse_validation_search_uses_only_paired_ranges(tmp_path, monkeypatch):
    size = 1_000_000
    tensors = [{"tensor": UP, "shape": [size], "count": size, "aliases": [], "offset": 0}]
    examples = [{"group": POLITE, "prompt": "", "target": "Hello"}]
    plan = _plan(tensors, examples)
    with ExactStore(tmp_path, plan) as store:
        scan = SimpleNamespace(id=SCAN_ID, store=store, plan=plan, tensors=tensors, examples=examples)
        store.publish(0, UP, 0, np.full(size, 0.3), "tail",
                      checks=[{"offset": 1234, "direct": 0.4}, {"offset": size - 1, "direct": -0.5}])
        original = store.read

        def read(example, tensor, start, stop):
            assert stop == start + 1
            return original(example, tensor, start, stop)

        monkeypatch.setattr(store, "read", read)
        result = _search(scan, targets=[POLITE], source="checked")
        assert result["total"] == size
        assert result["searched"] == 2
        assert [hit["indices"] for hit in result["hits"]] == [[size - 1], [1234]]
        assert result["hits"][0]["source"] == "full"


def test_prefer_independent_value_and_find_disagreements(scan):
    request = dict(targets=[POLITE], query=UP + "[0,0]")
    rows = _search(scan, source="preferred", **request)["hits"]
    assert len(rows) == 1
    assert rows[0]["groups"][0]["mean"] == pytest.approx(0.25)
    assert rows[0]["groups"][0]["stability"] == 0.5
    assert _search(scan, source="preferred", min_stability=1.0, **request)["hits"] == []
    assert _search(scan, source="any", min_stability=1.0, **request)["hits"]
    paired, = _search(scan, source="opposite")["hits"]
    assert paired["score"] == -0.3 and paired["source"] == "full"
    assert _search(scan, source="opposite", epsilon=0.3)["hits"] == []
    assert _search(scan, source="opposite", min_examples=2, **request)["hits"] == []
    # An agreeing paired control must still count towards preserved evidence.
    for i, value in [(2, 0.002), (3, 0.006)]:
        scan.store.publish(i, UP, 0, np.array([value]), "full", checks=[{"offset": 0, "direct": value}])
    assert _search(scan, source="opposite", targets=[POLITE], preserve={ADDITION: 0.01})["hits"]
    assert _search(scan, source="opposite", targets=[POLITE], preserve={ADDITION: 0.001})["hits"] == []
    assert len(_search(scan, source="opposite")["hits"]) == 1
