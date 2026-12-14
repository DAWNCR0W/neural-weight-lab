"""Search saved measurements without loading checkpoints or other reports."""

import json
from types import SimpleNamespace

import pytest

from neural_weight_lab import influence_history as history
from neural_weight_lab.app import Lab


@pytest.fixture
def lab(tmp_path):
    instance = Lab(tmp_path / "models", tmp_path / "work")
    instance.session_id = "fresh-session"
    instance.workspace = SimpleNamespace(revision=4)
    try:
        yield instance
    finally:
        instance.jobs.close()


def weight(tensor, indices, peak, *, text="", group="Politeness", flips=1):
    return {"tensor": tensor, "indices": indices, "profile": {
        "summary": text, "peak_tv": peak, "top_changes": flips, "groups": [{"group": group}],
    }}


def save(lab, identifier, weights, *, session=None, revision=4, checkpoint="team/model",
         kind="influence", schema="nwl-influence-map-v1"):
    record_id = f"{identifier:032x}"
    stamp = f"2026-12-14T00:00:00.{identifier:06d}+00:00"
    path = lab.journal_dir / f"{stamp.replace(':', '-')}_{record_id}.json"
    path.write_text(json.dumps({
        "id": record_id,
        "kind": kind,
        "checkpoint": checkpoint,
        "created_at": stamp,
        "session_id": session or lab.session_id,
        "model_revision": revision,
        "result": {
            "schema": schema,
            "weights": weights,
            "examples": [
                {"prompt": "Please greet the director.", "target": "Good morning.",
                 "group": "Greetings", "split": "holdout"},
            ],
        },
    }), encoding="utf-8")
    return record_id, path


def test_terms_match_across_fields_and_exact_coordinates_outrank_generic_text(lab, monkeypatch):
    rid, _ = save(lab, 1, [
        weight("output.weight", [5, 1], 0.1, text="Suppresses an expected token"),
        weight("mlp.weight", [1, 2], 0.9, text="Compare with output.weight[5,1]"),
        weight("layer.bias", [7], 0.4, group="Neutral"),
    ])
    save(lab, 2, [weight("ignored.weight", [5, 1], 1)], kind="sensitivity")

    def prohibit_bulk_report_load():
        pytest.fail("Search must use individual journal records")

    monkeypatch.setattr(lab, "experiments", prohibit_bulk_report_load)
    result = history.search_history(lab, "TEAM/MODEL director GooD POLITENESS")
    assert result["schema"] == "nwl-influence-history-v1"
    assert result["total_matches"] == 2
    assert result["eligible_records"] == result["scanned_records"] == 1
    assert [hit["coordinate_index"] for hit in result["hits"]] == [1, 0]
    assert history.search_history(lab, "director unavailable")["hits"] == []

    # Exact coordinates can be entered in either spelling.
    exact = history.search_history(lab, "OUTPUT.weight[5, 1]", limit=1)
    assert exact["hits"] == [{
        "id": rid, "created_at": "2026-12-14T00:00:00.000001+00:00", "checkpoint": "team/model",
        "session_id": "fresh-session", "model_revision": 4, "tensor": "output.weight",
        "coordinate_index": 0, "indices": [5, 1], "summary": "Suppresses an expected token",
        "groups": ["Politeness"], "peak_tv": 0.1, "top_changes": 1, "current": True,
    }]
    assert exact["total_matches"] == 2
    assert exact["truncated"] is True
    assert exact["truncation_reasons"] == ["result_limit"]


def test_only_an_exact_session_and_revision_matches_current(lab):
    save(lab, 1, [weight("current", [0], 0.1)])
    save(lab, 2, [weight("old_edit", [0], 0.5)], revision=3)
    save(lab, 3, [weight("other_session", [0], 0.7)], session="old-session")
    report = history.search_history(lab)
    assert [(hit["tensor"], hit["current"]) for hit in report["hits"]] == [
        ("other_session", False), ("old_edit", False), ("current", True),
    ]
    assert [hit["tensor"] for hit in history.search_history(lab, current_only=True)["hits"]] == ["current"]
    lab.workspace = None
    assert not history.search_history(lab, current_only=True)["hits"]
    assert not any(hit["current"] for hit in history.search_history(lab)["hits"])


def test_malformed_records_and_coordinates_are_bounded_and_json_serializable(lab):
    save(lab, 1, [weight("layer.nan", [0], float("nan"), flips=True), {"tensor": "bad", "indices": [False]}])
    save(lab, 2, [weight("foreign", [0], 1)], schema="other")
    rid, _ = save(lab, 3, [weight("lost", [0], 1)])
    summaries = lab.experiment_summaries()
    lab.experiment_file(rid).unlink()
    lab.experiment_summaries = lambda: summaries
    result = history.search_history(lab)
    assert result["scanned_records"] == 1 and result["skipped_records"] == 2
    assert len(result["hits"]) == 1 and result["hits"][0]["peak_tv"] is None
    assert result["hits"][0]["top_changes"] is None
    json.dumps(result, allow_nan=False)


def test_history_scan_reports_record_and_byte_truncation(lab, monkeypatch):
    _, oldest = save(lab, 1, [weight("old", [0], 0.9)])
    _, middle = save(lab, 2, [weight("middle", [0], 0.2)])
    _, newest = save(lab, 3, [weight("new", [0], 0.1)])
    monkeypatch.setattr(history, "MAX_HISTORY_RECORDS", 2)
    monkeypatch.setattr(history, "MAX_HISTORY_BYTES", newest.stat().st_size + middle.stat().st_size - 1)
    result = history.search_history(lab)
    assert [hit["tensor"] for hit in result["hits"]] == ["new"]
    assert result["scanned_records"] == 1 and result["eligible_records"] == 3
    assert result["truncated"] is True
    assert result["truncation_reasons"] == ["byte_limit", "record_limit"]
    assert oldest.is_file()


@pytest.mark.parametrize("args", [{"query": "x" * 257}, {"limit": 0}, {"limit": True}, {"current_only": 1}])
def test_search_rejects_invalid_bounds(lab, args):
    with pytest.raises(ValueError):
        history.search_history(lab, **args)


def test_search_indexes_individual_edited_tokens_and_connections(lab):
    direct = {**weight("embed.weight", [3, 1], 0.8), "connection": {"token": "  Kyoto"}}
    shifted = {**weight("proj.weight", [2, 1], 0.3),
               "minus": {"observations": [{"token_changes": [{"text": " Tokyo", "delta": -0.1}]}]}}
    save(lab, 2, [direct, shifted])
    assert [x["coordinate_index"] for x in history.search_history(lab, "Kyoto")["hits"]] == [0]
    assert [x["coordinate_index"] for x in history.search_history(lab, "TOKYO Team/model")["hits"]] == [1]
