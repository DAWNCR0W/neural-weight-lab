"""Run, resume, search, and transfer exact evidence through the public CLI."""
from __future__ import annotations

import json
import sys

import pytest

from neural_weight_lab.cli import main
from neural_weight_lab.runtime import create_demo


def _invoke(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["nwl", "exact", *map(str, args)])
    main()
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def demo(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "name": "Exact evidence test",
        "examples": [
            {"prompt": "hello", "target": " world", "group": "greeting"},
            {"prompt": "1 + 1 =", "target": " 2", "group": "arithmetic"},
        ],
    }), encoding="utf-8")
    return create_demo(tmp_path / "demo"), plan


def test_exact_resume_search_and_profile(demo, tmp_path, monkeypatch, capsys):
    model, plan = demo

    def exact(*args):
        return _invoke(monkeypatch, capsys, model, "--workspace", tmp_path / "work", *args)

    initial = exact("--plan", plan, "--tensor", "head.weight", "--start", "0", "--stop", "4",
                    "--examples", 0, "--max-cases", 2, "--verify-every", 1)
    scan_id = initial["id"]
    assert initial["completed"] == 2
    assert initial["counts"]["head"] == 2
    assert initial["checked"] == 2
    assert not initial["complete"]
    profile = exact("--scan", scan_id, "--coordinate", "head.weight[0,0]")
    assert profile["observations"][0]["source"] == "head"
    assert profile["observations"][0]["direct"] is not None
    assert profile["observations"][1]["source"] == "pending"
    assert profile["observations"][1]["delta"] is None

    unused_control = exact("--scan", scan_id, "--search", "--target", "greeting", "--preserve", "arithmetic", 1)
    assert unused_control["searched"] == 0
    assert unused_control["hits"] == []

    resumed = exact("--resume", scan_id, "--tensor", "head.weight", "--start", 0, "--stop", 4)
    assert resumed["completed"] == 8
    assert resumed["added"] == 6
    assert not resumed["complete"]
    assert resumed["checked"] == 8
    assert exact("--list")["scans"][0]["id"] == scan_id

    filtered = exact("--scan", scan_id, "--coordinate", "head.weight[0,0]", "--examples", 1)
    assert [point["example_index"] for point in filtered["observations"]] == [1]
    search = exact("--scan", scan_id, "--search", "--source", "checked", "--target", "greeting",
                   "--preserve", "arithmetic", 1, "--limit", 2)
    assert search["searched"] == 4
    assert len(search["hits"]) == 2
    assert all(hit["checked"] >= 1 for hit in search["hits"])

    roles_path = tmp_path / "roles.json"
    roles_path.write_text(json.dumps({"targets": ["greeting"], "example_indices": [0]}), encoding="utf-8")
    roles = exact("--scan", scan_id, "--roles", roles_path, "--layer", "other")
    assert roles["searched"] == 4


def test_exact_split_export_and_merge(demo, tmp_path, monkeypatch, capsys):
    model, plan = demo

    def exact(workspace, *args):
        return _invoke(monkeypatch, capsys, model, "--workspace", workspace, *args)

    first = tmp_path / "worker-0"
    second = tmp_path / "worker-1"
    portable = tmp_path / "worker-1-export"
    options = ("--plan", plan, "--strategy", "full", "--worker-count", 2, "--tensor", "head.weight",
               "--start", 0, "--stop", 8, "--examples", 0)
    one = exact(first, *options, "--worker-index", 0)
    two = exact(second, *options, "--worker-index", 1)
    scan_id = one["id"]
    assert two["id"] == scan_id
    assert one["counts"]["full"] == two["counts"]["full"] == 4

    exported = exact(second, "--scan", scan_id, "--export-shard", portable)
    assert exported["workspace"] == str(portable)
    copied = portable / "exact" / scan_id
    assert {path.name for path in copied.iterdir()} == {"manifest.json", "evidence.sqlite3"}

    merged = exact(first, "--scan", scan_id, "--merge-from", portable)
    assert merged["added"] == 4
    assert merged["completed"] == 8
    assert exact(first, "--scan", scan_id, "--merge-from", portable)["added"] == 0
    assert exact(first, "--scan", scan_id)["counts"]["full"] == 8


def test_exact_reuses_legacy_atlas_examples_for_priority_weight(demo, tmp_path, monkeypatch, capsys):
    model, plan = demo
    workspace = tmp_path / "work"
    monkeypatch.setattr(sys, "argv", ["nwl", "atlas", str(model), "--workspace", str(workspace),
                                      "--plan", str(plan), "--examples", "0"])
    main()
    legacy = json.loads(capsys.readouterr().out)
    current = _invoke(monkeypatch, capsys, model, "--workspace", workspace, "--from-atlas", legacy["id"],
                      "--priority", "head.weight[0,0]", "--only-priority", "--examples", 1)
    assert current["id"] != legacy["id"]
    assert current["examples"] == legacy["examples"]
    assert current["completed"] == 1
    profile = _invoke(monkeypatch, capsys, model, "--workspace", workspace, "--scan", current["id"],
                      "--coordinate", "head.weight[0,0]")
    assert [point["source"] for point in profile["observations"]] == ["pending", "head"]


def test_exact_adds_full_cross_checks_to_existing_priority_cases(demo, tmp_path, monkeypatch, capsys):
    model, plan = demo

    def exact(*args):
        return _invoke(monkeypatch, capsys, model, "--workspace", tmp_path / "work", *args)

    coordinate = "head.weight[0,0]"
    priority = ["--priority", coordinate, "--only-priority"]
    initial = exact("--plan", plan, *priority, "--examples", 0)
    scan_id = initial["id"]
    assert initial["completed"] == 1
    assert initial["checked"] == 0

    previous = exact("--scan", scan_id, "--coordinate", coordinate)["observations"][0]
    confirmed = exact("--resume", scan_id, *priority, "--verify-priority")
    assert confirmed["completed"] == 2
    assert confirmed["checked"] == 2
    assert confirmed["checked_now"] == 2
    points = exact("--scan", scan_id, "--coordinate", coordinate)["observations"]
    assert points[0]["delta"] == previous["delta"]
    assert all(point["source"] == "head" and point["direct"] is not None for point in points)

    repeated = exact("--resume", scan_id, *priority, "--verify-priority")
    assert repeated["added"] == 0
    assert repeated["checked"] == confirmed["checked"]
    assert repeated["checked_now"] == 0


@pytest.mark.parametrize(("arguments", "message"), [
    (["--search"], "require --scan"),
    (["--scan", "old", "--examples", "0"], "--examples requires"),
    (["--scan", "old", "--source", "checked"], "require --search or --roles"),
    (["--resume", "old", "--batch-size", "3"], "require --plan, --preset, or --from-atlas"),
    (["--list", "--worker-index", "0"], "require --plan, --preset, --from-atlas, or --resume"),
    (["--scan", "old", "--roles", "query.json", "--epsilon", "nan"], "use a finite nonnegative number"),
])
def test_invalid_exact_arguments_are_rejected_before_opening_weights(monkeypatch, capsys, arguments, message):
    with pytest.raises(SystemExit) as stopped:
        _invoke(monkeypatch, capsys, "unopened.safetensors", *arguments)
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err
