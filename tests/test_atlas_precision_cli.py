"""Exercise precise Atlas options and saved evidence through the CLI."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from neural_weight_lab.cli import main
from neural_weight_lab.runtime import create_demo


def _invoke(monkeypatch, capsys, base, *args):
    monkeypatch.setattr(sys, "argv", [*base, *map(str, args)])
    main()
    return capsys.readouterr().out.strip()


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_hybrid_atlas_resume_search_validate_and_export(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "native")
    checkpoint = create_demo(tmp_path / "tiny-demo")
    base = ["nwl", "atlas", str(checkpoint), "--workspace", str(tmp_path / "work")]

    def atlas(*args):
        return json.loads(_invoke(monkeypatch, capsys, base, *args))

    plan = _write_json(tmp_path / "plan.json", {
        "name": "Precision example",
        "examples": [
            {"prompt": "1 + 1 = ", "target": "2", "group": "addition"},
            {"prompt": "Hello", "target": "!", "group": "greetings"},
        ],
    })
    initial = atlas("--plan", plan, "--method", "hybrid", "--precision", "reference", "--storage-dtype", "fp32",
                    "--examples", 0)
    assert initial["completed"] == [0]
    assert initial["mode"] == "hybrid"
    assert initial["execution"]["execution_precision"] == "reference"
    assert initial["bytes_per_example"] == initial["coordinates"] * 4
    assert atlas("--resume", initial["id"])["completed"] == [0, 1]
    scan = ["--scan", initial["id"]]

    roles_json = _write_json(tmp_path / "roles.json", {"targets": ["addition"], "min_examples": 1, "limit": 2})
    search = atlas(*scan, "--roles", roles_json)["hits"]
    assert 0 < len(search) <= 2
    assert all("score" in row and "indices" in row for row in search)

    coordinate = {"tensor": "head.weight", "indices": [5, 1]}
    validate_json = _write_json(tmp_path / "validate.json", {
        "coordinates": [coordinate], "example_indices": [0], "fractions": [0.1, 1.0],
    })
    validation = atlas(*scan, "--validate", validate_json)
    assert [(weight["tensor"], weight["indices"]) for weight in validation["weights"]] == [
        ("head.weight", [5, 1])
    ]
    assert len(validation["weights"][0]["curves"][0]["points"]) >= 2
    assert atlas(*scan, "--validation", validation["id"])["id"] == validation["id"]
    listed = atlas(*scan, "--validations", "--weight", "head.weight[5,1]", "--group", "addition")
    assert any(hit["id"] == validation["id"] for hit in listed["hits"])
    assert not atlas(*scan, "--validations", "all", "--weight", "head.weight[5,2]")["hits"]

    details = atlas(*scan)
    head = next(row for row in details["tensors"] if row["tensor"] == "head.weight")
    index = 5 * head["shape"][1] + 1
    path = tmp_path / "scores.npy"
    _invoke(monkeypatch, capsys, base, *scan, "--export", "--tensor", "head.weight", "--example", 0,
            "--start", index, "--count", 1, "--output", path)
    profile = atlas(*scan, "--coordinate", "head.weight[5,1]", "--example", 0)
    effect = next(effect for effect in profile["effects"] if effect["example_index"] == 0)
    assert np.load(path).tolist() == [effect["score"]]


@pytest.mark.parametrize(("arguments", "message"), [
    (["--roles", "role.json"], "require --scan"),
    (["--validate", "dose.json"], "require --scan"),
    (["--validations"], "require --scan"),
    (["--validation", "run"], "require --scan"),
    (["--resume", "old", "--method", "hybrid"], "require --plan or --preset"),
    (["--scan", "old", "--min-fraction", "0.4"], "require --validations"),
    (["--scan", "old", "--validations", "--min-fraction", "1.01"], "--min-fraction must be between 0 and 1"),
    (["--scan", "old", "--validations", "--min-delta", "nan"], "use a finite nonnegative number"),
])
def test_precision_options_reject_invalid_combinations(monkeypatch, capsys, arguments, message):
    with pytest.raises(SystemExit) as rejected:
        _invoke(monkeypatch, capsys, ["nwl", "atlas", "unopened.safetensors"], *arguments)
    assert rejected.value.code == 2
    assert message in capsys.readouterr().err
