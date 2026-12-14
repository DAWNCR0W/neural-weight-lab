"""Exercise Atlas scanning, readback, and streaming export through the CLI."""
import hashlib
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


def test_atlas_cli_resume_query_and_export(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    model = create_demo(tmp_path / "tiny-demo")
    source = model / "model.safetensors"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    base = ["nwl", "atlas", str(model), "--workspace", str(tmp_path / "atlas-work")]
    presets = json.loads(_invoke(monkeypatch, capsys, base, "--presets"))["presets"]
    assert any(plan["examples"] for plan in presets)

    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "name": "Demo arithmetic",
        "examples": [
            {"prompt": "1 + 1 = ", "target": "2", "group": "addition"},
            {"prompt": "3 + 3 = ", "target": "6", "group": "addition"},
        ],
    }), encoding="utf-8")
    initial = json.loads(_invoke(monkeypatch, capsys, base, "--plan", plan, "--examples", 1))
    assert initial["completed"] == [1]
    scan = initial["id"]
    listings = json.loads(_invoke(monkeypatch, capsys, base, "--list"))["scans"]
    assert [item["id"] for item in listings] == [scan]
    resumed = json.loads(_invoke(monkeypatch, capsys, base, "--resume", scan))
    assert resumed["id"] == scan
    assert resumed["completed"] == [0, 1]

    metadata = json.loads(_invoke(monkeypatch, capsys, base, "--scan", scan))
    head = next(tensor for tensor in metadata["tensors"] if tensor["tensor"] == "head.weight")
    found = json.loads(_invoke(monkeypatch, capsys, base, "--scan", scan, "--search", "addition", "--limit", 2))
    assert 0 < len(found["hits"]) <= 2
    matrix = json.loads(_invoke(monkeypatch, capsys, base, "--scan", scan, "--matrix"))["matrix"]
    assert any(cell["group"] == "addition" for cell in matrix)
    profile = json.loads(_invoke(monkeypatch, capsys, base, "--scan", scan, "--coordinate", "head.weight[5,1]", "--example", 0))
    assert profile["indices"] == [5, 1]
    score = next(effect["score"] for effect in profile["effects"] if effect["example_index"] == 0)

    flat = 5 * head["shape"][1] + 1
    scope_start = head["offset"] + flat
    output = tmp_path / "scores" / "coordinate.npy"
    export = ["--scan", scan, "--export", "--example", 0, "--start", scope_start, "--count", 1, "--output", output]
    assert _invoke(monkeypatch, capsys, base, *export) == str(output.resolve())
    assert np.load(output).tolist() == [score]
    original = output.read_bytes()
    with pytest.raises(SystemExit) as repeated:
        _invoke(monkeypatch, capsys, base, *export)
    assert repeated.value.code == 2
    assert "output already exists" in capsys.readouterr().err
    assert output.read_bytes() == original

    tensor_export = tmp_path / "tensor.npy"
    _invoke(monkeypatch, capsys, base, "--scan", scan, "--export", "--example", 0, "--tensor", "head.weight",
            "--output", tensor_export)
    tensor_scores = np.load(tensor_export)
    assert tensor_scores.shape == (head["count"],)
    assert tensor_scores[flat] == score
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("args, message", [
    (["--search", "addition"], "require --scan"),
    (["--scan", "query", "--export", "--example", "0"], "requires --example and a new .npy"),
    (["--scan", "query", "--limit", "4"], "require --search"),
    (["--list", "--examples", "0"], "requires --plan, --preset or --resume"),
])
def test_atlas_cli_rejects_invalid_option_combinations(monkeypatch, capsys, args, message):
    with pytest.raises(SystemExit) as rejected:
        _invoke(monkeypatch, capsys, ["nwl", "atlas", "unopened.safetensors"], *args)
    assert rejected.value.code == 2
    assert message in capsys.readouterr().err
