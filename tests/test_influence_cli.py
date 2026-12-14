"""Exercise influence through the public CLI with an offline checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

from neural_weight_lab.cli import main
from neural_weight_lab.runtime import create_demo
from neural_weight_lab.tensors import TensorWorkspace


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("with_patch", [False, True])
def test_influence_cli_measures_and_preserves_source_and_existing_report(tmp_path, monkeypatch, capsys, with_patch):
    pytest.importorskip("torch")
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    model = create_demo(tmp_path / "tiny-demo")
    source = model / "model.safetensors"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    output = tmp_path / "reports" / "influence.json"
    plan = EXAMPLES / "influence-manual-demo.json"
    command = [
        "nwl", "influence", str(model), "--plan", str(plan), "--output", str(output),
        "--execution-dtype", "native",
    ]
    patch = tmp_path / "edits.json"
    expected = []
    if with_patch:
        with TensorWorkspace(model) as workspace:
            workspace.edit("head.weight", [5, 1], 0.125, 0)
            changes = workspace.patch()
            expected = changes["edits"]
        patch.write_text(json.dumps(changes), encoding="utf-8")
        command += ["--patch", str(patch)]
    monkeypatch.setattr(sys, "argv", command)
    main()
    assert capsys.readouterr().out.strip() == str(output.resolve())
    report_bytes = output.read_bytes()
    report = json.loads(report_bytes)
    assert report["schema"] == "nwl-influence-map-v1"
    assert len(report["weights"]) == 2 and len(report["pairs"]) == 1
    assert len(report["baseline"]) == 4 and report["weight_patch"]["edits"] == expected
    if with_patch:
        edited = next(item for item in report["weights"] if item["indices"] == [5, 1])
        assert edited["value"] == 0.125
    assert os.environ["NWL_EXECUTION_DTYPE"] == "native"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest

    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "output already exists" in capsys.readouterr().err
    assert output.read_bytes() == report_bytes


@pytest.mark.parametrize("content, detail", [
    ('{"examples":[],"examples":[]}', "Duplicate JSON key"),
    ('{"examples":[],"fraction":NaN}', "Non-finite JSON constant"),
    ('{"examples":[],"unexpected_policy":true}', "unexpected_policy"),
])
def test_influence_cli_rejects_invalid_plan_before_opening_model(tmp_path, monkeypatch, capsys, content, detail):
    plan = tmp_path / "plan.json"
    plan.write_text(content, encoding="utf-8")
    output = tmp_path / "influence.json"
    monkeypatch.setattr(sys, "argv", [
        "nwl", "influence", str(tmp_path / "missing-model"), "--plan", str(plan), "--output", str(output),
    ])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert detail in capsys.readouterr().err
    assert not output.exists()
