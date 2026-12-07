import json
import sys

import pytest

from neural_weight_lab.cli import main
from neural_weight_lab.runtime import create_demo


def test_cli_dataset_validation_and_offline_comparison(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "holdout.jsonl"
    dataset.write_text(json.dumps({"id": "one", "prompt": "hello", "target": " world", "split": "holdout"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["nwl", "validate-dataset", str(dataset)])
    main()
    assert json.loads(capsys.readouterr().out)["split_counts"]["holdout"] == 1
    model = create_demo(tmp_path / "model")
    output = tmp_path / "report.json"
    command = ["nwl", "evaluate", "--model", str(model), "--dataset", str(dataset), "--output", str(output), "--max-new-tokens", "8", "--bootstrap-samples", "100"]
    monkeypatch.setattr(sys, "argv", command)
    main()
    assert str(output.resolve()) in capsys.readouterr().out
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["baseline"]["aggregate"]["exact_match"] == 1
    assert report["difference"]["aggregate"]["exact_match"] == 0
    assert report["weight_patch"]["edits"] == []
    before = output.read_bytes()
    with pytest.raises(SystemExit):
        main()
    assert output.read_bytes() == before
