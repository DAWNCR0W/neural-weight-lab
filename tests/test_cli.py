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


@pytest.mark.parametrize("contents,match", [
    ("not valid JSON", "Expecting value"),
    ('{"prompt": "hello", "target": " world"}', "explicit"),
    (b"\xff", "utf-8"),
    (None, "invalid.jsonl"),
])
def test_cli_dataset_input_errors_use_argparse(tmp_path, monkeypatch, capsys, contents, match):
    dataset = tmp_path / "invalid.jsonl"
    if isinstance(contents, bytes):
        dataset.write_bytes(contents)
    elif contents is not None:
        dataset.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["nwl", "validate-dataset", str(dataset)])
    with pytest.raises(SystemExit) as exc:
        main()
    captured = capsys.readouterr()
    assert exc.value.code == 2
    assert match in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_cli_dataset_size_uses_parser_limit_before_reading(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    from neural_weight_lab import evaluation
    monkeypatch.setattr(evaluation, "MAX_DATASET_BYTES", 64)
    dataset = tmp_path / "oversized.jsonl"
    dataset.write_bytes(b" " * 65)
    def fail_read(*_args, **_kwargs):
        pytest.fail("An oversized dataset must be rejected before reading")
    monkeypatch.setattr(Path, "read_text", fail_read)
    monkeypatch.setattr(sys, "argv", ["nwl", "validate-dataset", str(dataset)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "at most 64 bytes" in capsys.readouterr().err
