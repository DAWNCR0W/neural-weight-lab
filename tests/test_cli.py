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


@pytest.mark.parametrize("error_type,status", [(RuntimeError, "failed"), (KeyboardInterrupt, "cancelled")])
@pytest.mark.parametrize("publication_fails", [False, True])
def test_cli_evaluate_retains_observed_baseline_and_partial_current_pass(
        tmp_path, monkeypatch, capsys, error_type, status, publication_fails):
    from neural_weight_lab import cli_research
    from neural_weight_lab.runtime import ResearchRuntime

    model = create_demo(tmp_path / "model")
    dataset = tmp_path / "holdout.json"
    dataset.write_text(json.dumps([
        {"id": "one", "prompt": "hello", "target": " world", "split": "holdout"},
        {"id": "two", "prompt": "good", "target": " morning", "split": "holdout"},
    ]), encoding="utf-8")
    output = tmp_path / "partial.json"
    original, calls = ResearchRuntime._score, 0

    def fail_later(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise error_type("current pass interrupted after one answer")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ResearchRuntime, "_score", fail_later)
    if publication_fails:
        def fail_write(*_args):
            raise OSError("partial report publication failed")
        monkeypatch.setattr(cli_research, "_write_json", fail_write)
    monkeypatch.setattr(sys, "argv", ["nwl", "evaluate", "--model", str(model), "--dataset", str(dataset),
        "--output", str(output), "--max-new-tokens", "2", "--bootstrap-samples", "100"])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 1 and calls == 4
    captured = capsys.readouterr()
    if publication_fails:
        envelope = json.loads(captured.err)
        assert envelope["status"] == status and envelope["report_status"] == "unconfirmed"
        assert envelope["aggregate"] is None and not output.exists()
        report = envelope["partial_result"]
    else:
        report = json.loads(output.read_text(encoding="utf-8"))
        assert "Incomplete evidence saved" in captured.err
    assert report["status"] == status and report["aggregate"] is None and "difference" not in report
    assert len(report["baseline"]["examples"]) == 2 and len(report["current"]["examples"]) == 1
    assert report["current"]["aggregate"] is None and report["restoration"]["baseline_coordinates"]["restored"]
    assert report["source_dataset_sha256"] and report["prompt_manifest"]
