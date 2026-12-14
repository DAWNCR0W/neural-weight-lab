"""Cover the streaming sweep's evidence boundaries and source preservation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from neural_weight_lab.runtime import create_demo
from neural_weight_lab.tensors import TensorWorkspace


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SCRIPT = EXAMPLES / "sweep_influence.py"
MODULE = importlib.util.spec_from_file_location("sweep_influence", SCRIPT)
sweep = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(sweep)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    pytest.importorskip("torch")
    return create_demo(tmp_path_factory.mktemp("sweep-models") / "demo")


def _plan():
    from neural_weight_lab.influence import InfluenceRequest

    return InfluenceRequest.model_validate_json((EXAMPLES / "influence-demo.json").read_text(encoding="utf-8"))


def _records(output):
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


def test_range_crosses_tensor_boundary_without_overwriting_source_or_existing_report(model, monkeypatch, tmp_path):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    source = model / "model.safetensors"
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    output = tmp_path / "sweep.jsonl"
    with TensorWorkspace(model) as workspace:
        first, second, *_ = workspace.list_tensors()
        start = first["count"] - 1
        sweep.run_sweep(workspace, _plan(), output, start=start, count=2)
        completed = output.read_bytes()
        with pytest.raises(ValueError, match="output already exists"):
            sweep.run_sweep(workspace, _plan(), output, start=start, count=2)
        assert output.read_bytes() == completed
        assert workspace.patch()["edits"] == []
    header, baseline, weight1, weight2, footer = _records(output)
    assert header["schema"] == "nwl-influence-sweep-v1"
    assert header["weight_patch"]["base"]["files"][0]["sha256"] == original
    assert header["total_coordinates"] == 11_669
    assert len(header["examples"]) == len(baseline["observations"]) == 4
    assert header["protocol"]["generation_tokens"] == 0
    assert weight1["offset"] == start
    assert weight1["tensor"] == first["name"]
    assert weight1["indices"] == [dimension - 1 for dimension in first["shape"]]
    assert weight2["offset"] == start + 1
    assert weight2["tensor"] == second["name"]
    assert weight2["indices"] == [0] * len(second["shape"])
    assert weight2["baseline_offset"] == start
    assert weight2["zero"]["values"] == [0.0]
    assert len(weight2["plus"]["observations"]) == 4
    assert footer == {"type": "complete", "measured_coordinates": 2, "next_start": start + 2,
                      "remaining_coordinates": 11_669 - start - 2}
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original


def test_interruption_retains_complete_batches_and_scope_relative_offsets(model, monkeypatch, tmp_path):
    monkeypatch.setenv("NWL_DEVICE", "cpu")
    output = tmp_path / "interrupted.jsonl"
    real_probe = sweep.probe
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise KeyboardInterrupt
        return real_probe(*args, **kwargs)

    monkeypatch.setattr(sweep, "probe", interrupted)
    with TensorWorkspace(model) as workspace:
        with pytest.raises(KeyboardInterrupt):
            sweep.run_sweep(workspace, _plan(), output, start=1, count=17, tensor="head.bias")
        assert workspace.patch()["edits"] == []
    records = _records(output)
    assert records[0]["scope"] == "head.bias"
    weights = [row for row in records if row["type"] == "weight"]
    assert [row["offset"] for row in weights] == list(range(1, 17))
    assert all(row["tensor"] == "head.bias" and row["indices"] == [row["offset"]] for row in weights)
    assert records[-1]["type"] == "weight"


def test_help_documents_shard_and_runtime_flags():
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=30,
                            check=True)
    assert all(option in result.stdout for option in ("--start", "--count", "--tensor", "--execution-dtype"))
