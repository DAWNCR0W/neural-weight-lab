"""Actual preview values, scope and atomic revision-bound manual edits."""
import copy
import hashlib
import json
import os
import struct

import numpy as np
import pytest
from safetensors.numpy import save_file

from neural_weight_lab.tensors import TensorWorkspace
from neural_weight_lab.weight_preview import apply_weight_change, preview_weight_change


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({"matrix": np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 10,
               "half": np.array([0.5, 1.0, 65504.0], dtype=np.float16),
               "counter": np.array([1, 2], dtype=np.int64),
               "scalar": np.array(0.5, dtype=np.float32)}, str(path))
    return path


def request(work, **overrides):
    return {"session_id": "session-a", "revision": work.revision, "tensor": "matrix",
            "scope": "window", "operation": "scale", "value": 1.05,
            "row": 3, "col": 1, "rows": 2, "cols": 2, **overrides}


def preview(work, payload):
    return preview_weight_change(work, payload, session_id="session-a")


def apply(work, result, **overrides):
    return apply_weight_change(work, {**result["request"], "preview_id": result["preview_id"], **overrides},
                               session_id="session-a")


@pytest.mark.parametrize("operation,value", [("scale", 1.05), ("add", 0.1), ("zero", 0)])
def test_window_preview_matches_effective_storage_and_existing_transform(checkpoint, operation, value):
    before_file = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    with TensorWorkspace(checkpoint) as work, TensorWorkspace(checkpoint) as independent:
        original = work.read_tensor("matrix").copy()
        payload = request(work, operation=operation, value=value)
        before_history = copy.deepcopy(work.history())
        result = preview(work, payload)
        assert result["count"] == 4 and result["component_values"] == 24
        assert result["samples"][0]["indices"] == [1, 0, 1]
        assert work.revision == 0 and work.history() == before_history
        np.testing.assert_array_equal(work.read_tensor("matrix"), original)
        changed = apply(work, result)
        assert changed["changes"] == result["changed"] == 4
        independent.transform("matrix", operation, value, row=3, col=1, rows=2, cols=2, expected_revision=0)
        np.testing.assert_array_equal(work.read_tensor("matrix"), independent.read_tensor("matrix"))
        for sample in result["samples"]:
            assert work.read_tensor("matrix")[tuple(sample["indices"])] == sample["after"]
        np.testing.assert_array_equal(work.read_tensor("matrix")[0], original[0])
        assert len(work.history()) == 1
        work.undo()
        np.testing.assert_array_equal(work.read_tensor("matrix"), original)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == before_file


def test_single_half_weight_rounding_and_noop_are_visible_before_apply(checkpoint):
    with TensorWorkspace(checkpoint) as work:
        result = preview(work, request(work, scope="cell", tensor="half", indices=[0], operation="set", value=0.50001))
        assert result["count"] == 1 and result["rounding_count"] == 1 and result["changed"] == 0
        assert result["samples"] == [{"indices": [0], "before": 0.5, "requested": 0.50001, "after": 0.5}]
        assert apply(work, result)["changes"] == 0
        assert work.revision == 0 and work.history() == []
        result = preview(work, request(work, scope="cell", tensor="scalar", indices=[], operation="scale", value=1.1))
        assert result["samples"][0]["after"] == np.float32(0.55).item()
        apply(work, result)
        assert work.read_tensor("scalar").item() == np.float32(0.55).item()


def test_bfloat16_preview_rounds_to_actual_stored_value(tmp_path):
    path = tmp_path / "bf16.safetensors"
    header = json.dumps({"w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<HH", 0x3F80, 0x4000))
    with TensorWorkspace(path) as work:
        result = preview(work, request(work, tensor="w", scope="cell", indices=[0], operation="set", value=1.003))
        assert result["samples"][0]["after"] == 1.0 and result["changed"] == 0
        assert result["rounding_count"] == 1
        apply(work, result)
        assert work.summary()["edits"] == 0


@pytest.mark.parametrize("changed", [
    {"value": 1.1}, {"row": 2}, {"col": 0}, {"cols": 1}, {"operation": "zero"},
    {"preview_id": "0" * 64}, {"preview_id": "x" * 64}, {"preview_id": "é" * 64},
    {"session_id": "session-b"}, {"revision": 1},
])
def test_changed_or_invalid_preview_never_mutates(checkpoint, changed):
    with TensorWorkspace(checkpoint) as work:
        result = preview(work, request(work))
        before = work.read_tensor("matrix").copy()
        with pytest.raises(ValueError):
            apply(work, result, **changed)
        assert work.revision == 0 and work.history() == []
        np.testing.assert_array_equal(work.read_tensor("matrix"), before)


def test_intervening_edit_and_undo_cannot_replay_an_old_preview(checkpoint):
    with TensorWorkspace(checkpoint) as work:
        result = preview(work, request(work))
        work.edit("matrix", [0, 0, 0], 0.2)
        work.undo()
        with pytest.raises(ValueError, match="Stale"):
            apply(work, result)
        assert work.summary()["edits"] == 0 and work.revision == 2


@pytest.mark.parametrize("change", ["source", "revision"])
def test_before_commit_changes_are_rechecked_before_preview_mutation(checkpoint, change):
    with TensorWorkspace(checkpoint) as work:
        result = preview(work, request(work))
        expected = {}

        def before_commit():
            if change == "source":
                timestamp = checkpoint.stat()
                with checkpoint.open("r+b") as stream:
                    stream.seek(-1, os.SEEK_END)
                    last = stream.read(1)
                    stream.seek(-1, os.SEEK_END)
                    stream.write(bytes([last[0] ^ 1]))
                os.utime(checkpoint, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns + 2_000_000_000))
            else:
                work.edit("matrix", [0, 0, 0], 0.2)
            expected.update(revision=work.revision, overlay=copy.deepcopy(work._overlay),
                            transactions=copy.deepcopy(work._transactions), cursor=work._cursor,
                            source=checkpoint.read_bytes())

        with pytest.raises(ValueError, match="Source checkpoint changed" if change == "source" else "Stale revision"):
            apply_weight_change(work, {**result["request"], "preview_id": result["preview_id"]},
                                session_id="session-a", before_commit=before_commit)
        assert expected
        assert work.revision == expected["revision"]
        assert work._overlay == expected["overlay"]
        assert work._transactions == expected["transactions"]
        assert work._cursor == expected["cursor"]
        assert checkpoint.read_bytes() == expected["source"]


@pytest.mark.parametrize("change", [
    {"value": float("nan")}, {"value": float("inf")}, {"value": True}, {"value": "1.1"},
    {"value": 10**1000}, {"row": -1}, {"row": 6}, {"rows": 257}, {"operation": "set"},
    {"scope": []}, {"operation": []}, {"indices": [0]}, {"tensor": "counter", "row": 0},
])
def test_invalid_preview_preserves_source_workspace_and_history(checkpoint, change):
    with TensorWorkspace(checkpoint) as work:
        with pytest.raises(ValueError):
            preview(work, request(work, **change))
        assert work.revision == 0 and work.summary()["edits"] == 0 and work.history() == []


def test_overflow_is_rejected_without_partial_change(checkpoint):
    with TensorWorkspace(checkpoint) as work:
        with pytest.raises(ValueError, match="overflows"):
            preview(work, request(work, tensor="half", row=0, col=0, rows=1, cols=3, value=2))
        assert work.summary()["edits"] == 0 and work.history() == []


def test_boundary_window_is_normalized_and_replayable(checkpoint):
    with TensorWorkspace(checkpoint) as work:
        result = preview(work, request(work, row=5, col=3, rows=16, cols=16))
        assert result["bounds"] == {"row": 5, "col": 3, "rows": 1, "cols": 1}
        assert result["count"] == 1
        assert apply(work, result)["changes"] == 1


def test_existing_sparse_capacity_is_checked_before_preview(monkeypatch, checkpoint):
    import neural_weight_lab.weight_preview as module
    monkeypatch.setattr(module, "MAX_PATCH_CELLS", 3)
    with TensorWorkspace(checkpoint) as work:
        with pytest.raises(ValueError, match="edit budget"):
            preview(work, request(work))
        assert work.revision == 0 and work.summary()["edits"] == 0


@pytest.mark.parametrize("operation", ["set", "scale", "add"])
def test_numeric_operations_require_an_explicit_operand(checkpoint, operation):
    with TensorWorkspace(checkpoint) as work:
        payload = request(work, scope="cell", indices=[0, 0, 0], operation=operation)
        del payload["value"]
        with pytest.raises(ValueError, match="explicit numeric value"):
            preview(work, payload)
        assert work.revision == 0 and work.history() == []


@pytest.mark.parametrize("before", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("operation", ["set", "zero"])
def test_nonfinite_selection_remains_an_explicit_preview_limit(tmp_path, before, operation):
    path = tmp_path / "nonfinite.safetensors"
    save_file({"matrix": np.array([before, 1.0], dtype=np.float32)}, str(path))
    original_bytes = path.read_bytes()
    with TensorWorkspace(path) as work:
        payload = request(work, scope="cell", indices=[0], operation=operation, value=0)
        with pytest.raises(ValueError, match="preview requires finite weights"):
            preview(work, payload)
        assert work.revision == 0 and work.history() == [] and work.summary()["edits"] == 0
    assert path.read_bytes() == original_bytes
