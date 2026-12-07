"""Tensor-engine invariants, including malformed input and exact export bytes."""
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from neural_weight_lab.tensors import TensorWorkspace


def write_raw(path: Path, header: dict, data: bytes) -> None:
    payload = json.dumps(header, separators=(",", ":")).encode()
    payload += b" " * (-len(payload) % 8)
    path.write_bytes(struct.pack("<Q", len(payload)) + payload + data)


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "original" / "model.safetensors"
    path.parent.mkdir()
    save_file({"matrix": np.arange(24, dtype=np.float32).reshape(4, 6),
               "half": np.array([0.5, -1.25, 2], dtype=np.float16),
               "cube": np.arange(24, dtype=np.float32).reshape(2, 3, 4),
               "scalar": np.array(3, dtype=np.float32),
               "empty": np.zeros((0, 3), dtype=np.float32),
               "counter": np.array([1, 2], dtype=np.int64)}, str(path), metadata={"purpose": "test"})
    (path.parent / "config.json").write_text('{"model_type":"example"}')
    (path.parent / "nwl_model.json").write_text('{"demo":true}')
    return path


def test_views_are_bounded_with_original_nd_coordinates(source):
    with TensorWorkspace(source) as work:
        assert work.summary()["parameters"] == 54
        assert len(work.list_tensors("MAT")) == 1
        result = work.view("matrix", row=2, col=4, rows=16, cols=16)
        assert result["values"] == [[16, 17], [22, 23]]
        assert result["matrix_shape"] == [4, 6]
        assert result["stats"]["mean"] == 19.5
        assert "visible window" in result["stats"]["scope"]
        assert work.view("cube", row=3, col=0, rows=1)["values"] == [[12, 13, 14, 15]]
        assert work.view("scalar")["values"] == [[3]]
        assert work.view("empty")["values"] == []
        assert work.view("empty")["stats"]["mean"] is None
        with pytest.raises(ValueError, match="limited"):
            work.view("matrix", rows=1000, cols=1000)
        with pytest.raises(ValueError, match="outside"):
            work.view("matrix", row=4)


def test_edit_undo_redo_and_branching_leave_source_untouched(source):
    original = source.read_bytes()
    with TensorWorkspace(source) as work:
        work.edit("matrix", [1, 2], 0.7, expected_revision=0)
        actual = np.float32(0.7).item()
        assert work.view("matrix")["values"][1][2] == actual
        assert work.view("matrix")["original_values"][1][2] == 8
        assert work.summary()["edits"] == 1
        with pytest.raises(ValueError, match="Stale"):
            work.edit("matrix", [1, 3], 9.0, expected_revision=0)
        work.undo()
        assert work.summary()["edits"] == 0
        assert work.read_tensor("matrix")[1, 2] == 8
        work.redo()
        assert work.read_tensor("matrix")[1, 2] == actual
        work.undo()
        work.edit("matrix", [0, 0], -2)
        with pytest.raises(ValueError, match="Nothing"):
            work.redo()
        assert len(work.history()) == 1
        assert work.summary()["revision"] == 5
    assert source.read_bytes() == original


def test_dtype_rounding_noop_and_validation(source):
    with TensorWorkspace(source) as work:
        result = work.edit("half", [0], 0.50001)
        assert result["effective_value"] == 0.5
        assert result["changes"] == 0
        assert work.summary()["revision"] == 0
        invalid = [float("nan"), float("inf"), -float("inf"), 1e99, True, "1.0"]
        for value in invalid:
            with pytest.raises(ValueError):
                work.edit("half", [0], value)
        with pytest.raises(ValueError, match="only floating"):
            work.edit("counter", [0], 0)
        for indices in [[-1, 0], [0, 6], [0], [True, 0], [0.0, 0]]:
            with pytest.raises(ValueError):
                work.edit("matrix", indices, 2)
        work.edit("scalar", [], 4.0)
        assert work.read_tensor("scalar").shape == ()
        assert work.read_tensor("scalar").item() == 4


def test_window_transform_transaction_is_all_or_nothing(source):
    with TensorWorkspace(source) as work:
        before = work.read_tensor("half")
        with pytest.raises(ValueError, match="overflows"):
            work.transform("half", "scale", 40000, rows=1, cols=3)
        assert work.summary()["revision"] == 0
        np.testing.assert_array_equal(work.read_tensor("half"), before)
        result = work.transform("matrix", "zero", 0, row=1, col=2, rows=2, cols=2)
        assert result["changes"] == 4
        assert len(work.history()) == 1
        work.undo()
        np.testing.assert_array_equal(work.read_tensor("matrix"), np.arange(24).reshape(4, 6))


def test_patch_fingerprint_conflicts_and_atomic_import(source, tmp_path):
    with TensorWorkspace(source) as a, TensorWorkspace(source) as b:
        a.edit("matrix", [0, 1], -7)
        a.edit("half", [1], 0.123)
        patch = json.loads(json.dumps(a.patch(), allow_nan=False))
        assert len(patch["base"]["sha256"]) == 64
        assert b.apply_patch(patch)["changes"] == 2
        np.testing.assert_array_equal(b.read_tensor("matrix"), a.read_tensor("matrix"))
        assert b.apply_patch(patch)["changes"] == 0  # idempotent on identical edits
        b.undo()
        invalid = json.loads(json.dumps(patch))
        invalid["edits"][1]["old"] = 888
        with pytest.raises(ValueError, match="old value"):
            b.apply_patch(invalid)
        assert b.summary()["edits"] == 0
        b.edit("matrix", [0, 1], 5)
        with pytest.raises(ValueError, match="conflicts"):
            b.apply_patch(patch)
        invalid = json.loads(json.dumps(patch))
        invalid["base"]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="fingerprint"):
            b.apply_patch(invalid)
        invalid = json.loads(json.dumps(patch))
        invalid["edits"].append(invalid["edits"][0])
        with pytest.raises(ValueError):
            b.apply_patch(invalid)
        # Returned fingerprint objects cannot corrupt engine's cached hash.
        patch["base"]["files"][0]["sha256"] = "tampered"
        assert a.patch()["base"]["files"][0]["sha256"] != "tampered"


def test_export_reopens_in_standard_reader_and_preserves_metadata(source, tmp_path):
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    with TensorWorkspace(source.parent) as work:
        work.edit("matrix", [2, 3], -9)
        work.edit("half", [2], 0.333)
        exported = tmp_path / "edited"
        result = work.export(exported)
        assert result["source_unchanged"] is True
        loaded = load_file(str(exported / "model.safetensors"))
        assert loaded["matrix"][2, 3] == -9
        assert loaded["half"][2] == np.float16(0.333)
        assert (exported / "config.json").read_text() == (source.parent / "config.json").read_text()
        assert (exported / "nwl_model.json").exists()
        with pytest.raises(FileExistsError):
            work.export(exported)
        with pytest.raises(ValueError, match="outside"):
            work.export(source.parent / "child")
        file_dest = tmp_path / "edited.safetensors"
        work.export(file_dest)
        assert load_file(str(file_dest))["matrix"][2, 3] == -9
        with pytest.raises(FileExistsError):
            work.export(source)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_sharded_export_and_traversal_rejection(tmp_path):
    model = tmp_path / "sharded"
    model.mkdir()
    save_file({"a": np.ones((2, 3), dtype=np.float32)}, str(model / "part1.safetensors"))
    save_file({"b": np.ones((2,), dtype=np.float16)}, str(model / "part2.safetensors"))
    index = model / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": "part1.safetensors", "b": "part2.safetensors"}}))
    with TensorWorkspace(model) as work:
        assert work.summary()["shards"] == 2
        work.edit("b", [1], 7)
        work.export(tmp_path / "copied")
        with TensorWorkspace(tmp_path / "copied") as copied:
            assert copied.read_tensor("b")[1] == 7
        with pytest.raises(ValueError, match="requires a directory"):
            work.export(tmp_path / "no.safetensors")
    index.write_text(json.dumps({"weight_map": {"a": "../outside.safetensors"}}))
    with pytest.raises(ValueError, match="relative"):
        TensorWorkspace(model)


def test_bf16_rounds_and_exports_exactly(tmp_path):
    path = tmp_path / "model.safetensors"
    words = np.array([0x3F80, 0xBF80, 0x3F81, 0x0000], dtype="<u2")
    write_raw(path, {"w": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}}, words.tobytes())
    with TensorWorkspace(path) as work:
        np.testing.assert_array_equal(work.read_tensor("w"), [1, -1, 1.0078125, 0])
        # Exact halfway to next BF16 is rounded toward even low mantissa bit.
        assert work.edit("w", [0], 1.00390625)["effective_value"] == 1
        assert work.edit("w", [2], 1.01171875)["effective_value"] == 1.015625
        work.edit("w", [3], -0.3333)
        destination = tmp_path / "out.safetensors"
        work.export(destination)
        with TensorWorkspace(destination) as out:
            np.testing.assert_array_equal(out.read_tensor("w"), work.read_tensor("w"))
        with pytest.raises(ValueError, match="overflows"):
            work.edit("w", [0], 3.4e38)


def test_source_mutation_invalidates_workspace(source):
    with TensorWorkspace(source) as work:
        with source.open("ab") as handle:
            handle.write(b"oops")
        with pytest.raises(ValueError, match="changed on disk"):
            work.view("matrix")
        with pytest.raises(ValueError, match="changed on disk"):
            work.export(source.parent.parent / "out")


@pytest.mark.parametrize("header,data", [
    ({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, b"0" * 4),
    ({"w": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]}}, b"0" * 4),
    ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}, b"0" * 8),
    ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
      "v": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"0" * 4),
    ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"0" * 8),
    ({"w": {"dtype": "???", "shape": [1], "data_offsets": [0, 4]}}, b"0" * 4),
])
def test_malformed_headers_rejected(tmp_path, header, data):
    source = tmp_path / "bad.safetensors"
    write_raw(source, header, data)
    with pytest.raises(ValueError):
        TensorWorkspace(source)


def test_nonfinite_original_is_json_safe_and_replaceable(tmp_path):
    source = tmp_path / "original.safetensors"
    save_file({"w": np.array([np.nan, np.inf, 2], dtype=np.float32)}, str(source))
    with TensorWorkspace(source) as work:
        result = work.view("w")
        assert result["values"] == [[None, None, 2]]
        assert result["stats"]["nonfinite"] == 2
        json.dumps(result, allow_nan=False)
        work.edit("w", [0], 1)
        patch = work.patch()
        assert patch["edits"][0]["old"] == "NaN"
        json.dumps(patch, allow_nan=False)
        with TensorWorkspace(source) as other:
            other.apply_patch(patch)
            assert other.read_tensor("w")[0] == 1
        work.undo()
        assert np.isnan(work.read_tensor("w")[0])


def test_materialized_array_is_independent(source):
    with TensorWorkspace(source) as work:
        array = work.read_tensor("matrix")
        array[0, 0] = -999
        assert work.read_tensor("matrix")[0, 0] == 0
        assert work.summary()["edits"] == 0


def test_source_mutation_detected_even_with_restored_mtime(source):
    with TensorWorkspace(source) as work:
        work.patch()  # cache the original SHA-256 first
        timestamp = source.stat()
        with source.open("r+b") as handle:
            handle.seek(-4, 2)
            handle.write(struct.pack("<f", 123.0))
        os.utime(source, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns))
        with pytest.raises(ValueError, match="changed on disk"):
            work.patch()


def test_windows_cached_fingerprint_rechecks_bytes_when_stat_identity_is_unchanged(source, tmp_path, monkeypatch):
    import neural_weight_lab.tensors as tensors
    monkeypatch.setattr(tensors, "_WINDOWS_CREATION_CTIME", True)
    original_signature = tensors._signature(source)
    # Simulate a same-length write with restored mtime on a filesystem whose
    # ctime is creation time. Do not patch os.name: Path depends on the real OS.
    monkeypatch.setattr(tensors, "_signature", lambda _path: original_signature)
    with TensorWorkspace(source) as work:
        patch = work.patch()
        work.export(tmp_path / "verified-before-change.safetensors")
        assert work.patch()["base"] == patch["base"]
        with source.open("r+b") as handle:
            handle.seek(-4, 2)
            handle.write(struct.pack("<f", 123.0))
        with pytest.raises(ValueError, match="changed on disk"):
            work.patch()
        with pytest.raises(ValueError, match="changed on disk"):
            work.apply_patch(patch)
        with pytest.raises(ValueError, match="changed on disk"):
            work.export(tmp_path / "must-not-export")
        assert not (tmp_path / "must-not-export").exists()


def test_history_capacity_rejects_without_losing_undo(source, monkeypatch):
    import neural_weight_lab.tensors as tensors
    monkeypatch.setattr(tensors, "MAX_HISTORY_CELLS", 2)
    with TensorWorkspace(source) as work:
        work.edit("matrix", [0, 0], 10)
        work.edit("matrix", [0, 0], 11)
        with pytest.raises(ValueError, match="history capacity"):
            work.edit("matrix", [0, 0], 12)
        assert work.read_tensor("matrix")[0, 0] == 11
        assert work.revision == 2
        work.undo()
        work.edit("matrix", [0, 0], 15)  # new branch can discard redo entries
        assert work.read_tensor("matrix")[0, 0] == 15
        work.undo()
        work.undo()
        assert work.read_tensor("matrix")[0, 0] == 0


def test_extreme_stats_remain_finite_and_tiny_stats_do_not_underflow(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({"huge": np.array([1e308, -1e308], dtype=np.float64),
               "tiny": np.array([1e-300, -1e-300], dtype=np.float64)}, str(path))
    with TensorWorkspace(path) as work:
        huge, tiny = work.view("huge"), work.view("tiny")
        assert huge["stats"]["std"] == 1e308
        assert tiny["stats"]["std"] == 1e-300
        json.dumps(huge, allow_nan=False)


def test_signed_zero_edit_round_trips(source, tmp_path):
    with TensorWorkspace(source) as work:
        work.edit("matrix", [0, 0], -0.0)
        assert np.signbit(work.read_tensor("matrix")[0, 0])
        assert work.summary()["edits"] == 1
        work.export(tmp_path / "negative-zero.safetensors")
        assert np.signbit(load_file(str(tmp_path / "negative-zero.safetensors"))["matrix"][0, 0])
        work.undo()
        assert not np.signbit(work.read_tensor("matrix")[0, 0])


def test_export_excludes_unrelated_files(source, tmp_path):
    (source.parent / "private-notes.txt").write_text("not model metadata")
    (source.parent / "credentials.json").write_text('{"secret":"do not copy"}')
    with TensorWorkspace(source) as work:
        work.export(tmp_path / "safe-export")
    assert not (tmp_path / "safe-export" / "private-notes.txt").exists()
    assert not (tmp_path / "safe-export" / "credentials.json").exists()
    assert (tmp_path / "safe-export" / "config.json").exists()


def test_measured_proposals_are_atomic_revision_checked_and_one_undo(source):
    with TensorWorkspace(source) as work:
        work.edit("matrix", [0, 0], -2)
        proposal = [{"tensor": "matrix", "indices": [0, 0], "old_value": -2, "new_value": -3},
                    {"tensor": "half", "indices": [0], "old_value": 0.5, "new_value": 0.6}]
        with pytest.raises(ValueError, match="Stale"):
            work.apply_changes(proposal, expected_revision=0)
        invalid = json.loads(json.dumps(proposal))
        invalid[1]["new_value"] = 1e100
        with pytest.raises(ValueError, match="overflows"):
            work.apply_changes(invalid, expected_revision=1)
        assert work.read_tensor("matrix")[0, 0] == -2
        assert work.revision == 1
        invalid[1]["new_value"] = 0.6
        invalid[1]["old_value"] = 2
        with pytest.raises(ValueError, match="old value"):
            work.apply_changes(invalid, expected_revision=1)
        result = work.apply_changes(proposal, expected_revision=1)
        assert result["changes"] == 2
        assert len(work.history()) == 2
        assert work.read_tensor("matrix")[0, 0] == -3
        assert work.read_tensor("half")[0] == np.float16(0.6)
        work.undo()
        assert work.read_tensor("matrix")[0, 0] == -2
        assert work.read_tensor("half")[0] == 0.5
        work.redo()
        assert work.read_tensor("matrix")[0, 0] == -3
