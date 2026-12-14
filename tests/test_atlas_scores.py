from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from neural_weight_lab.atlas_scores import CHUNK_ELEMENTS, ScoreReader, ScoreWriter


def layout(*specs):
    rows = []
    offset = 0
    for name, shape, aliases in specs:
        count = int(np.prod(shape))
        rows.append({"tensor": name, "shape": shape, "count": count, "offset": offset, "aliases": aliases})
        offset += count
    return rows


def test_interleaved_chunk_writer_and_alias_lookup(tmp_path):
    path = tmp_path / "scores"
    tensors = layout(("a", [2, 3], ["a.tied"]), ("b", [2], []), ("scalar", [], []))
    tiny = np.float32(2.0 ** -110)
    with ScoreWriter(path, tensors) as writer:
        writer.emit("a", 0, np.array([1.25, -0.5, tiny], dtype=np.float32))
        writer.emit("scalar", 0, np.array([4], dtype=np.float32))
        writer.emit("a", 3, np.array([0, -1.25, 1.25], dtype=np.float32))
        a, b, scalar = writer.finish(["b"])

    assert path.stat().st_size == 18
    assert a["positive"] == [[0, 1.25], [5, 1.25], [2, float(tiny)]]
    assert a["negative"] == [[4, -1.25], [1, -0.5]]
    assert a["mean_abs"] == pytest.approx(4.25 / 6)
    assert a["peak"] == 1.25
    assert a["nonzero"] == 5
    assert b == {"tensor": "b", "positive": [], "negative": [], "mean_abs": 0.0,
                 "peak": 0.0, "unused": True, "nonzero": 0}
    assert scalar["peak"] == 4.0
    with ScoreReader(path, tensors) as reader:
        assert reader.value("a.tied", [0, 2]) == tiny
        assert reader.value("scalar", []) == 4.0
        assert reader.value("b", [1]) == 0.0
        column = reader.slice("a", 1, 1)
        row = reader.slice("a.tied", 0, 1)
        chunks = list(reader.chunks("a"))
        with pytest.raises(ValueError, match="out of range"):
            reader.value("a", [0, 3])
    path.unlink()
    np.testing.assert_array_equal(column, [-0.5, -1.25])
    np.testing.assert_array_equal(row, [0, -1.25, 1.25])
    assert chunks[0][0] == 0
    np.testing.assert_array_equal(chunks[0][1], [1.25, -0.5, tiny, 0, -1.25, 1.25])


def test_quantization_rounds_halfway_ties_to_even(tmp_path):
    path = tmp_path / "scores"
    tensors = layout(("a", [5], []))
    bits = np.array([0x3F80_8000, 0x3F81_8000, 0xBF82_8000, 0xBF83_8000, 0x7F7F_7FFF], dtype=np.uint32)
    with ScoreWriter(path, tensors) as writer:
        writer.emit("a", 0, bits.view(np.float32))
        writer.finish([])
    assert path.read_bytes() == b"\x80\x3f\x82\x3f\x82\xbf\x84\xbf\x7f\x7f"


def test_fp32_preserves_finite_bits_and_ranks_by_stored_values(tmp_path):
    path = tmp_path / "scores.fp32"
    tensors = layout(("a", [2, 3], ["a.tied"]), ("unused", [2], []))
    # Include scores below BF16 resolution, a subnormal, and a value
    # beyond the BF16 overflow midpoint.
    bits = np.array([0x3F80_0000, 0x3F80_0001, 1, 0xBF80_0000, 0xBF80_0001, 0x7F7F_FFFF], dtype=np.uint32)
    values = bits.view(np.float32)
    with ScoreWriter(path, tensors, storage_dtype="fp32") as writer:
        writer.emit("a", 0, values[:3])
        writer.emit("a", 3, values[3:])
        active, unused = writer.finish(["unused"])

    assert path.read_bytes() == bits.astype("<u4").tobytes() + b"\0" * 8
    assert [item[0] for item in active["positive"]] == [5, 1, 0, 2]
    assert [item[0] for item in active["negative"]] == [4, 3]
    assert active["peak"] == values[5]
    assert active["mean_abs"] == pytest.approx(np.abs(values).sum(dtype=np.float64) / values.size)
    assert unused["unused"]
    with ScoreReader(path, tensors, storage_dtype="fp32") as reader:
        assert reader.value("a.tied", [0, 1]) == values[1]
        assert reader.value("unused", [1]) == 0
        row = reader.slice("a.tied", 0, 1)
        column = reader.slice("a", 1, 1)
        (offset, chunk), = reader.chunks("a", start=1, stop=4)
    # The arrays live past the read-only mapping.
    assert offset == 1
    np.testing.assert_array_equal(row.view(np.uint32), bits[3:])
    np.testing.assert_array_equal(column.view(np.uint32), bits[[1, 4]])
    np.testing.assert_array_equal(chunk.view(np.uint32), bits[1:4])
    with pytest.raises(ValueError, match="size"), ScoreReader(path, tensors):
        pytest.fail("A BF16 reader opened an FP32 file")


@pytest.mark.parametrize("score", [float("inf"), -float("inf"), float("nan")])
def test_fp32_rejects_nonfinite_values_without_leaving_a_file(tmp_path, score):
    path = tmp_path / "scores.fp32"
    tensors = layout(("a", [1], []))
    with pytest.raises(ValueError, match="finite"), ScoreWriter(path, tensors, storage_dtype="fp32") as writer:
        writer.emit("a", 0, np.array([score], dtype=np.float32))
    assert not path.exists()


def test_reader_and_writer_reject_unknown_storage_format(tmp_path):
    path = tmp_path / "scores"
    tensors = layout(("a", [1], []))
    for scores in (ScoreWriter, ScoreReader):
        with pytest.raises(ValueError, match="bf16 or fp32"):
            scores(path, tensors, storage_dtype="fp16")


def test_stable_top_scores_across_chunks_with_highly_tied_values(tmp_path):
    path = tmp_path / "scores"
    tensors = layout(("a", [200], []), ("b", [31], []))
    # Multiple chunks from each tensor arrive on different worker threads.
    values = np.array([2.0, -2.0] * 90 + [0.0] * 19 + [-4.0], dtype=np.float32)

    def a_chunks(writer):
        for i in range(0, 200, 40):
            writer.emit("a", i, values[i:i + 40])

    with ScoreWriter(path, tensors) as writer, ThreadPoolExecutor(2) as executor:
        first = executor.submit(a_chunks, writer)
        second = executor.submit(writer.emit, "b", 0, np.arange(31, dtype=np.float32))
        first.result()
        second.result()
        a, b = writer.finish([])
    assert a["positive"] == [[i, 2.0] for i in range(0, 64, 2)]
    assert a["negative"] == [[199, -4.0]] + [[i, -2.0] for i in range(1, 62, 2)]
    assert a["peak"] == -4.0
    assert b["positive"] == [[i, float(i)] for i in range(30, 0, -1)]


def test_chunk_reader_keeps_offsets_bounded(tmp_path):
    path = tmp_path / "scores"
    tensors = layout(("large", [CHUNK_ELEMENTS + 1], []))
    with ScoreWriter(path, tensors) as writer:
        writer.emit("large", 0, np.zeros(CHUNK_ELEMENTS, dtype=np.float32))
        writer.emit("large", CHUNK_ELEMENTS, np.array([8.0], dtype=np.float32))
        writer.finish([])
    with ScoreReader(path, tensors) as reader:
        chunks = list(reader.chunks("large"))
        tail = list(reader.chunks("large", start=CHUNK_ELEMENTS - 1, stop=CHUNK_ELEMENTS + 1))
        with pytest.raises(ValueError, match="out of bounds"):
            list(reader.chunks("large", start=CHUNK_ELEMENTS, stop=CHUNK_ELEMENTS + 2))
    assert [(offset, len(chunk)) for offset, chunk in chunks] == [(0, CHUNK_ELEMENTS), (CHUNK_ELEMENTS, 1)]
    assert chunks[1][1].tolist() == [8.0]
    assert len(tail) == 1 and tail[0][0] == CHUNK_ELEMENTS - 1
    assert tail[0][1].tolist() == [0.0, 8.0]


@pytest.mark.parametrize("bits", [0x7F80_0000, 0xFF80_0000, 0x7FFF_FFFF, 0x7F7F_8000, 0xFF7F_8000])
def test_rejects_nonfinite_or_overflowing_values(tmp_path, bits):
    path = tmp_path / "scores"
    tensors = layout(("a", [1], []))
    with pytest.raises(ValueError, match="finite"), ScoreWriter(path, tensors) as writer:
        writer.emit("a", 0, np.array([bits], dtype=np.uint32).view(np.float32))
    assert not path.exists()


def test_cancel_partial_or_invalid_files_never_look_complete(tmp_path):
    path = tmp_path / "scores"
    tensors = layout(("a", [2], []))
    with pytest.raises(ValueError, match="Incomplete"), ScoreWriter(path, tensors) as writer:
        writer.emit("a", 0, np.ones(1, dtype=np.float32))
        writer.finish([])
    assert not path.exists()
    with pytest.raises(ValueError, match="offset"), ScoreWriter(path, tensors) as writer:
        writer.emit("a", 1, np.ones(1, dtype=np.float32))
    assert not path.exists()

    def cancel():
        if path.exists():
            raise InterruptedError("stop")

    with pytest.raises(InterruptedError), ScoreWriter(path, tensors, cancel) as writer:
        writer.emit("a", 0, np.ones(2, dtype=np.float32))
    assert not path.exists()

    path.write_bytes(b"tampered")
    with pytest.raises(FileExistsError), ScoreWriter(path, tensors):
        pytest.fail("A writer opened an existing path")
    with pytest.raises(ValueError, match="size"), ScoreReader(path, tensors):
        pytest.fail("A reader opened a truncated score file")
    assert path.read_bytes() == b"tampered"


def test_writer_rejects_layout_with_missing_coordinates(tmp_path):
    tensors = layout(("a", [2], []), ("b", [2], []))
    tensors[1]["offset"] = 3
    with pytest.raises(ValueError, match="contiguous"):
        ScoreWriter(tmp_path / "scores", tensors)



@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_sequential_pass_bypasses_mmap_and_preserves_ties(tmp_path, dtype, monkeypatch):
    import mmap

    path = tmp_path / "scores"
    tensors = layout(("a", [CHUNK_ELEMENTS + 2], []))
    with ScoreWriter(path, tensors, storage_dtype=dtype) as writer:
        writer.emit("a", 0, np.ones(CHUNK_ELEMENTS, dtype=np.float32))
        writer.emit("a", CHUNK_ELEMENTS, np.array([2, 3], dtype=np.float32))
        writer.finish([])

    monkeypatch.setattr(mmap, "mmap", lambda *_a, **_kw: pytest.fail("Mapped the full file"))
    with ScoreReader(path, tensors, storage_dtype=dtype).sequential() as reader:
        parts = list(reader.chunks("a"))
        assert [i for i, _ in parts] == [0, CHUNK_ELEMENTS]
        assert reader.value("a", [0]) == 1
        assert reader.value("a", [CHUNK_ELEMENTS + 1]) == 3
    assert parts[-1][1].tolist() == [2, 3]
    with pytest.raises(ValueError, match="closed"):
        reader.value("a", [0])
