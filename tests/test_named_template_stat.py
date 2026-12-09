"""Portable named-template identities must agree with actual open-file metadata."""
from contextlib import contextmanager
import os
from types import SimpleNamespace

import numpy as np
from safetensors.numpy import load_file, save_file

from neural_weight_lab.tensors import (
    TensorWorkspace,
    _named_chat_template_assets,
    _read_named_chat_template,
)


def test_windows_cached_entry_identity_does_not_block_read_or_export(tmp_path, monkeypatch):
    source = tmp_path / "source"
    folder = source / "additional_chat_templates"
    folder.mkdir(parents=True)
    payload = b"{{ messages[0]['content'] }}"
    named = folder / "alternate.jinja"
    named.write_bytes(payload)
    weights = source / "model.safetensors"
    save_file({"weight": np.array([1, 2], dtype=np.float32)}, str(weights))
    before = weights.read_bytes()
    native_scandir = os.scandir

    class WindowsEntry:
        def __init__(self, entry):
            self.name, self.path, self.entry = entry.name, entry.path, entry

        def stat(self, *, follow_symlinks=True):
            value = self.entry.stat(follow_symlinks=follow_symlinks)
            # Windows DirEntry.stat omits these identities, unlike os.stat/fstat.
            return SimpleNamespace(st_dev=0, st_ino=0, st_nlink=0,
                                   st_mode=value.st_mode, st_size=value.st_size,
                                   st_mtime_ns=value.st_mtime_ns, st_ctime_ns=value.st_ctime_ns)

    @contextmanager
    def cached_entries(path):
        with native_scandir(path) as entries:
            yield (WindowsEntry(entry) for entry in entries)

    def scandir(path):
        return cached_entries(path) if path == folder else native_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)
    name = "additional_chat_templates/alternate.jinja"
    signature = _named_chat_template_assets(source)[name]
    assert _read_named_chat_template(source, name, signature) == payload
    with TensorWorkspace(source) as workspace:
        workspace.edit("weight", [1], 3.0, expected_revision=0)
        destination = tmp_path / "exported"
        workspace.export(destination)
    assert (destination / name).read_bytes() == payload
    np.testing.assert_array_equal(load_file(str(destination / "model.safetensors"))["weight"], [1, 3])
    assert weights.read_bytes() == before
    assert named.read_bytes() == payload
