"""Suggest completed Atlas examples using the checkpoint's local input embeddings."""
from __future__ import annotations

from collections import defaultdict
import stat

import numpy as np

from .tensors import EDITABLE_DTYPES, MAX_TOKENIZER_ASSET_BYTES, _declared_tokenizer_assets


_EMBEDDINGS = (
    "model.embed_tokens.weight",
    "model.decoder.embed_tokens.weight",
    "transformer.wte.weight",
    "transformer.word_embeddings.weight",
    "gpt_neox.embed_in.weight",
    "model.tok_embeddings.weight",
    "tok_embeddings.weight",
)
_MAX_WIDTH = 32_768
_MAX_TOKENS = 64
_MAX_TEXT = 4096
_MAX_SUGGESTIONS = 8


def _tokenizer(directory):
    path = directory / "tokenizer.json"
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_TOKENIZER_ASSET_BYTES:
            return None
        assets, declared = _declared_tokenizer_assets(directory)
        if (declared.get("tokenizer_file", path.name) != path.name
                or any(name.startswith("tokenizer.") and name != path.name for name in assets)):
            # The base file need not encode IDs for a version-selected tokenizer.
            return None
    except (OSError, ValueError):
        return None
    try:
        tokenizer = Tokenizer.from_file(str(path))
        if getattr(tokenizer.model, "dropout", None):
            return None
        tokenizer.no_padding()
        tokenizer.enable_truncation(max_length=_MAX_TOKENS)
        return tokenizer
    except Exception:
        # Tokenizers exposes Rust deserialization and encoding failures as
        # plain Python exceptions.
        return None


def _input_embedding(workspace):
    by_name = {row["name"]: row for row in workspace.list_tensors()}
    for name in _EMBEDDINGS:
        row = by_name.get(name)
        if row is None:
            continue
        shape = row["shape"]
        if len(shape) == 2 and shape[0] > 0 and 0 < shape[1] <= _MAX_WIDTH and row["dtype"] in EDITABLE_DTYPES:
            return workspace._spec(name)
    return None


def _ids(tokenizer, text, special, vocabulary_size, budget):
    try:
        ids = tokenizer.encode(text[:_MAX_TEXT], add_special_tokens=False).ids
    except Exception:
        return []
    return [token for token in ids if 0 <= token < vocabulary_size and token not in special][:budget]


def _pool(workspace, spec, ids, edited_rows):
    if not ids:
        return None
    rows = workspace._array(spec).reshape(spec.shape)[ids]
    if spec.dtype == "BF16":
        rows = (rows.astype("<u4") << 16).view("<f4")
    rows = rows.astype(np.float64, copy=False)
    for position, token in enumerate(ids):
        for column, value in edited_rows.get(token, ()):
            rows[position, column] = value
    # Scale before computing lengths so even finite but very large weights
    # cannot overflow their squared norms.
    rows = rows[np.isfinite(rows).all(axis=1)]
    if not rows.size:
        return None
    largest = np.abs(rows).max(axis=1)
    rows = rows[largest > 0]
    if not rows.size:
        return None
    rows /= largest[largest > 0, None]
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    vector = rows.mean(axis=0)
    length = np.linalg.norm(vector)
    return vector / length if length else None


def similar(workspace, scan, query: str, limit: int = 3):
    """Return example indices and approximate cosine similarity, without model execution.

    Text vectors average unit-normalized input token embeddings. Score only
    completed examples. The caller must serialize this read with workspace edits.
    """
    if type(limit) is not int or not 1 <= limit <= _MAX_SUGGESTIONS:
        raise ValueError(f"Choose between 1 and {_MAX_SUGGESTIONS} similar examples.")
    if not query.strip() or not scan.completed:
        return []
    directory = workspace.source if workspace.source.is_dir() else workspace.source.parent
    if (directory / "nwl_model.json").is_file():
        return []
    spec = _input_embedding(workspace)
    if spec is None:
        return []
    tokenizer = _tokenizer(directory)
    if tokenizer is None:
        return []
    revision = workspace.revision
    vocabulary_size, width = spec.shape
    special = {token for token, data in tokenizer.get_added_tokens_decoder().items() if data.special}
    unknown = getattr(tokenizer.model, "unk_token", None)
    if unknown is not None:
        special.add(tokenizer.token_to_id(unknown))
    query_ids = _ids(tokenizer, query, special, vocabulary_size, _MAX_TOKENS)
    if not query_ids:
        return []
    candidates = {}
    for example_index in scan.completed:
        row = scan.examples[example_index]
        candidates[example_index] = [
            token for key, budget in (("group", 12), ("prompt", 40), ("target", 12))
            for token in _ids(tokenizer, row[key], special, vocabulary_size, budget)
        ]
    requested = set(query_ids)
    for ids in candidates.values():
        requested.update(ids)
    edited_rows = defaultdict(list)
    for flat, value in workspace._overlay.get(spec.name, {}).items():
        token, column = divmod(flat, width)
        if token in requested:
            edited_rows[token].append((column, value))
    query_vector = _pool(workspace, spec, query_ids, edited_rows)
    suggestions = []
    if query_vector is not None:
        for example_index, ids in candidates.items():
            vector = _pool(workspace, spec, ids, edited_rows)
            if vector is not None:
                cosine = float(np.clip(query_vector @ vector, -1.0, 1.0))
                suggestions.append({"example_index": example_index, "similarity": cosine})
    workspace._ensure_unchanged()
    if workspace.revision != revision:
        raise ValueError("Workspace revision changed during example search.")
    return sorted(suggestions, key=lambda row: (-row["similarity"], row["example_index"]))[:limit]
