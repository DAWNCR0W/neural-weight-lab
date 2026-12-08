"""Deterministic import of user-supplied ARC rows, without network access.

This module does not bundle benchmark questions, download datasets, execute
dataset scripts, or certify caller-supplied source provenance.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import PurePosixPath

from .evaluation import SPLITS, _text
from .multiple_choice import MAX_CHOICES, MAX_EVALUATION_EXAMPLES, validate_multiple_choice

ARC_REPO = "allenai/ai2_arc"
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
ARC_LICENSE = "CC-BY-SA-4.0"
MAX_SOURCE_ROWS = 10_000
MAX_SOURCE_TEXT_BYTES = 32 * 1024 * 1024


def _label(value):
    if type(value) is int:
        value = str(value)
    return _text(value, "ARC choice label", 16)


def _convert_row(row, config, split):
    if not isinstance(row, dict):
        raise ValueError("Every ARC source row must be an object")
    identity = _text(row.get("id"), "ARC source id", 120)
    question = row.get("question")
    if isinstance(question, dict):
        # Original AI2 JSONL: question = {stem, choices:[{label,text}, ...]}.
        stem, options = question.get("stem"), question.get("choices")
    else:
        # HF Parquet: question is text, choices = {label:[...], text:[...]}.
        stem, options = question, row.get("choices")
    stem = _text(stem, "ARC question", 8192)
    if isinstance(options, dict):
        labels, texts = options.get("label"), options.get("text")
        if not isinstance(labels, list) or not isinstance(texts, list) or len(labels) != len(texts):
            raise ValueError("ARC choice labels and texts must be lists of equal length")
    elif isinstance(options, list) and all(isinstance(option, dict) for option in options):
        labels = [option.get("label") for option in options]
        texts = [option.get("text") for option in options]
    else:
        raise ValueError("ARC choices must use the documented original-JSON or HF-row structure")
    if not 2 <= len(labels) <= MAX_CHOICES:
        raise ValueError(f"ARC rows require 2 to {MAX_CHOICES} choices")
    labels = [_label(label) for label in labels]
    if len(set(labels)) != len(labels):
        raise ValueError("ARC choice labels must be unique")
    texts = [_text(text, "ARC choice text", 2047) for text in texts]
    answer_key = _label(row.get("answerKey"))
    if answer_key not in labels:
        raise ValueError(f"ARC answerKey {answer_key!r} is absent from this row's labels")
    return {"id": identity, "prompt": f"Question: {stem}\nAnswer:",
            "choices": [" " + text for text in texts], "answer": labels.index(answer_key),
            "group": config, "split": split}


def import_arc_rows(rows, *, config="ARC-Easy", source_split="test", split="holdout", limit=64,
                    seed=1729, source_file_sha256, source_revision=ARC_REVISION, source_file=None,
                    name=None):
    """Convert and deterministically select a pinned ARC subset from local rows.

    ``source_file_sha256`` is the caller's digest of the source file, not a hash
    recomputed from extracted rows. The independently computed dataset SHA-256
    covers the exact converted examples and source declaration. No filtering by
    model outputs or accuracy occurs; malformed selected rows are not replaced.
    """
    if (not isinstance(config, str) or config not in {"ARC-Easy", "ARC-Challenge"}
            or not isinstance(source_split, str) or source_split not in {"train", "validation", "test"}):
        raise ValueError("Select official ARC-Easy/ARC-Challenge and train/validation/test source splits")
    if split not in SPLITS:
        raise ValueError("Destination split must be edit, validation, or holdout")
    if source_revision != ARC_REVISION:
        raise ValueError(f"This importer is pinned to ARC revision {ARC_REVISION}")
    if not isinstance(source_file_sha256, str) or re.fullmatch(r"[a-f0-9]{64}", source_file_sha256) is None:
        raise ValueError("source_file_sha256 must be the caller-supplied lowercase SHA-256 digest")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Selection seed must be an integer in [0, 2**32)")
    if type(limit) is not int or not 1 <= limit <= MAX_EVALUATION_EXAMPLES:
        raise ValueError(f"Subset limit must be between 1 and {MAX_EVALUATION_EXAMPLES}")
    if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= MAX_SOURCE_ROWS:
        raise ValueError(f"Supply 1 to {MAX_SOURCE_ROWS} extracted ARC source rows")
    if limit > len(rows):
        raise ValueError("Requested subset is larger than the supplied source population")
    if source_file is not None:
        _text(source_file, "Source file path", 512)
        path = PurePosixPath(source_file)
        if path.is_absolute() or ".." in path.parts or "\\" in source_file or ":" in source_file:
            raise ValueError("Source file path must be a relative source-repository path")
    converted, identities, text_bytes = [], set(), 0
    for raw in rows:
        item = _convert_row(raw, config, split)
        if item["id"] in identities:
            raise ValueError(f"Duplicate ARC source id: {item['id']}")
        identities.add(item["id"])
        text_bytes += len(item["prompt"].encode("utf-8")) + sum(len(choice.encode("utf-8")) for choice in item["choices"])
        if text_bytes > MAX_SOURCE_TEXT_BYTES:
            raise ValueError("ARC source text exceeds the 32 MiB importer budget")
        converted.append(item)
    ranked = sorted(converted, key=lambda row: (hashlib.sha256(f"{seed}:{row['id']}".encode("utf-8")).hexdigest(), row["id"]))
    selected = ranked[:limit]
    source = {"dataset": ARC_REPO, "revision": source_revision, "configuration": config,
              "split": source_split, "file_sha256": source_file_sha256, "license": ARC_LICENSE,
              "url": f"https://huggingface.co/datasets/{ARC_REPO}/tree/{source_revision}",
              "formatter": "Question: {question} followed by newline and Answer:; prepend one ASCII space to each unmodified choice. Preserve source choice order; resolve answerKey by exact explicit label.",
              "verification": "Source file digest/revision are caller declarations. This importer receives extracted rows and does not independently read or authenticate the original source file. Base-model pretraining overlap is unknown.",
              "selection": {"method": "ascending SHA-256 of UTF-8 seed:source_id, then source_id; no performance-based filtering",
                            "seed": seed, "population_examples": len(rows), "selected_ids": [row["id"] for row in selected]}}
    if source_file is not None:
        source["file_path"] = source_file
    return validate_multiple_choice({"name": name if name is not None else f"{config} {source_split} · {limit}-example subset",
        "description": "Seeded local ARC subset under the explicit NWL multiple-choice protocol; not a full ARC leaderboard evaluation. Original source attribution and CC-BY-SA-4.0 license are retained in source metadata.",
        "source": source, "examples": selected})
