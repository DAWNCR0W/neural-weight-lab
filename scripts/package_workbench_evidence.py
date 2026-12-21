"""Package the recorded workbench walkthroughs for stable software releases."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import zipfile


LOCALES = ("en", "ko", "ja", "zh-CN", "es")
CHECKPOINT_FILES = {"config.json", "model.safetensors", "tokenizer.json"}
README = """# Workbench example evidence

The five JSON files record the Qwen2.5-1.5B walkthroughs in the localized
README files. Each shows a single weight trial on CPU and its effect on the
next-token prediction for four prompts. The main prompt's top token changes
from 7 to 8. Three comparison prompts keep their original top token, and
their probabilities can still change.

This archive packages the original records. It performs no model runs.
The examples cover one checkpoint and a small set of prompts. Use the
checkpoint file hashes inside each record to identify the model. The SHA-256
values in manifest.json identify the original JSON bytes. No model weights
are included.

To inspect one record, open Weight Studio and choose **Open trial**. Select
the JSON file, review the prompts, then test the value on the open model.
For a separate check of the three source hashes and all five trials, use
`python scripts/verify_workbench_examples.py --model PATH` in the source
distribution with the research extra and sufficient CPU memory. See
`docs/why-edit-this-weight.md` for the runtime limits.

The original scientific workflow artifacts remain with the
[v0.9.0 release](https://github.com/DAWNCR0W/neural-weight-lab/releases/tag/v0.9.0).
"""


def _finite_number(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _token(record):
    token_id, token = record["token_id"], record["token"]
    probability, log_probability = record["probability"], record["log_probability"]
    if (type(token_id) is not int or token_id < 0 or not isinstance(token, str)
            or not _finite_number(probability) or not 0 < probability <= 1
            or not _finite_number(log_probability) or log_probability > 0
            or not math.isclose(math.exp(log_probability), probability, rel_tol=1e-7)):
        raise ValueError("Invalid token or probability")
    return token_id, token, probability


def _score(row, side, target_id):
    snapshot = row[side]
    target = _token(snapshot["target"])
    top = _token(snapshot["top"])
    rank = snapshot["target"]["rank"]
    if (target[:2] != (target_id, "8") or type(rank) is not int or rank < 1
            or target[2] > top[2] or (rank == 1) != (target == top)):
        raise ValueError("Invalid target or rank")
    return target[2], top[:2]


def _validate_trial(trial, locale):
    if (trial["locale"] != locale or trial["model"] != "Qwen2.5-1.5B" or trial["device"] != "cpu"
            or trial["execution_dtype"] != "reference" or trial["method"] != "full_model_replay"
            or trial["tensor"] != "model.embed_tokens.weight"):
        raise ValueError("Unexpected trial identity")
    files = trial["sha256"]
    if (set(files) != CHECKPOINT_FILES
            or any(re.fullmatch(r"[0-9a-f]{64}", digest) is None for digest in files.values())):
        raise ValueError("Invalid checkpoint hashes")
    target_id, indices = trial["target_id"], trial["indices"]
    current, value = trial["current"], trial["value"]
    if (type(target_id) is not int or target_id != 23 or len(indices) != 2 or indices[0] != target_id
            or any(type(index) is not int or index < 0 for index in indices)
            or not _finite_number(current) or not _finite_number(value) or current == value):
        raise ValueError("Invalid weight trial")
    rows = trial["contexts"]
    prompts = [row["prompt"] for row in rows]
    if (len(prompts) != 4 or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts)
            or len(set(prompts)) != 4):
        raise ValueError("Expected one main prompt and three distinct comparison prompts")
    for index, row in enumerate(rows):
        before, top_before = _score(row, "before", target_id)
        after, top_after = _score(row, "after", target_id)
        change = row["target_change"]
        if not _finite_number(change) or not math.isclose(change, after - before, abs_tol=1e-12):
            raise ValueError("Invalid target probability change")
        if index == 0:
            if row["top_changed"] is not True or top_before != (22, "7") or top_after != (target_id, "8"):
                raise ValueError("The main prompt must change from 7 to 8")
        elif row["top_changed"] is not False or top_before != top_after:
            raise ValueError("Comparison prompts must keep their original top token")
    return files


def load_trials(root: Path):
    """Read all five original records and require a common checkpoint."""
    checkpoint = None
    trials = []
    for locale in LOCALES:
        suffix = "" if locale == "en" else f"-{locale}"
        name = f"docs/evidence/qwen-week{suffix}.json"
        data = (root / name).read_bytes()
        try:
            trial = json.loads(data)
            files = _validate_trial(trial, locale)
            if checkpoint is not None and files != checkpoint:
                raise ValueError("Different checkpoint hashes")
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        checkpoint = files
        trials.append((locale, name, data, trial))
    return trials


def build_evidence(root: Path, version: str) -> Path:
    """Verify the example records and atomically write their exact bytes to the release ZIP."""
    if re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", version) is None:
        raise ValueError("Workbench evidence requires a stable release version")
    if tuple(map(int, version.split("."))) < (0, 10, 0):
        raise ValueError("Workbench evidence starts at version 0.10.0")

    records, entries = {}, []
    for locale, name, data, _trial in load_trials(root):
        entries.append({"locale": locale, "path": name, "sha256": hashlib.sha256(data).hexdigest()})
        records[name] = data

    manifest = {"release_version": version, "scope": "workbench examples", "records": entries}
    dist = root / "dist"
    dist.mkdir(exist_ok=True)
    output = dist / f"neural_weight_lab-{version}-reference-evidence.zip"
    with tempfile.TemporaryDirectory(dir=dist) as directory:
        temporary = Path(directory) / output.name
        with zipfile.ZipFile(temporary, "w") as archive:
            records["README.md"] = README.encode("utf-8")
            records["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
            for name, data in sorted(records.items()):
                archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
        os.replace(temporary, output)
    return output
