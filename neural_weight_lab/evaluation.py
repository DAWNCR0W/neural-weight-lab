"""Explicit holdout protocols and paired, reversible checkpoint comparisons.

These functions run under the application's model lock. They never apply an
edit, silently truncate an example, execute generated code, or infer a task's
semantics from its user-supplied group label.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
from importlib import metadata
import json
import math
import platform
import time
import unicodedata
from typing import Callable

import numpy as np

from .runtime import _torch

DATASET_SCHEMA = "nwl-evaluation-dataset-v1"
REPORT_SCHEMA = "nwl-evaluation-report-v1"
MAX_DATASET_EXAMPLES = 1024
MAX_EVALUATION_EXAMPLES = 256
MAX_DATASET_BYTES = 2 * 1024 * 1024
MAX_PARTIAL_RESULT_BYTES = 8 * 1024 * 1024 - 64 * 1024
SPLITS = ("edit", "validation", "holdout")
METRICS = ("exact_match", "normalized_exact_match", "token_f1", "mean_target_logprob")
CancelCheck = Callable[[], None] | None


def _partial_json(value):
    """Copy only finite JSON evidence within the job persistence budget."""
    chunks, size = [], 0
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for chunk in encoder.iterencode(value):
        encoded = chunk.encode("utf-8")
        size += len(encoded)
        if size > MAX_PARTIAL_RESULT_BYTES:
            raise ValueError("Partial evidence exceeds the bounded retention budget")
        chunks.append(encoded)
    return json.loads(b"".join(chunks))


def _partial_result(report, phase, error):
    """Retain observed values without promoting an interrupted run to success.

    The normal path preserves every supplied field. If that evidence cannot be
    serialized within the fixed budget, retain whole fields and whole example
    rows where possible and explicitly identify every omitted field or row.
    """
    from .jobs import JobCancelled

    status = "cancelled" if isinstance(error, (JobCancelled, KeyboardInterrupt, InterruptedError)) else "failed"
    header = {"schema": report["schema"], "status": status, "phase": phase, "aggregate": None,
              "error": {"type": type(error).__name__, "message": str(error)[:2048]}}
    try:
        return _partial_json({**report, **header})
    except (ValueError, TypeError, OverflowError, RecursionError):
        pass
    keys = [key for key in report if key not in header]
    retained = {**header, "partial_result_truncated": True, "omitted_fields": list(keys)}
    priority = ("baseline", "current", "generation", "chat_template_generation", "restoration",
                "failure_cleanup", "incomplete_example", "examples")
    ordered = [key for key in priority if key in keys] + [key for key in keys if key not in priority]
    for key in ordered:
        value = report[key]
        candidate = {**retained, key: value,
                     "omitted_fields": [name for name in retained["omitted_fields"] if name != key]}
        try:
            retained = _partial_json(candidate)
            continue
        except (ValueError, TypeError, OverflowError, RecursionError):
            pass
        if key == "examples" and isinstance(value, list):
            candidate[key] = []
            candidate["partial_example_counts"] = {"observed": len(value), "omitted": len(value)}
            try:
                retained = _partial_json(candidate)
            except (ValueError, TypeError, OverflowError, RecursionError):
                continue
            for row in value:
                trial = {**retained, key: [*retained[key], row],
                         "partial_example_counts": {"observed": len(value), "omitted": len(value) - len(retained[key]) - 1}}
                try:
                    retained = _partial_json(trial)
                except (ValueError, TypeError, OverflowError, RecursionError):
                    break
            continue
        rows = value.get("examples") if isinstance(value, dict) else None
        if not isinstance(rows, list):
            continue
        summary = {"status": status, "aggregate": None, "examples": [],
                   "observed_example_count": len(rows), "omitted_example_count": len(rows)}
        candidate[key] = summary
        try:
            retained = _partial_json(candidate)
        except (ValueError, TypeError, OverflowError, RecursionError):
            continue
        for row in rows:
            trial = {**summary, "examples": [*summary["examples"], row],
                     "omitted_example_count": summary["omitted_example_count"] - 1}
            try:
                retained = _partial_json({**retained, key: trial})
                summary = retained[key]
            except (ValueError, TypeError, OverflowError, RecursionError):
                break
    return _partial_json(retained)


def normalized_text(text: str) -> str:
    """Language-neutral normalization; punctuation and articles are retained."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def _loads(text):
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def _text(value, name, maximum, *, empty=False):
    if not isinstance(value, str) or len(value) > maximum or (not empty and not value):
        raise ValueError(f"{name} must be a {'possibly empty ' if empty else 'nonempty '}string of at most {maximum} characters")
    return value


def parse_dataset(data: str | list[dict] | dict) -> dict:
    """Validate JSON/JSONL/list records and reject detectable split leakage.

    ``split`` is explicit, never assigned by row order. Normalized duplicate
    prompt/target pairs are rejected even within a split. The same normalized
    prompt cannot occur twice, including with different answers; use references
    on one example instead of treating correlated repetitions as observations.
    This checks this dataset only, not unknown model pretraining data.
    Raw text and the normalized semantic payload have independent size limits;
    regenerated hashes/counts/check metadata do not count toward the latter.
    """
    if isinstance(data, str):
        if len(data.encode("utf-8")) > MAX_DATASET_BYTES:
            raise ValueError(f"Evaluation dataset exceeds the {MAX_DATASET_BYTES / (1024 * 1024):g} MiB limit")
        text = data.strip()
        if not text:
            raise ValueError("Evaluation dataset is empty")
        try:
            data = _loads(text)
        except json.JSONDecodeError:
            data = [_loads(line) for line in text.splitlines() if line.strip()]
    # Validate all supplied values, including metadata that will be regenerated.
    try:
        json.dumps(data, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Dataset must contain finite JSON values") from exc
    if isinstance(data, list):
        data = {"examples": data}
    elif isinstance(data, dict) and "prompt" in data:
        data = {"examples": [data]}
    if not isinstance(data, dict):
        raise ValueError("Dataset must be a JSON object, array, or JSONL records")
    allowed = {"schema", "name", "description", "examples", "dataset_sha256", "split_counts", "leakage_checks"}
    if set(data) - allowed:
        raise ValueError(f"Unknown dataset fields: {', '.join(sorted(set(data) - allowed))}")
    if data.get("schema", DATASET_SCHEMA) != DATASET_SCHEMA:
        raise ValueError("Unsupported evaluation dataset schema")
    raw = data.get("examples")
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_DATASET_EXAMPLES:
        raise ValueError(f"Dataset requires 1 to {MAX_DATASET_EXAMPLES} examples")
    examples, ids, pairs, prompts = [], set(), {}, {}
    counts = {split: 0 for split in SPLITS}
    for position, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset record {position + 1} must be an object")
        if set(item) - {"id", "prompt", "target", "answers", "group", "split"}:
            raise ValueError(f"Unknown fields in dataset record {position + 1}")
        identity = _text(item.get("id", f"example-{position + 1:04d}"), "Example id", 120)
        if identity in ids:
            raise ValueError(f"Duplicate example id: {identity}")
        ids.add(identity)
        prompt = _text(item.get("prompt"), "Prompt", 8192, empty=True)
        target = _text(item.get("target"), "Target", 2048)
        if len(prompt) + len(target) > 8192:
            raise ValueError("Prompt plus target exceeds 8192 characters")
        split = item.get("split")
        if not isinstance(split, str) or split not in SPLITS:
            raise ValueError(f"Example {identity} requires an explicit edit, validation, or holdout split")
        group = _text(item.get("group", "default"), "Group", 80)
        answers = item.get("answers", [target])
        if not isinstance(answers, list) or not 1 <= len(answers) <= 16:
            raise ValueError("Answers must contain 1 to 16 reference strings")
        answers = [_text(answer, "Reference answer", 2048, empty=True) for answer in answers]
        if target not in answers:
            raise ValueError("Reference answers must include the target used for log-probability scoring")
        if len(set(answers)) != len(answers):
            raise ValueError("Reference answers must be unique")
        pair = (normalized_text(prompt), normalized_text(target))
        if pair in pairs:
            raise ValueError(f"Duplicate normalized prompt/target: {pairs[pair]} and {identity}")
        pairs[pair] = identity
        if pair[0] in prompts:
            if prompts[pair[0]][0] != split:
                raise ValueError(f"Cross-split prompt overlap: {prompts[pair[0]][1]} and {identity}")
            raise ValueError(f"Repeated normalized prompt: {prompts[pair[0]][1]} and {identity}; put alternative answers in one record")
        prompts[pair[0]] = (split, identity)
        counts[split] += 1
        examples.append({"id": identity, "prompt": prompt, "target": target, "answers": answers,
                         "group": group, "split": split})
    result = {"schema": DATASET_SCHEMA, "name": _text(data.get("name", "Local evaluation"), "Dataset name", 160),
              "description": _text(data.get("description", ""), "Dataset description", 2048, empty=True),
              "examples": examples}
    canonical = json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    # Check after defaults are filled, but before derived metadata is added.
    # A returned canonical object therefore passes this same budget on reparse.
    if len(canonical) > MAX_DATASET_BYTES:
        raise ValueError(f"Normalized evaluation dataset exceeds the {MAX_DATASET_BYTES / (1024 * 1024):g} MiB limit")
    result["dataset_sha256"] = hashlib.sha256(canonical).hexdigest()
    result["split_counts"] = counts
    result["leakage_checks"] = {
        "duplicate_prompt_target_pairs": 0, "repeated_normalized_prompts": 0, "cross_split_prompt_collisions": 0,
        "normalization": "Unicode NFKC, casefold, whitespace collapse; punctuation retained",
        "scope": "Only the supplied dataset; no claim about paraphrases or unknown pretraining corpora",
    }
    return result


def answer_metrics(prediction: str, references: list[str]) -> dict:
    """Exact/normalized equality and multiset F1 of normalized whitespace tokens."""
    if not isinstance(prediction, str) or not isinstance(references, list) or not references or any(not isinstance(x, str) for x in references):
        raise ValueError("Answer metrics require a string prediction and nonempty string reference list")
    normalized = normalized_text(prediction)
    predicted_tokens = Counter(normalized.split())
    f1_values = []
    for reference in references:
        expected = Counter(normalized_text(reference).split())
        predicted_count, expected_count = sum(predicted_tokens.values()), sum(expected.values())
        overlap = sum((predicted_tokens & expected).values())
        f1_values.append(2.0 * overlap / (predicted_count + expected_count) if predicted_count + expected_count else 1.0)
    return {"exact_match": float(prediction in references),
            "normalized_exact_match": float(any(normalized == normalized_text(x) for x in references)),
            "token_f1": max(f1_values)}


def generation_diagnostics(rows):
    """Describe recorded termination separately from unchanged answer scores.

    An observed EOS/declared stop says why decoding stopped, not whether the
    answer is semantically complete. Older records without a recognized reason
    remain unknown, even when their returned string matches a reference.
    """
    reasons = {key: 0 for key in ("eos", "stop_sequence", "length", "unknown")}
    matches = {metric: {key: 0 for key in ("observed_stop", "length_limit", "unknown")}
               for metric in ("exact_match", "normalized_exact_match")}
    for row in rows:
        reason = _stop_reason(row)
        reasons[reason] += 1
        category = "observed_stop" if reason in ("eos", "stop_sequence") else "length_limit" if reason == "length" else "unknown"
        for metric in matches:
            if row.get("metrics", {}).get(metric) == 1:
                matches[metric][category] += 1
    return {"schema": "nwl-generation-diagnostics-v1", "examples": sum(reasons.values()),
            "stop_reasons": reasons, "observed_stop_count": reasons["eos"] + reasons["stop_sequence"],
            "length_limit_count": reasons["length"], "unknown_stop_count": reasons["unknown"],
            "matching_answers": matches,
            "interpretation": "Answer scores compare the entire returned string and are unchanged. An observed EOS or declared stop does not prove semantic completeness or correctness. A token limit leaves further generation unobserved, even when the returned string matches. Missing or unrecognized termination metadata remains unknown."}


def _stop_reason(row):
    reason = row.get("stop_reason")
    return reason if isinstance(reason, str) and reason in {"eos", "stop_sequence", "length"} else "unknown"


def paired_generation_diagnostics(before, after):
    """Pair explicit example IDs; count changes without another model call."""
    def indexed(rows):
        if any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in rows):
            raise ValueError("Generation diagnostics require explicit example IDs")
        result = {row["id"]: row for row in rows}
        if len(result) != len(rows):
            raise ValueError("Generation diagnostics require unique example IDs")
        return result
    original, current = indexed(before), indexed(after)
    if set(original) != set(current):
        raise ValueError("Generation diagnostics require the same paired example IDs")
    reasons = ("eos", "stop_sequence", "length", "unknown")
    transitions = {old: {new: 0 for new in reasons} for old in reasons}
    changed_answers = changed_normalized = unknown_answers = score_up_match_down = 0
    for identity, old in original.items():
        new = current[identity]
        transitions[_stop_reason(old)][_stop_reason(new)] += 1
        if isinstance(old.get("completion"), str) and isinstance(new.get("completion"), str):
            changed_answers += old["completion"] != new["completion"]
            changed_normalized += normalized_text(old["completion"]) != normalized_text(new["completion"])
        else:
            unknown_answers += 1
        old_metrics, new_metrics = old.get("metrics", {}), new.get("metrics", {})
        old_score, new_score = (metrics.get("mean_target_logprob") for metrics in (old_metrics, new_metrics))
        if (all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                for value in (old_score, new_score))
                and new_score > old_score and old_metrics.get("normalized_exact_match") == 1
                and new_metrics.get("normalized_exact_match") == 0):
            score_up_match_down += 1
    return {"schema": "nwl-paired-generation-diagnostics-v1", "answer_pairs": len(original),
            "baseline": generation_diagnostics(before), "current": generation_diagnostics(after),
            "stop_reason_transitions": transitions,
            "observed_stop_to_length_limit": sum(transitions[reason]["length"] for reason in ("eos", "stop_sequence")),
            "length_limit_to_observed_stop": sum(transitions["length"][reason] for reason in ("eos", "stop_sequence")),
            "unknown_stop_pairs": sum(value for old, row in transitions.items() for new, value in row.items()
                                      if old == "unknown" or new == "unknown"),
            "changed_returned_strings": changed_answers, "changed_normalized_strings": changed_normalized,
            "unknown_completion_pairs": unknown_answers, "target_score_up_match_down": score_up_match_down,
            "interpretation": "Descriptive paired answer observations, not additional independent samples or a new accuracy metric. Unknown termination is never inferred to be complete. Increased target likelihood can coexist with a generated-answer regression."}


def _check(check_cancel: CancelCheck):
    if check_cancel is not None:
        check_cancel()


def _generation_protocol(max_new_tokens, stop):
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 128:
        raise ValueError("max_new_tokens must be between 1 and 128")
    if stop is None:
        stop = ["\n"]
    if not isinstance(stop, list) or len(stop) > 16 or any(not isinstance(x, str) or not 1 <= len(x) <= 128 for x in stop):
        raise ValueError("Stop sequences must be a list of at most 16 nonempty strings, each at most 128 characters")
    return {"decoding": "greedy", "max_new_tokens": max_new_tokens, "stop": list(stop),
            "normalization": "NFKC + casefold + whitespace collapse; punctuation and articles retained",
            "token_f1": "Multiset overlap of normalized whitespace tokens; not model-token or language-specific segmentation",
            "reference_reduction": "Maximum answer metric across references; log probability uses target only",
            "truncation": "None; overlong prompts or targets are rejected",
            "generation_seed": None, "seed_scope": "Greedy decoding does not sample; bootstrap seed controls only resampling"}


def greedy_generate(runtime, prompt: str, *, max_new_tokens=32, stop=None, check_cancel: CancelCheck = None) -> dict:
    """Greedy decoding with explicit text stopping and cooperative cancellation."""
    protocol = _generation_protocol(max_new_tokens, stop)
    _text(prompt, "Prompt", 8192, empty=True)
    _check(check_cancel)
    runtime._ensure_model()
    torch = _torch()
    ids = runtime._encode(prompt) or [runtime._bos()]
    if len(ids) + max_new_tokens > runtime._context_limit():
        raise ValueError("Prompt plus requested generation exceeds the research context limit")
    eos_ids = runtime._eos_ids()
    generated, completion, reason, matched, decoded_tokens = [], "", "length", None, 0
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                _check(check_cancel)
                logits = runtime._logits(torch.tensor([ids], dtype=torch.long, device=runtime._device))[0, -1]
                if not torch.isfinite(logits).all():
                    raise ValueError("Model produced non-finite generation logits")
                token = int(logits.argmax())
                generated.append(token)
                ids.append(token)
                completion = runtime._decode(generated)
                decoded_tokens = len(generated)
                hits = [(completion.find(marker), marker) for marker in protocol["stop"] if marker in completion]
                if hits:
                    cut, matched = min(hits, key=lambda item: item[0])
                    completion, reason = completion[:cut], "stop_sequence"
                    break
                if token in eos_ids:
                    reason = "eos"
                    break
    except BaseException as exc:
        exc.partial_result = _partial_result({"schema": "nwl-generation-partial-v1", "protocol": protocol,
            "completion": completion, "generated_token_ids": generated, "generated_tokens": len(generated),
            "decoded_tokens": decoded_tokens, "stop_reason": None, "matched_stop": None,
            "scope": "Observed prefix only; generation did not complete and no termination reason is inferred."},
            "generation", exc)
        raise
    return {"completion": completion, "generated_tokens": len(generated), "stop_reason": reason, "matched_stop": matched}


@contextmanager
def _checkpoint_baseline(runtime, patch, restoration=None):
    """Restore patch coordinates in loaded tensors only, including shared storage.

    Every saved value is captured before *any* write. Duplicate storage aliases
    must agree on their original value. This also supports edited float buffers.
    """
    if restoration is not None:
        restoration.update(initialized=False, restored=None)
    torch = _torch()
    state = runtime._checkpoint_state()
    grouped, originals, changes = defaultdict(list), {}, []
    for entry in patch["edits"]:
        name = entry["tensor"]
        if name not in state:
            raise ValueError(f"Edited tensor {name} is absent from the executable model")
        value = state[name]
        indices = tuple(entry["indices"])
        old = entry["old"]
        if not isinstance(old, (float, int)) or not math.isfinite(old):
            raise ValueError("Baseline comparison requires finite original checkpoint values")
        if len(indices) != value.ndim or any(type(i) is not int or i < 0 or i >= size for i, size in zip(indices, value.shape)):
            raise ValueError("Invalid baseline patch coordinate")
        offset = value.storage_offset() + sum(i * stride for i, stride in zip(indices, value.stride()))
        key = (value.untyped_storage().data_ptr(), offset, value.dtype)
        if key in originals and originals[key] != old:
            raise ValueError("Tied checkpoint aliases disagree on their baseline value")
        originals[key] = old
        grouped[name].append((indices, old))
    for name, entries in grouped.items():
        value = state[name]
        if value.ndim:
            index = tuple(torch.tensor([item[0][axis] for item in entries], dtype=torch.long, device=value.device)
                          for axis in range(value.ndim))
            before = value[index].clone()
            original = torch.tensor([item[1] for item in entries], dtype=value.dtype, device=value.device)
        else:
            index, before = (), value.clone()
            original = torch.tensor(entries[0][1], dtype=value.dtype, device=value.device)
        changes.append((value, index, before, original))
    failure = None
    try:
        if restoration is not None:
            restoration["initialized"] = True
        with torch.no_grad():
            for value, index, _before, original in changes:
                value[index] = original
        yield
    except BaseException as exc:
        failure = exc
        raise
    finally:
        cleanup_error = None
        try:
            with torch.no_grad():
                for value, index, before, _original in reversed(changes):
                    try:
                        value[index] = before
                    except BaseException as exc:
                        if cleanup_error is None:
                            cleanup_error = exc
            if restoration is not None:
                restoration["restored"] = (cleanup_error is None
                    and all(torch.equal(value[index], before) for value, index, before, _ in changes))
                if not restoration["restored"] and cleanup_error is None:
                    cleanup_error = ValueError("Temporary original-checkpoint coordinates were not restored")
        except BaseException as exc:
            cleanup_error = exc
        if cleanup_error is not None:
            detail = {"type": type(cleanup_error).__name__, "message": str(cleanup_error)[:2048]}
            if restoration is not None:
                restoration.update(restored=False, error=detail)
            if failure is None:
                raise cleanup_error
            # Keep the observed rows attached to the original interruption.
            # The separate cleanup outcome must never claim restoration.
            failure.baseline_restoration_error = detail


def _aggregate(rows):
    return {"examples": len(rows), **{metric: math.fsum(row["metrics"][metric] / len(rows) for row in rows) for metric in METRICS}}


def _run(runtime, examples, protocol, check_cancel, revision):
    torch = _torch()
    started, rows = time.perf_counter(), []
    pending, phase = None, "before_score"
    try:
        with torch.no_grad():
            for example in examples:
                pending = {key: example[key] for key in ("id", "group", "split", "prompt", "target", "answers")}
                phase = "before_score"
                _check(check_cancel)
                if runtime.revision != revision:
                    raise ValueError("Workspace changed during evaluation; serialize model operations")
                phase = "target_score"
                score, target_tokens = runtime._score(example["prompt"], example["target"])
                pending.update(mean_target_logprob=float(score), target_tokens=target_tokens)
                phase = "generation"
                generated = greedy_generate(runtime, example["prompt"], max_new_tokens=protocol["max_new_tokens"],
                                            stop=protocol["stop"], check_cancel=check_cancel)
                pending.update(generated)
                phase = "answer_metrics"
                metrics = answer_metrics(generated["completion"], example["answers"])
                metrics["mean_target_logprob"] = float(score)
                rows.append({"id": example["id"], "group": example["group"], "split": example["split"],
                             "prompt": example["prompt"], "target": example["target"], "answers": example["answers"],
                             **generated, "target_tokens": target_tokens, "metrics": metrics})
                pending = None
        phase = "aggregate"
        groups = {group: _aggregate([row for row in rows if row["group"] == group]) for group in sorted({row["group"] for row in rows})}
        return {"aggregate": _aggregate(rows), "groups": groups, "examples": rows,
                "generation_diagnostics": generation_diagnostics(rows),
                "cost": {"elapsed_seconds": time.perf_counter() - started,
                         "generated_tokens": sum(row["generated_tokens"] for row in rows),
                         "target_tokens": sum(row["target_tokens"] for row in rows),
                         "model_forward_calls": sum(row["generated_tokens"] + 1 for row in rows)}}
    except BaseException as exc:
        if pending is not None and isinstance(getattr(exc, "partial_result", None), dict):
            pending["interrupted_operation"] = exc.partial_result
        exc.partial_result = _partial_result({"schema": "nwl-evaluation-pass-partial-v1", "revision": revision,
            "planned_examples": len(examples), "completed_examples": len(rows), "examples": rows,
            "incomplete_example": pending, "groups": None, "generation_diagnostics": None,
            "cost": {"elapsed_seconds": time.perf_counter() - started,
                     "completed_generated_tokens": sum(row["generated_tokens"] for row in rows),
                     "completed_target_tokens": sum(row["target_tokens"] for row in rows)},
            "scope": "Completed rows and any observed part of the interrupted row; no complete-pass aggregate."}, phase, exc)
        raise


def paired_bootstrap(differences, *, samples=1000, seed=1729, confidence=0.95):
    """Percentile interval for a mean of paired example deltas, not a p-value."""
    if type(samples) is not int or not 100 <= samples <= 5000:
        raise ValueError("bootstrap_samples must be between 100 and 5000")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Bootstrap seed must be an integer in [0, 2**32)")
    if isinstance(confidence, bool) or not isinstance(confidence, (float, int)) or not 0.8 <= confidence <= 0.99:
        raise ValueError("Bootstrap confidence must be in [0.8, 0.99]")
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or not 1 <= values.size <= MAX_EVALUATION_EXAMPLES or not np.isfinite(values).all():
        raise ValueError("Bootstrap needs 1 to 256 finite paired differences")
    result = {"method": "paired example percentile bootstrap", "confidence": float(confidence), "samples": samples,
              "seed": seed, "example_count": int(values.size), "mean_delta": math.fsum(float(v) / values.size for v in values), "interval": None,
              "assumption": "Supplied examples are representative independent sampling units; no multiplicity correction"}
    if values.size < 2:
        return {**result, "status": "insufficient_examples", "warning": "One example cannot estimate between-example uncertainty"}
    rng = np.random.Generator(np.random.PCG64(seed))
    # At most 5000 * 256 indices, independent of model size.
    means = (values[rng.integers(0, values.size, size=(samples, values.size))] / values.size).sum(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    if not math.isfinite(low) or not math.isfinite(high):
        raise ValueError("Bootstrap interval exceeds finite float64 range; rescale the intervention")
    warnings = []
    if values.size < 20:
        warnings.append("Small sample: percentile intervals can be unstable and must not be read as capability guarantees")
    if np.all(values == values[0]):
        warnings.append("All observed deltas are equal; the degenerate interval does not establish zero population uncertainty")
    return {**result, "interval": [float(low), float(high)], "status": "estimated", "warnings": warnings}


def _difference(before, after, *, samples, seed):
    old = {row["id"]: row for row in before["examples"]}
    rows = [{"id": row["id"], "group": row["group"],
             "metrics": {key: row["metrics"][key] - old[row["id"]]["metrics"][key] for key in METRICS}}
            for row in after["examples"]]
    if any(not math.isfinite(value) for row in rows for value in row["metrics"].values()):
        raise ValueError("Evaluation differences exceed finite float64 range; rescale the intervention")
    def summary(selected):
        aggregate = _aggregate(selected)
        return {**aggregate, "worst_example_delta": {metric: min(row["metrics"][metric] for row in selected) for metric in METRICS},
                "regressed_examples": {metric: sum(row["metrics"][metric] < 0 for row in selected) for metric in METRICS},
                "improved_examples": {metric: sum(row["metrics"][metric] > 0 for row in selected) for metric in METRICS},
                "confidence_intervals": {metric: paired_bootstrap([row["metrics"][metric] for row in selected],
                                                                 samples=samples, seed=seed) for metric in METRICS}}
    return {"aggregate": summary(rows),
            "groups": {group: summary([row for row in rows if row["group"] == group]) for group in sorted(after["groups"])},
            "examples": rows, "direction": "current minus original checkpoint; higher is better for all reported metrics",
            "generation_diagnostics": paired_generation_diagnostics(before["examples"], after["examples"])}


def _prepare(runtime, dataset, split, max_new_tokens, stop, check_cancel):
    dataset = parse_dataset(dataset)
    if split not in SPLITS:
        raise ValueError("Evaluation split must be edit, validation, or holdout")
    examples = [item for item in dataset["examples"] if item["split"] == split]
    if not 1 <= len(examples) <= MAX_EVALUATION_EXAMPLES:
        raise ValueError(f"Selected split requires 1 to {MAX_EVALUATION_EXAMPLES} examples")
    protocol = _generation_protocol(max_new_tokens, stop)
    _check(check_cancel)
    runtime._ensure_model()
    protocol["eos_token_ids"] = sorted(runtime._eos_ids())
    protocol["eos_selection"] = "First nonempty native EOS setting: generation_config, model config, tokenizer; all IDs in that setting terminate generation"
    patch = runtime.workspace.patch()
    # Validate all sequence budgets before changing the executable model.
    for example in examples:
        prompt_length = len(runtime._encode(example["prompt"])) or 1
        target_length = len(runtime._encode(example["target"]))
        if not target_length or prompt_length + max(max_new_tokens, target_length) > runtime._context_limit():
            raise ValueError(f"Example {example['id']} exceeds the research token budget or has an empty target encoding")
    warnings = []
    if split != "holdout":
        warnings.append("This run uses a tuning split and is not an independent holdout evaluation")
    if len(examples) < 20:
        warnings.append("Fewer than 20 examples: report individual outcomes and avoid broad capability conclusions")
    corpus = (runtime._config or {}).get("training_corpus", "")
    contaminated = [item["id"] for item in examples if corpus and item["prompt"] + item["target"] in corpus]
    if contaminated:
        warnings.append("Some selected examples occur literally in the disclosed demo training corpus; the holdout label does not remove training contamination")
    storages = {value.untyped_storage().data_ptr(): value.untyped_storage().nbytes() for value in runtime.model.state_dict().values()}
    patch_identity = {key: value for key, value in patch.items() if key != "created_at"}
    patch_digest = hashlib.sha256(json.dumps(patch_identity, sort_keys=True, ensure_ascii=False,
                                            allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    versions = {"python": platform.python_version(), "numpy": np.__version__, "torch": _torch().__version__}
    if runtime._backend == "transformers":
        for package in ("transformers", "tokenizers"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = None
    report = {"schema": REPORT_SCHEMA, "revision": runtime.revision, "dataset_sha256": dataset["dataset_sha256"],
              "dataset_name": dataset["name"], "split": split, "split_counts": dataset["split_counts"],
              "base_fingerprint": patch["base"], "active_edit_count": len(patch["edits"]), "active_patch_sha256": patch_digest,
              "leakage_checks": dataset["leakage_checks"], "known_demo_training_overlap": contaminated,
              "protocol": protocol, "runtime": runtime.provenance(), "warnings": warnings,
              "resources": {"model_storage_bytes": sum(storages.values()), "scope": "Loaded model tensor storage only; excludes activations, allocator reservations, and process overhead"},
              "versions": versions,
              "interpretation": "Empirical results on this named dataset/protocol. Split checks and bootstrap intervals are not semantic or global preservation guarantees."}
    return examples, protocol, patch, report


def evaluate_dataset(runtime, dataset: str | list[dict] | dict, *, split="holdout", max_new_tokens=32,
                     stop=None, check_cancel: CancelCheck = None) -> dict:
    """Measure active weights on one explicit split; no candidate selection."""
    examples, protocol, _patch, report = _prepare(runtime, dataset, split, max_new_tokens, stop, check_cancel)
    phase = "current"
    try:
        report["current"] = _run(runtime, examples, protocol, check_cancel, report["revision"])
        phase = "verification"
        runtime._check_provenance()
        runtime.workspace._ensure_unchanged()
        if runtime.revision != report["revision"]:
            raise ValueError("Workspace changed during evaluation")
        return report
    except BaseException as exc:
        if phase == "current" and isinstance(getattr(exc, "partial_result", None), dict):
            report["current"] = exc.partial_result
        exc.partial_result = _partial_result(report, phase, exc)
        raise


def compare_evaluation(runtime, dataset: str | list[dict] | dict, *, split="holdout", max_new_tokens=32,
                       stop=None, bootstrap_samples=1000, seed=1729, check_cancel: CancelCheck = None) -> dict:
    """Compare the immutable source checkpoint with the current sparse edits.

    Baseline execution changes only loaded tensor coordinates inside a finally
    block. The workspace, revision, undo history, and source files are untouched.
    """
    paired_bootstrap([0.0], samples=bootstrap_samples, seed=seed)  # Validate before inference.
    examples, protocol, patch, report = _prepare(runtime, dataset, split, max_new_tokens, stop, check_cancel)
    report["protocol"].update(bootstrap_samples=bootstrap_samples, bootstrap_seed=seed, bootstrap_confidence=0.95)
    restoration, phase = {}, "baseline"
    try:
        with _checkpoint_baseline(runtime, patch, restoration):
            report["baseline"] = _run(runtime, examples, protocol, check_cancel, report["revision"])
        phase = "current"
        _check(check_cancel)
        report["current"] = _run(runtime, examples, protocol, check_cancel, report["revision"])
        phase = "verification"
        runtime._check_provenance()
        runtime.workspace._ensure_unchanged()
        if runtime.revision != report["revision"]:
            raise ValueError("Workspace changed during evaluation")
        phase = "difference"
        report.update(difference=_difference(report["baseline"], report["current"], samples=bootstrap_samples, seed=seed),
                      comparison="Original checkpoint versus active workspace overlay, measured with the same protocol")
        return report
    except BaseException as exc:
        partial = getattr(exc, "partial_result", None)
        if phase in {"baseline", "current"} and isinstance(partial, dict):
            report[phase] = partial
        report["restoration"] = {"baseline_coordinates": restoration,
            "scope": "Restoration of temporary original-checkpoint coordinates; the caller's active overlay remains applied."}
        exc.partial_result = _partial_result(report, phase, exc)
        raise
