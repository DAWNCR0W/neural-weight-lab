"""Find measured coordinates in bounded, saved influence reports."""
from __future__ import annotations

import heapq
import json
import re


MAX_HISTORY_QUERY = 256
MAX_HISTORY_HITS = 100
MAX_HISTORY_RECORDS = 128
MAX_HISTORY_BYTES = 32 * 1024 * 1024
MAX_HISTORY_RECORD_BYTES = 16 * 1024 * 1024
MAX_REPORT_WEIGHTS = 32
MAX_REPORT_EXAMPLES = 128
_MAX_SAFE_INTEGER = 2**53 - 1
_RECORD_ID = re.compile(r"[a-f0-9]{32}")


def _text(value, limit):
    return value[:limit] if isinstance(value, str) else ""


def _text_key(value):
    return " ".join(value.casefold().split())


def _coordinate_key(value):
    """Use the same coordinate spelling with or without spaces after commas."""
    return re.sub(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]",
                  lambda match: "[" + re.sub(r"\s+", "", match[1]) + "]", value)


def _is_index(value):
    return type(value) is int and 0 <= value <= _MAX_SAFE_INTEGER


def _current_context(lab):
    workspace = lab.workspace
    return lab.session_id, workspace.revision if workspace is not None else None


def _is_current(summary, context):
    session, revision = context
    return (session is not None and revision is not None
            and (summary.get("session_id"), summary.get("model_revision")) == (session, revision))


def _common_fields(report, checkpoint, terms):
    examples = report.get("examples")
    fields = []
    if isinstance(examples, list):
        for example in examples[:MAX_REPORT_EXAMPLES]:
            if isinstance(example, dict):
                fields.extend(_text_key(_text(example.get(field), 8192))
                              for field in ("prompt", "target", "group"))
    checkpoint_key = _text_key(checkpoint)
    return {
        term: 2 if term in checkpoint_key else int(any(term in field for field in fields))
        for term in terms
    }


def _hit(summary, weight, index, is_current):
    if not isinstance(weight, dict):
        return None
    tensor = _text(weight.get("tensor"), 2048)
    indices = weight.get("indices")
    if not tensor or not isinstance(indices, list) or len(indices) > 8 or not all(map(_is_index, indices)):
        return None
    profile = weight.get("profile")
    profile = profile if isinstance(profile, dict) else {}
    groups = profile.get("groups")
    labels = {}
    if isinstance(groups, list):
        for group in groups[:MAX_REPORT_EXAMPLES]:
            if isinstance(group, dict) and (label := _text(group.get("group"), 128)):
                labels.setdefault(label, None)
    peak = profile.get("peak_tv")
    if type(peak) not in (int, float) or not 0 <= peak <= 1:
        peak = None
    flips = profile.get("top_changes")
    if not _is_index(flips):
        flips = None
    return {
        "id": summary["id"],
        "created_at": _text(summary.get("created_at"), 64),
        "checkpoint": _text(summary.get("checkpoint"), 4096),
        "session_id": _text(summary.get("session_id"), 128),
        "model_revision": summary.get("model_revision") if _is_index(summary.get("model_revision")) else None,
        "coordinate_index": index,
        "tensor": tensor,
        "indices": indices,
        "summary": _text(profile.get("summary"), 1024),
        "groups": list(labels),
        "peak_tv": peak,
        "top_changes": flips,
        "current": is_current,
    }


def _token_terms(weight):
    """Only index reported token changes and known direct connections."""
    connection = weight.get("connection")
    if isinstance(connection, dict):
        yield _text_key(_text(connection.get("token"), 256))
    for test in ("zero", "plus", "minus"):
        measure = weight.get(test)
        observations = measure.get("observations") if isinstance(measure, dict) else None
        if not isinstance(observations, list):
            continue
        for observation in observations[:MAX_REPORT_EXAMPLES]:
            if not isinstance(observation, dict):
                continue
            changes = observation.get("token_changes")
            if isinstance(changes, list):
                for change in changes[:4]:
                    if isinstance(change, dict):
                        yield _text_key(_text(change.get("text"), 256))


def _relevance(hit, search_key, terms, common, weight):
    coordinate = _text_key(hit["tensor"]) + "[" + ",".join(map(str, hit["indices"])) + "]"
    groups = [_text_key(group) for group in hit["groups"]]
    explanation = _text_key(hit["summary"])
    score = 10 if search_key == coordinate else 0
    tokens = set(_token_terms(weight)) if terms else set()
    for term in terms:
        if term in coordinate:
            score += 8
        elif term in explanation or any(term in group for group in groups):
            score += 4
        elif term in tokens:
            score += 3
        elif common[term]:
            score += common[term]
        else:
            return None
    return score


def search_history(lab, query="", *, limit=30, current_only=False, matches_record=None, coordinate=None):
    """Rank matching coordinates by text relevance, then measured effect.

    The limits apply to the journal records read for this search. The returned
    count covers the records successfully scanned, even when the hits are capped.
    """
    if not isinstance(query, str) or len(query) > MAX_HISTORY_QUERY:
        raise ValueError(f"Search text must have at most {MAX_HISTORY_QUERY} characters.")
    if type(limit) is not int or not 1 <= limit <= MAX_HISTORY_HITS:
        raise ValueError(f"Search limit must be between 1 and {MAX_HISTORY_HITS}.")
    if type(current_only) is not bool:
        raise ValueError("Current-only search must be true or false.")
    search_key = _coordinate_key(_text_key(query))
    terms = tuple(dict.fromkeys(search_key.split()))
    current_context = _current_context(lab)
    summaries = []
    seen = set()
    for summary in lab.experiment_summaries():
        if not isinstance(summary, dict) or summary.get("kind") != "influence":
            continue
        identifier = summary.get("id")
        if not isinstance(identifier, str) or not _RECORD_ID.fullmatch(identifier) or identifier in seen:
            continue
        is_current = _is_current(summary, current_context)
        if not current_only or is_current:
            summaries.append((summary, is_current))
            seen.add(identifier)

    ranked = []
    matches = scanned = skipped = bytes_read = 0
    reasons = set()
    if len(summaries) > MAX_HISTORY_RECORDS:
        reasons.add("record_limit")
    for summary, is_current in summaries[:MAX_HISTORY_RECORDS]:
        remaining = MAX_HISTORY_BYTES - bytes_read
        if remaining <= 0:
            reasons.add("byte_limit")
            break
        read_size = min(remaining, MAX_HISTORY_RECORD_BYTES)
        try:
            path = lab.experiment_file(summary["id"])
            if path.stat().st_size > read_size:
                reasons.add("byte_limit")
                skipped += 1
                continue
            with path.open("rb") as source:
                data = source.read(read_size + 1)
            bytes_read += len(data)
            if len(data) > read_size:
                reasons.add("byte_limit")
                skipped += 1
                continue
            record = json.loads(data)
        except (OSError, ValueError, RecursionError):
            skipped += 1
            continue
        if (not isinstance(record, dict) or record.get("id") != summary["id"]
                or record.get("kind") != "influence"
                or any(record.get(key) != summary.get(key) for key in ("session_id", "model_revision"))):
            skipped += 1
            continue
        if matches_record is not None and not matches_record(record):
            continue
        report = record.get("result")
        if not isinstance(report, dict) or report.get("schema") != "nwl-influence-map-v1":
            skipped += 1
            continue
        weights = report.get("weights")
        if not isinstance(weights, list):
            skipped += 1
            continue
        scanned += 1
        if (len(weights) > MAX_REPORT_WEIGHTS
                or isinstance(report.get("examples"), list) and len(report["examples"]) > MAX_REPORT_EXAMPLES):
            reasons.add("report_limit")
        common = _common_fields(report, _text(summary.get("checkpoint"), 4096), terms)
        for index, weight in enumerate(weights[:MAX_REPORT_WEIGHTS]):
            hit = _hit(summary, weight, index, is_current)
            if hit is None or (coordinate is not None and (hit["tensor"], hit["indices"]) != coordinate):
                continue
            relevance = _relevance(hit, search_key, terms, common, weight)
            if relevance is None:
                continue
            matches += 1
            key = (relevance, hit["peak_tv"] if hit["peak_tv"] is not None else -1,
                   hit["top_changes"] if hit["top_changes"] is not None else -1, is_current,
                   hit["created_at"], summary["id"], -index)
            if len(ranked) < limit:
                heapq.heappush(ranked, (key, hit))
            elif key > ranked[0][0]:
                heapq.heapreplace(ranked, (key, hit))
    if matches > limit:
        reasons.add("result_limit")
    return {
        "schema": "nwl-influence-history-v1",
        "query": query,
        "current_only": current_only,
        "hits": [hit for _, hit in sorted(ranked, reverse=True)],
        "total_matches": matches,
        "scanned_records": scanned,
        "eligible_records": len(summaries),
        "skipped_records": skipped,
        "truncated": bool(reasons),
        "truncation_reasons": sorted(reasons),
    }
