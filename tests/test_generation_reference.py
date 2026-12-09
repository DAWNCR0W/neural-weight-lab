"""Scientific input freezing and failed-attempt preservation without downloads."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def reference(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("nwl_generation_reference_tests",
                                                ROOT / "scripts/validate_generation_suite_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NativeTokenizerFixture:
    """Deterministic rendering only; no model or answer-scoring interface."""

    def encode(self, value, **_kwargs):
        return list(value.encode("utf-8"))

    def apply_chat_template(self, messages, tokenize, **_kwargs):
        value = "USER:" + messages[0]["content"] + ":ASSISTANT:"
        return self.encode(value) if tokenize else value


def test_reference_predeclaration_is_immutable_and_excludes_all_prior_observed_arc_ids(reference):
    assert reference.arc.digest(ROOT / reference.PREDECLARATION) == reference.PREDECLARATION_SHA256
    previous = json.loads((ROOT / "docs/evidence/v0.5.0-qwen-arc-summary.json").read_text(encoding="utf-8"))
    observed = {identifier for values in previous["protocol"]["selection"]["selected_ids"].values() for identifier in values}
    assert observed.issubset(reference.prior_ids())
    assert reference.reference.known_prior_ids().issubset(reference.prior_ids())
    assert len(reference.prior_ids()) == 224


def test_label_formatting_preserves_source_labels_and_never_extracts_an_answer(reference):
    arc = reference.convert_arc({"id": "fixture", "question": "Authored scientific question?",
        "choices": {"label": ["1", "3", "4"], "text": ["first", "correct", "third"]}, "answerKey": "3"})
    assert arc["target"] == "3" and arc["answers"] == ["3", "3.", "(3)"]
    assert "1: first\n3: correct\n4: third" in arc["prompt"]
    boolq = reference.convert_boolq({"question": "authored question", "passage": "Authored passage.", "answer": False}, "validation", 7)
    assert boolq["target"] == "no" and boolq["answers"] == ["no", "no."]
    assert boolq["id"] == "boolq:validation:00007"
    with pytest.raises(ValueError, match="boolean"):
        reference.convert_boolq({"question": "question", "passage": "passage", "answer": 1}, "train", 0)


def test_question_selection_is_order_independent_excludes_history_and_filters_before_selection(reference):
    rows = [{"id": str(index), "prompt": chr(65 + index), "target": "x"} for index in range(12)]
    rows.append({"id": "too-long", "prompt": "z" * 600, "target": "x"})
    tokenizers = {"first": NativeTokenizerFixture(), "second": NativeTokenizerFixture()}
    first = reference.select_rows("arc", "test", rows, 4, tokenizers, {"0", "1"})
    changed_answers = [{**row, "target": "another answer"} for row in reversed(rows)]
    second = reference.select_rows("arc", "test", changed_answers, 4, tokenizers, {"0", "1"})
    assert [row["id"] for row in first[0]] == [row["id"] for row in second[0]]
    assert set(first[1]).isdisjoint({"0", "1", "too-long"})
    assert first[2]["excluded_prior_ids"] == 2 and first[2]["excluded_context_length"] == 1
    assert first[2]["eligible"] == 10
    assert first[1] == second[1]


def test_native_input_refuses_template_token_mismatch(reference):
    class Mismatched(NativeTokenizerFixture):
        def apply_chat_template(self, messages, tokenize, **kwargs):
            value = super().apply_chat_template(messages, tokenize, **kwargs)
            return [1, *value] if tokenize else value

    with pytest.raises(ValueError, match="exact executable token"):
        reference.native_input(Mismatched(), "authored input")


def test_half_control_reports_dtype_rounding_to_zero_and_actual_norm(reference):
    changes = [{"tensor": "weight", "indices": [0], "old_value": 1.0, "new_value": 1.0009765625},
               {"tensor": "weight", "indices": [1], "old_value": 1.0, "new_value": 1.001953125}]
    control, info = reference.half_control(changes, lambda _tensor, value: float(np.float16(value)))
    assert [row["indices"] for row in control] == [[1]]
    assert control[0]["new_value"] == 1.0009765625
    assert info["effective_l2"] == 0.0009765625 and info["norm_matched"] is False
    empty, zero = reference.half_control(changes[:1], lambda _tensor, value: float(np.float16(value)))
    assert empty == [] and zero["is_zero"] is True and zero["identical_to_policy"] is False


def test_failed_later_condition_retains_prior_measurements_without_a_new_aggregate(reference, tmp_path):
    first, second, _ = reference.CONDITIONS
    complete = {"status": "completed", "aggregate": {"mean_delta": 0.0},
                "examples": [{"prompt": "Licensed fixture text", "completion": "Licensed answer", "metrics": {"exact_match": 0.0}}]}
    partial = {"status": "failed", "aggregate": None, "tasks": [{"status": "completed"}]}
    (tmp_path / (first + ".json")).write_text(json.dumps(complete), encoding="utf-8")
    (tmp_path / (second + "-partial.json")).write_text(json.dumps(partial), encoding="utf-8")
    (tmp_path / "campaign-result.json").write_text('{"accepted": true}', encoding="utf-8")
    (tmp_path / "fixed-candidates.json").write_text('{"value": NaN}', encoding="utf-8")
    retained = reference.retained_attempt(tmp_path)
    assert retained["status"] == "failed" and retained["aggregate"] is None
    assert retained["conditions"] == {first: complete, second: partial}
    assert retained["campaign_result"]["accepted"] is True
    assert "fixed-candidates.json" in retained["artifact_errors"]
    assert retained["final_edit_applied"] is None
    public = reference.redact(retained)
    assert "Licensed" not in json.dumps(public)
    assert public["conditions"][first]["examples"][0]["metrics"] == {"exact_match": 0.0}
    assert public["conditions"][first]["examples"][0]["redacted_values_sha256"]["fields"]["completion"]


def test_redaction_never_relabels_existing_raw_text_or_token_hash_schemes(reference):
    text = "Authored rendered prompt"
    digest = hashlib.sha256(text.encode()).hexdigest()
    value = {"rendered_prompt": text, "rendered_prompt_sha256": digest,
             "input_ids": [1, 2], "input_token_sha256": "existing-token-scheme"}
    public = reference.redact(value)
    assert public["rendered_prompt_sha256"] == digest
    assert public["input_token_sha256"] == "existing-token-scheme"
    redacted = public["redacted_values_sha256"]
    assert redacted["scheme"] == "sha256-canonical-json-v1"
    assert redacted["fields"]["rendered_prompt"] == reference.arc.json_digest(text)
    assert redacted["fields"]["rendered_prompt"] != digest


def test_source_archive_preserves_original_bytes_and_rejects_changed_identity(reference, monkeypatch, tmp_path):
    root, output = tmp_path / "source", tmp_path / "attempt"
    root.mkdir()
    (root / "module.py").write_bytes(b"ORIGINAL = True\n")
    identities = {"module.py": hashlib.sha256((root / "module.py").read_bytes()).hexdigest()}
    monkeypatch.setattr(reference, "ROOT", root)
    reference.archive_sources(output, identities)
    (root / "module.py").write_bytes(b"ORIGINAL = False\n")
    assert (output / "executed-source/module.py").read_bytes() == b"ORIGINAL = True\n"
    with pytest.raises(ValueError, match="Source changed"):
        reference.archive_sources(tmp_path / "changed-attempt", identities)
