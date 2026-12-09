"""Offline freezing, prior-policy provenance and linked-reference retention."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def linked(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("nwl_linked_reference_fixture", ROOT / "scripts/validate_linked_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NativeFixture:
    """Tokenization-only fixture, with no model or score interface."""

    def encode(self, value, **_kwargs):
        return list(value.encode("utf-8"))

    def apply_chat_template(self, messages, tokenize, **_kwargs):
        value = "USER:" + messages[0]["content"] + ":ASSISTANT:"
        return self.encode(value) if tokenize else value


def _rows(count, prefix="validation"):
    return [{"passage": f"Authored {prefix} passage {number}.", "question": f"Does the fixture mention {number}?",
             "answer": number % 2 == 0} for number in range(count)]


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode() + b"\n")


def _prior_attempt(module, root, accepted=True):
    contract = module.source_contract()
    root.mkdir()
    sources = {}
    for name in module.generation.CODE_FILES:
        content = f"# Authored source-binding fixture for {name}\n".encode()
        path = root / "executed-source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        sources[name] = hashlib.sha256(content).hexdigest()
    rows = {"train": _rows(12, "train"), "validation": _rows(60)}
    examples = [module.generation.convert_boolq(row, split, index) for split, count in (("train", 8), ("validation", 16))
                for index, row in enumerate(rows[split][:count])]
    selection = {"populations": {f"boolq:{split}": {"selected_ids": [f"boolq:{split}:{index:05d}" for index in range(count)]}
                                for split, count in (("train", 8), ("validation", 16))}}
    models = {key: {"model": {field: module.reference.MODELS[key][field] for field in ("repository", "revision", "license")},
                    "all_inputs": {"examples": examples},
                    "native_inputs": {row["id"]: module.generation.native_input(NativeFixture(), row["prompt"])
                                      for row in examples}}
              for key in module.MODEL_KEYS}
    plan = {"source_code_sha256": sources, "scientific_predeclaration_sha256": module.generation.PREDECLARATION_SHA256,
            "assets": [], "packages": {"fixture": "offline"}, "python": "offline-fixture", "environment": {"device": "fixture"},
            "protocol": {"models": models, "selection": selection}}
    _json(root / "frozen-plan.json", plan)
    _json(root / "executed-source-manifest.json", sources)
    plan_hash = module.arc.json_digest(plan)
    # Authored offline evidence has its own honest identities, never the hashes
    # of unavailable or real measured files. Pin this fixture's declared bytes.
    contract["declaration"].update(source_code_sha256=sources, expected_frozen_plan_sha256=plan_hash)
    _json(root / "recovery-declaration.json", contract["declaration"])
    contract["declaration_sha256"] = module.arc.digest(root / "recovery-declaration.json")
    module.source_contract = lambda: copy.deepcopy(contract)
    stdout = {"status": "frozen", "protocol_sha256": plan_hash, "public_model_forward_passes": 0}
    _json(root / "worker-provenance/shared-freeze.stdout.log", stdout)
    freeze = {"schema": "nwl-recovery-freeze-observation-v1", "attempt": module.PRIOR_ATTEMPT_ID,
              "frozen_plan_sha256": plan_hash, "recovery_declaration_sha256": contract["declaration_sha256"],
              "public_model_forward_passes_in_recovery_before_freeze": 0,
              "source_commit": "c" * 40, "repository": "authored/offline-fixture",
              "ref": "refs/heads/research/v06-recovery-attempt03", "run_id": "123", "run_attempt": "1",
              "job": "shared-freeze", "recorded_at_utc": "2026-12-09T00:00:00+00:00",
              "original_full_manifest_available": False, "fresh_independent_holdout": False,
              "driver_freeze_output": stdout,
              "driver_freeze_stdout_sha256": module.arc.digest(root / "worker-provenance/shared-freeze.stdout.log"),
              "shared_freeze": None}
    _json(root / "recovery-freeze-observation.json", freeze)
    job = {"schema": "nwl-hosted-job-observation-v1", **{name: freeze[name] for name in
           ("attempt", "source_commit", "repository", "ref", "run_id", "run_attempt", "job", "recorded_at_utc")},
           "job_status": "success", "step_outcomes": {name: "success" for name in ("python", "dependencies", "scientific")}}
    _json(root / "workflow-job-observation.json", job)
    for key in module.MODEL_KEYS:
        directory = root / "worker-provenance" / key
        for name in ("frozen-plan.json", "executed-source-manifest.json", "recovery-declaration.json",
                     *("executed-source/" + name for name in sources)):
            destination = directory / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((root / name).read_bytes())
        _json(directory / "freeze.stdout.log", stdout)
        _json(directory / "recovery-freeze-observation.json", {**freeze, "job": "generation", "shared_freeze": {
            "frozen_plan_sha256": plan_hash, "freeze_observation_sha256": module.arc.digest(root / "recovery-freeze-observation.json")}})
        _json(directory / "workflow-job-observation.json", {**job, "job": "generation",
              "step_outcomes": {**job["step_outcomes"], "shared": "success"}})
    policy = [{"tensor": "model.norm.weight", "indices": [0], "old_value": 1.0, "new_value": 1.125}] if accepted else []
    for key in module.MODEL_KEYS:
        directory = root / key
        campaign = {"accepted": accepted, "changes": policy}
        baseline = [{"id": "authored-prior-row", "completion": "fixture", "metrics": {"normalized_exact_match": 0.0}}]
        report = {"status": "completed", "aggregate": {"status": "complete"},
                  "restoration": {"restored": True, "rng": {"python": True, "numpy": True, "torch_cpu": True}},
                  "tasks": [{"comparison": {"baseline": {"examples": baseline}}}]}
        raw = {"campaign_result": campaign, "conditions": {name: copy.deepcopy(report) for name in module.generation.CONDITIONS},
               "restoration": {"all_loaded_weights_flags_gradients_hooks_restored": True, "workspace_overlay_restored": True},
               "loaded_state_before_sha256": "b" * 64, "loaded_state_after_sha256": "b" * 64,
               "baseline_examples_sha256": module.arc.json_digest([baseline]), "winner_selected": False, "final_edit_applied": False}
        _json(directory / "raw-result.json", raw)
        summary = {"schema": "nwl-generation-suite-reference-summary-v1", "status": "completed", "error": None,
                   "protocol_sha256": plan_hash, "source_code_sha256": sources,
                   "scientific_predeclaration_sha256": module.generation.PREDECLARATION_SHA256,
                   "raw_result_sha256": module.arc.digest(directory / "raw-result.json"), "result": module.generation.redact(raw),
                   "model": models[key]["model"], "selection": selection,
                   "source_files_unchanged": True, "implementation_files_unchanged": True,
                   **{name: plan[name] for name in ("assets", "packages", "python", "environment")}}
        _json(directory / "summary.json", summary)
        _json(directory / "campaign-result.json", campaign)
        _json(directory / "execution-started.json", {"protocol_sha256": plan_hash})
        _json(directory / "fixed-candidates.json", {"changes": {name: copy.deepcopy(policy)
                                                                 for name in module.generation.CONDITIONS}})
    return rows


def test_linked_declaration_is_immutable_and_input_forms_preserve_underlying_content(linked):
    assert linked.arc.digest(ROOT / linked.PREDECLARATION) == linked.PREDECLARATION_SHA256
    contract = linked.source_contract()
    assert contract["amendment"]["selected_prior_attempt_id"] == linked.PRIOR_ATTEMPT_ID
    assert contract["amendment"]["original_selected_prior_attempt_id"] == "recovery-attempt02"
    assert contract["declaration_sha256"] == linked.RECOVERY_DECLARATION_SHA256
    assert len(contract["record_files_sha256"]) == 12
    declaration = linked.read_json(ROOT / linked.PREDECLARATION)
    source = {"passage": "Exact authored passage, including punctuation!", "question": "Exact question?", "answer": False}
    source_id, case_id, examples = linked.make_rows(source, 17, declaration["instructions"])
    assert source_id == "boolq:validation:00017" and case_id == "boolq-validation-00017"
    for form, example in examples.items():
        assert example["id"] == case_id + "-" + form
        assert source["passage"] in example["prompt"] and source["question"] in example["prompt"]
        assert example["target"] == "no" and example["answers"] == ["no", "no."]
    assert examples["original"]["prompt"] == linked.generation.convert_boolq(source, "validation", 17)["prompt"]
    with pytest.raises(ValueError, match="BoolQ"):
        linked.make_rows({**source, "answer": 0}, 17, declaration["instructions"])


def test_selection_is_answer_blind_excludes_old_passages_and_keeps_distinct_cases(linked):
    from neural_weight_lab.evaluation import normalized_text
    rows = _rows(40)
    rows[1]["passage"] = rows[0]["passage"].upper()
    rows[3]["passage"] = "  " + rows[2]["passage"] + "  "
    rows[4]["passage"] = "x" * 9000
    instructions = linked.read_json(ROOT / linked.PREDECLARATION)["instructions"]
    tokenizers = {key: NativeFixture() for key in linked.MODEL_KEYS}
    excluded = {"boolq:validation:00000"}
    old_passages = {normalized_text(rows[0]["passage"])}
    selected, counts = linked.select_cases(rows, tokenizers, excluded, old_passages, instructions)
    changed_answers = [{**row, "answer": not row["answer"]} for row in rows]
    repeated, repeated_counts = linked.select_cases(changed_answers, tokenizers, excluded, old_passages, instructions)
    assert counts == repeated_counts
    assert [row["source_id"] for row in selected] == [row["source_id"] for row in repeated]
    assert len(selected) == len({row["normalized_passage"] for row in selected}) == 20
    assert counts["excluded_prior_ids"] == 1 and counts["excluded_prior_passages_after_id_filter"] == 1
    assert counts["excluded_context_length"] == 1 and counts["eligible_duplicate_passages"] == 1
    assert counts["eligible_rows"] == 37 and counts["eligible_distinct_passages"] == 36
    assert set(counts["selected_source_ids"]).isdisjoint({"boolq:validation:00000", "boolq:validation:00001", "boolq:validation:00004"})
    expected_order = sorted(counts["selected_source_ids"], key=lambda identifier: (
        hashlib.sha256(f"7029:boolq:validation:{identifier}".encode()).hexdigest(), identifier))
    assert counts["selected_source_ids"] == expected_order


def test_context_eligibility_requires_both_forms_for_both_models(linked):
    class LongerAlternative(NativeFixture):
        def encode(self, value, **kwargs):
            result = super().encode(value, **kwargs)
            return result + [99] * 512 if "Use the passage" in value and "passage 0." in value else result

    instructions = linked.read_json(ROOT / linked.PREDECLARATION)["instructions"]
    tokenizers = {linked.MODEL_KEYS[0]: NativeFixture(), linked.MODEL_KEYS[1]: LongerAlternative()}
    selected, counts = linked.select_cases(_rows(4), tokenizers, set(), set(), instructions, count=3)
    assert {row["source_id"] for row in selected} == {f"boolq:validation:{number:05d}" for number in (1, 2, 3)}
    assert counts["excluded_context_length"] == 1
    assert counts["context_failures_by_model_and_form"][linked.MODEL_KEYS[1]]["alternative"] == 1
    assert counts["context_failures_by_model_and_form"][linked.MODEL_KEYS[0]] == {"original": 0, "alternative": 0}
    with pytest.raises(ValueError, match="no replacement"):
        linked.select_cases(_rows(4), tokenizers, set(), set(), instructions, count=4)


@pytest.mark.parametrize("accepted", [True, False])
def test_prior_import_keeps_the_accepted_policy_or_rejected_empty_baseline(linked, tmp_path, accepted):
    directory = tmp_path / "prior"
    rows = _prior_attempt(linked, directory, accepted=accepted)
    imported = linked.import_prior(directory, [])
    assert imported["models"]["smollm2"]["accepted"] is accepted
    assert imported["models"]["smollm2"]["coordinates"] == int(accepted)
    assert len(imported["identity"]["source_code_sha256"]) == len(linked.generation.CODE_FILES)
    assert imported["identity"]["hosted_provenance"]["shared_freeze_observation"]["shared_freeze"] is None
    assert set(imported["identity"]["hosted_provenance"]["worker_freeze_observations"]) == set(linked.MODEL_KEYS)
    ids, passages = linked.prior_passages(imported, rows)
    assert len(ids) == 24 and len(passages) == 24
    assert all(f"boolq:train:{number:05d}" in ids for number in range(8))
    assert all(f"boolq:validation:{number:05d}" in ids for number in range(16))
    destination = tmp_path / "new"
    linked.archive_prior(destination, directory, imported["identity"])
    for name, expected in imported["identity"]["artifact_files_sha256"].items():
        assert linked.arc.digest(destination / "imported-prior" / name) == expected


@pytest.mark.parametrize("change", ["partial", "source", "candidate", "raw", "declaration", "restoration", "baseline", "aggregate"])
def test_changed_or_unrestored_prior_attempt_is_rejected(linked, tmp_path, change):
    directory = tmp_path / "prior"
    _prior_attempt(linked, directory)
    if change == "source":
        (directory / "executed-source" / linked.generation.CODE_FILES[0]).write_bytes(b"Changed source")
    elif change == "declaration":
        with (directory / "recovery-declaration.json").open("ab") as stream:
            stream.write(b" ")
    elif change == "candidate":
        path = directory / "smollm2/fixed-candidates.json"
        value = linked.read_json(path)
        value["changes"][linked.POLICY][0]["new_value"] = 2.0
        _json(path, value)
    elif change == "partial":
        path = directory / "smollm2/summary.json"
        value = linked.read_json(path)
        value["status"] = "failed"
        _json(path, value)
    else:
        path = directory / "smollm2/raw-result.json"
        value = linked.read_json(path)
        if change == "raw":
            value["winner_selected"] = True
        elif change == "restoration":
            value["restoration"]["workspace_overlay_restored"] = False
        elif change == "aggregate":
            value["conditions"][linked.generation.CONDITIONS[-1]]["aggregate"]["status"] = "failed"
        else:
            value["conditions"][linked.generation.CONDITIONS[-1]]["tasks"][0]["comparison"]["baseline"]["examples"][0]["completion"] = "changed fixture"
        _json(path, value)
        if change != "raw":
            summary_path = directory / "smollm2/summary.json"
            summary = linked.read_json(summary_path)
            summary.update(raw_result_sha256=linked.arc.digest(path), result=linked.generation.redact(value))
            _json(summary_path, summary)
    with pytest.raises(ValueError):
        linked.import_prior(directory, [])


@pytest.mark.parametrize("change", ["run", "commit", "shared", "forwards", "stdout", "plan_bytes", "archive"])
def test_prior_workers_must_bind_the_same_shared_freeze_and_execution(linked, tmp_path, change):
    directory = tmp_path / "prior"
    _prior_attempt(linked, directory)
    worker = directory / "worker-provenance/qwen2.5"
    path = worker / "recovery-freeze-observation.json"
    value = linked.read_json(path)
    if change == "run":
        value["run_id"] = "456"
    elif change == "commit":
        value["source_commit"] = "d" * 40
    elif change == "shared":
        value["shared_freeze"]["freeze_observation_sha256"] = "a" * 64
    elif change == "forwards":
        value["public_model_forward_passes_in_recovery_before_freeze"] = False
    elif change == "stdout":
        _json(worker / "freeze.stdout.log", {**value["driver_freeze_output"], "public_model_forward_passes": 1})
    elif change == "plan_bytes":
        with (worker / "frozen-plan.json").open("ab") as stream:
            stream.write(b" ")
    else:
        (worker / "executed-source" / linked.generation.CODE_FILES[0]).write_bytes(b"Changed worker source")
    _json(path, value)
    with pytest.raises(ValueError):
        linked.import_prior(directory, [])


def test_source_amendment_and_preserved_incomplete_parts_are_immutable(linked, monkeypatch, tmp_path):
    contract = linked.source_contract()
    for name in contract["record_files_sha256"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    monkeypatch.setattr(linked, "ROOT", tmp_path)
    assert linked.source_contract() == contract
    path = tmp_path / linked.SOURCE_AMENDMENT
    original = path.read_bytes()
    path.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="immutable"):
        linked.source_contract()
    path.write_bytes(original)
    manifest = linked.read_json(tmp_path / contract["amendment"]["retained_prior_attempt"]["path"])
    part = tmp_path / "docs/evidence" / manifest["parts"][0]["path"]
    part.write_bytes(part.read_bytes() + b" ")
    with pytest.raises(ValueError, match="sidecar"):
        linked.source_contract()


@pytest.mark.parametrize("change", ["failed_dependency", "missing_shared_step", "different_run"])
def test_prior_successful_job_gate_records_are_required_and_archived(linked, tmp_path, change):
    directory = tmp_path / "prior"
    _prior_attempt(linked, directory)
    path = directory / "worker-provenance/qwen2.5/workflow-job-observation.json"
    value = linked.read_json(path)
    if change == "failed_dependency":
        value["step_outcomes"]["dependencies"] = "failure"
    elif change == "missing_shared_step":
        del value["step_outcomes"]["shared"]
    else:
        value["run_id"] = "456"
    _json(path, value)
    with pytest.raises(ValueError, match="gates"):
        linked.import_prior(directory, [])


def test_prior_passage_exclusions_reject_unresolved_or_changed_source_rows(linked, tmp_path):
    directory = tmp_path / "prior"
    rows = _prior_attempt(linked, directory)
    imported = linked.import_prior(directory, [])
    rows["train"][0]["passage"] = "Changed source passage"
    with pytest.raises(ValueError, match="pinned source"):
        linked.prior_passages(imported, rows)
    extra = copy.deepcopy(imported)
    extra["plan"]["protocol"]["models"]["smollm2"]["all_inputs"]["examples"].append({"id": "boolq:validation:00059"})
    with pytest.raises(ValueError):
        linked.prior_passages(extra, rows)


def test_failed_attempt_retains_completed_rows_without_successful_aggregate_or_plaintext(linked, tmp_path):
    complete = {"status": "completed", "aggregate": {"mean_delta": -0.5}, "tasks": [{"status": "completed",
                "examples": [{"prompt": "Authored private prompt", "completion": "Authored private answer",
                              "metrics": {"normalized_exact_match": 0.0}}]}]}
    _json(tmp_path / "comparison.json", complete)
    _json(tmp_path / "restoration.json", {"all_loaded_weights_flags_gradients_hooks_restored": False})
    retained = linked.retained_attempt(tmp_path)
    assert retained["status"] == "failed" and retained["aggregate"] is None
    assert retained["comparison"]["aggregate"] is None and retained["comparison"]["tasks"] == complete["tasks"]
    public = linked.generation.redact(retained)
    assert "Authored private" not in json.dumps(public)
    assert public["comparison"]["tasks"][0]["examples"][0]["metrics"]["normalized_exact_match"] == 0.0


def test_source_archive_rejects_new_source_and_preserves_existing_bytes(linked, monkeypatch, tmp_path):
    root = tmp_path / "code"
    root.mkdir()
    source = root / "measured.py"
    source.write_bytes(b"# Original authored source\n")
    monkeypatch.setattr(linked, "ROOT", root)
    identities = {"measured.py": linked.arc.digest(source)}
    linked.archive_sources(tmp_path / "attempt", identities)
    attempt = tmp_path / "attempt"
    plan = {"source_code_sha256": identities, "prior_reference": {"artifact_files_sha256": {}}}
    linked.verify_archives(attempt, plan)
    _json(attempt / "executed-source-manifest.json", {})
    with pytest.raises(ValueError, match="manifest"):
        linked.verify_archives(attempt, plan)
    source.write_bytes(b"# Changed authored source\n")
    with pytest.raises(ValueError, match="Implementation changed"):
        linked.archive_sources(tmp_path / "second-attempt", identities)
    assert (tmp_path / "attempt/executed-source/measured.py").read_bytes() == b"# Original authored source\n"


def test_policy_validation_rejects_hidden_expansion_or_nonfinite_coordinates(linked):
    value = {"tensor": "model.norm.weight", "indices": [0], "old_value": 1.0, "new_value": 1.125}
    assert linked.validate_policy([]) == []
    for bad in ([value, value], [{**value, "tensor": "unrelated.weight"}], [{**value, "indices": [True]}],
                [{**value, "new_value": float("nan")}], [{**value, "indices": [0, 1]}]):
        with pytest.raises(ValueError):
            linked.validate_policy(bad)


def test_complete_freeze_builds_balanced_explicit_cases_without_loading_a_model(linked, monkeypatch, tmp_path):
    directory = tmp_path / "prior"
    rows = _prior_attempt(linked, directory)
    prior = linked.import_prior(directory, [])
    declaration = linked.read_json(ROOT / linked.PREDECLARATION)
    parquet = types.ModuleType("pyarrow.parquet")
    parquet.read_table = lambda path: types.SimpleNamespace(to_pylist=lambda: copy.deepcopy(rows[Path(path).name.split("-")[0]]))
    pyarrow = types.ModuleType("pyarrow")
    pyarrow.parquet = parquet
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: NativeFixture())
    monkeypatch.setitem(sys.modules, "pyarrow", pyarrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    protocol = linked.build_protocol(tmp_path / "cache", prior, declaration)
    assert protocol["selection"]["population"]["selected_cases"] == 20
    assert protocol["selection"]["excluded_normalized_passage_count"] == 24
    for model in protocol["models"].values():
        suite = model["suite"]
        assert suite["schema"] == "nwl-evaluation-suite-v2"
        assert suite["counts"]["linked_cases"] == 20 and suite["counts"]["selected_examples"] == 40
        assert len(model["native_inputs"]) == 40
        assert len({row["id"] for row in model["all_inputs"]["examples"]}) == 40
        for case in suite["sampling"]["cases"]:
            assert case["members"] == {linked.TASK_IDS[form]: case["id"] + "-" + form for form in linked.FORMS}
    assert protocol["models"]["smollm2"]["suite"]["sampling"] == protocol["models"]["qwen2.5"]["suite"]["sampling"]

    class CollisionFixture(NativeFixture):
        def encode(self, value, **_kwargs):
            return [1]

    transformers.AutoTokenizer.from_pretrained = lambda *args, **kwargs: CollisionFixture()
    with pytest.raises(ValueError, match="repeat current or prior"):
        linked.build_protocol(tmp_path / "cache", prior, declaration)


class _Workspace:
    def __init__(self):
        self.value, self.revision, self.transactions, self.active = 1.0, 0, [], False

    def patch(self):
        return {"base": "authored-fixture", "revision": self.revision, "edits": [self.value] if self.active else []}

    def history(self):
        return copy.deepcopy(self.transactions)

    def apply_changes(self, changes, revision, label):
        assert revision == self.revision == 0
        if not changes:
            return {"changes": 0, "revision": 0}
        assert changes[0]["old_value"] == self.value
        self.value, self.revision, self.active = changes[0]["new_value"], 1, True
        self.transactions = [{"id": 1, "label": label, "changes": 1, "active": True}]
        return {"changes": 1, "revision": 1}

    def undo(self):
        self.value, self.revision, self.active = 1.0, 2, False
        self.transactions[-1]["active"] = False


class _Scalar:
    def __init__(self, value):
        self.value = value

    def __getitem__(self, index):
        return self

    def detach(self):
        return self.value


class _Runtime:
    def __init__(self):
        self.workspace = _Workspace()

    @property
    def revision(self):
        return self.workspace.revision

    def _ensure_model(self):
        pass

    def _executable_parameter(self, name):
        assert name == "model.norm.weight"
        return _Scalar(self.workspace.value)


@pytest.mark.parametrize("mode", ["completed", "empty", "partial", "rng_failure"])
def test_driver_applies_exact_supplied_policy_and_restores_after_completion_or_failure(linked, monkeypatch, tmp_path, mode):
    from neural_weight_lab import evaluation_suites, prompting

    runtime = _Runtime()
    changes = [] if mode == "empty" else [{"tensor": "model.norm.weight", "indices": [0], "old_value": 1.0, "new_value": 1.125}]
    policy = {"changes": changes, "accepted": mode != "empty", "coordinates": len(changes)}
    protocol = {"all_inputs": {"examples": [{"id": "fixture", "prompt": "raw fixture"}]}, "suite": {"frozen_fixture": True},
                "native_inputs": {"fixture": {"rendered_prompt": "rendered fixture", "input_ids": [1, 2]}}, "policy": policy}
    monkeypatch.setattr(linked.reference, "loaded_state", lambda current: {"weights_sha256": str(current.workspace.value),
                                                                          "gradient_state": [], "hook_state": []})
    monkeypatch.setattr(prompting, "prepare_prompt_dataset", lambda *args: (
        {"examples": [{"id": "fixture", "prompt": "rendered fixture"}]}, {"examples": [{"id": "fixture", "input_ids": [1, 2]}]}))

    class Interrupted(RuntimeError):
        partial_result = {"status": "failed", "aggregate": None, "tasks": [{"status": "completed", "observed_rows": 1}]}

    calls = []

    def compare(current, suite, **kwargs):
        calls.append((current.workspace.value, suite, kwargs))
        assert current.workspace.value == (1.0 if mode == "empty" else 1.125)
        if mode == "partial":
            raise Interrupted("Authored interruption after a completed task")
        return {"status": "completed", "aggregate": {"mean_delta": 0.0}, "tasks": [{"status": "completed"}],
                "restoration": {"restored": True, "rng": {"python": mode != "rng_failure", "numpy": True, "torch_cpu": True}}}

    monkeypatch.setattr(evaluation_suites, "compare_suite", compare)
    if mode in {"partial", "rng_failure"}:
        with pytest.raises((RuntimeError, AssertionError)):
            linked.execute(runtime, protocol, tmp_path)
        retained = linked.retained_attempt(tmp_path)
        assert retained["aggregate"] is None and retained["comparison"]["aggregate"] is None
        assert retained["comparison"]["tasks"][0]["status"] == "completed"
    else:
        result = linked.execute(runtime, protocol, tmp_path)
        assert result["final_edit_applied"] is False and result["winner_selected"] is False
    assert len(calls) == 1 and calls[0][2] == {"bootstrap_samples": 1000, "seed": 1729}
    assert runtime.workspace.value == 1.0 and runtime.workspace.patch()["edits"] == []
    restoration = linked.read_json(tmp_path / "restoration.json")
    assert restoration["all_loaded_weights_flags_gradients_hooks_restored"] is True
    assert restoration["workspace_overlay_restored"] is True
    assert restoration["explicit_apply_undo_history_verified"] is True
    assert runtime.revision == (0 if mode == "empty" else 2)


def test_driver_with_actual_native_runtime_restores_sparse_edit_gradients_and_rng(linked, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from test_prompting import make_model
    from neural_weight_lab.evaluation import parse_dataset
    from neural_weight_lab.evaluation_suites import parse_suite
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.tensors import TensorWorkspace

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with TensorWorkspace(make_model(tmp_path / "model")) as workspace:
            runtime = ResearchRuntime(workspace)
            runtime._ensure_model()
            parameter = next(runtime.model.parameters())
            parameter.requires_grad_(True)
            parameter.grad = torch.zeros_like(parameter)
            source_state = linked.reference.loaded_state(runtime)
            source_files = {path.name: linked.arc.digest(path) for path in workspace.source.iterdir() if path.is_file()}
            tasks = []
            for form, suffix in (("original", ""), ("alternative", " hello")):
                examples = [{"id": f"case-{number}-{form}", "prompt": color + suffix, "target": "world", "split": "holdout"}
                            for number, color in ((1, "blue"), (2, "red"))]
                tasks.append({"id": linked.TASK_IDS[form], "dataset": {"examples": examples},
                              "prompt_format": linked.generation.PROMPT_FORMAT, "max_new_tokens": 2, "stop": []})
            suite = parse_suite({"schema": "nwl-evaluation-suite-v2", "tasks": tasks,
                "sampling": {"unit": "linked_case", "cases": [{"id": f"case-{number}",
                    "members": {linked.TASK_IDS[form]: f"case-{number}-{form}" for form in linked.FORMS}} for number in (1, 2)]}})
            all_inputs = parse_dataset({"examples": [row for task in tasks for row in task["dataset"]["examples"]]})
            native = {row["id"]: linked.generation.native_input(runtime.tokenizer, row["prompt"]) for row in all_inputs["examples"]}
            name = next(name for name in workspace._specs if name.endswith("ln_f.weight"))
            old = float(workspace.read_tensor(name).ravel()[0])
            changes = [{"tensor": name, "indices": [0], "old_value": old, "new_value": old + 0.125}]
            protocol = {"suite": suite, "all_inputs": all_inputs, "native_inputs": native,
                        "policy": {"accepted": True, "coordinates": 1, "changes": changes}}
            output = tmp_path / "output"
            output.mkdir()
            rng = torch.random.get_rng_state().clone()
            result = linked.execute(runtime, protocol, output)
            assert result["comparison"]["aggregate"]["case_count"] == 2
            assert result["comparison"]["aggregate"]["answer_observations"] == 4
            assert result["restoration"]["explicit_apply_undo_history_verified"] is True
            assert linked.reference.loaded_state(runtime) == source_state
            assert torch.equal(torch.random.get_rng_state(), rng)
            assert workspace.patch()["edits"] == [] and runtime.revision == 2
            assert {path.name: linked.arc.digest(path) for path in workspace.source.iterdir() if path.is_file()} == source_files
    finally:
        torch.set_num_threads(threads)
