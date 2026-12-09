"""No-inference publication checks on explicitly authored offline observations."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

from test_linked_reference import NativeFixture


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def publication(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("nwl_linked_publication_fixture", ROOT / "scripts/publish_linked_evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2).encode() + b"\n")


def _measurements(module, model):
    """Create authored strings and derive their exact descriptive case tables."""
    from neural_weight_lab.evaluation import answer_metrics
    from neural_weight_lab.evaluation_suites import summarize_suite

    suite, native = model["suite"], model["native_inputs"]
    tasks = []
    for task in suite["tasks"]:
        rows = task["dataset"]["examples"]
        pairs = {}
        for condition in ("baseline", "current"):
            observations = []
            for index, example in enumerate(rows):
                correct = index % 3 == 0
                if condition == "current" and model["policy"]["changes"] and index == 0:
                    correct = False
                completion = example["target"] + "." if correct else "Authored private wrong answer."
                observations.append({**example, "prompt": native[example["id"]]["rendered_prompt"],
                    "completion": completion, "generated_tokens": 1 if correct else 5, "target_tokens": 1,
                    "metrics": {**answer_metrics(completion, example["answers"]), "mean_target_logprob": -1.5}})
            pairs[condition] = {"examples": observations}
        tasks.append({"id": task["id"], "name": task["name"], "status": "completed", "comparison": pairs,
                      "prompt_manifest": {"examples": [{"id": row["id"], "input_ids": native[row["id"]]["input_ids"]} for row in rows]}})
    report = {"schema": "nwl-evaluation-suite-report-v2", "status": "completed", "suite": suite,
        "suite_sha256": suite["suite_sha256"], "sampling": suite["sampling"], "sampling_sha256": suite["sampling_sha256"],
        "tasks": tasks, "aggregate": summarize_suite(tasks, sampling=suite["sampling"], bootstrap_samples=1000, seed=1729),
        "protocol": {"bootstrap_samples": 1000, "bootstrap_seed": 1729, "bootstrap_confidence": 0.95,
            "sampling_unit": "linked_case", "case_count": 20, "answer_observations": 40,
            "joint_case_resampling": True, "all_tasks_prepared_before_scores": True},
        "restoration": {"restored": True, "workspace_unchanged": True,
                        "rng": {"python": True, "numpy": True, "torch_cpu": True}},
        "applied": False, "winner_selected": False}
    state = module.core.digest(b"Authored fixture state identity; no model execution.")
    restoration = {"all_loaded_weights_flags_gradients_hooks_restored": True, "workspace_overlay_restored": True,
        "explicit_apply_undo_history_verified": True, "error": None, "loaded_state_before_sha256": state,
        "loaded_state_after_sha256": state, "final_workspace_revision": 2 if model["policy"]["changes"] else 0}
    return {"comparison": report, "restoration": restoration,
            "imported_policy": {key: value for key, value in model["policy"].items() if key != "changes"},
            "winner_selected": False, "final_edit_applied": False}


def _frozen_fixture(module, monkeypatch, directory):
    """The existing strict prior importer has separate tests; mock its boundary."""
    from neural_weight_lab.evaluation import parse_dataset
    from neural_weight_lab.evaluation_suites import parse_suite

    root = directory / "repository"
    root.mkdir()
    sources = module.reference.code_identity()
    for name in sources:
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    monkeypatch.setattr(module.reference, "ROOT", root)
    contract = module.reference.source_contract()
    prior_record = {"schema": "authored-offline-prior-observation", "scope": "No model was executed by this fixture."}
    prior_bytes = module.core.canonical_bytes(prior_record) + b"\n"
    prior = {"identity": {"protocol_sha256": module._hash(prior_record), "recovery_attempt": "recovery-attempt03",
                "selected_prior_declaration_sha256": module.reference.RECOVERY_DECLARATION_SHA256,
                "source_recovery_amendment_sha256": module.reference.SOURCE_AMENDMENT_SHA256,
                "artifact_files_sha256": {"authored-prior.json": module.core.digest(prior_bytes)}}, "models": {}}
    policies = {"smollm2": [{"tensor": "model.norm.weight", "indices": [0], "old_value": 1.0, "new_value": 1.125}],
                "qwen2.5": []}
    models = {}
    declaration = module.reference.read_json(root / module.reference.PREDECLARATION)
    selected = []
    for index in range(20):
        source = {"passage": f"Authored publication fixture passage {index}.",
                  "question": f"Does the authored fixture identify {index}?", "answer": index % 2 == 0}
        source_id, case_id, examples = module.reference.make_rows(source, index, declaration["instructions"])
        selected.append({"source_id": source_id, "case_id": case_id, "examples": examples})
    for key in module.MODEL_KEYS:
        changes = policies[key]
        policy = {"changes": changes, "accepted": bool(changes), "coordinates": len(changes),
                  "candidate_sha256": module._hash(changes), "candidate_hash_scheme": "sha256-canonical-json-v1",
                  "effective_l2": 0.125 if changes else 0.0}
        prior["models"][key] = policy
        tasks = [{"id": module.reference.TASK_IDS[form], "name": "Authored " + form + " fixture",
                  "dataset": {"name": "Authored offline observations", "examples": [item["examples"][form] for item in selected]},
                  "split": "holdout", "prompt_format": module.reference.generation.PROMPT_FORMAT,
                  "max_new_tokens": 8, "stop": []} for form in module.reference.FORMS]
        sampling = {"unit": "linked_case", "cases": [{"id": item["case_id"], "members": {
            module.reference.TASK_IDS[form]: item["examples"][form]["id"] for form in module.reference.FORMS}} for item in selected]}
        rows = [item["examples"][form] for item in selected for form in module.reference.FORMS]
        models[key] = {"model": {"repository": "authored/offline-fixture-" + key}, "policy": policy,
            "suite": parse_suite({"schema": "nwl-evaluation-suite-v2", "name": "Authored offline fixture", "tasks": tasks, "sampling": sampling}),
            "all_inputs": parse_dataset({"examples": rows}), "native_inputs": {
                row["id"]: module.reference.generation.native_input(NativeFixture(), row["prompt"]) for row in rows}}

    def authored_prior(path, assets):
        assert assets == []
        if module.core.read_regular(path / "authored-prior.json") != prior_bytes:
            raise ValueError("Authored archived prior identity changed")
        return copy.deepcopy(prior)

    monkeypatch.setattr(module.reference, "import_prior", authored_prior)
    selection = {"seed": 7029, "population": {"selected_cases": 20, "selected_source_ids": [item["source_id"] for item in selected]},
                 "fixture_scope": "Authored offline fixture, not sampled benchmark evidence."}
    plan = {"schema": "nwl-linked-reference-plan-v1", "scientific_predeclaration_sha256": module.reference.PREDECLARATION_SHA256,
        "source_recovery_amendment_sha256": module.reference.SOURCE_AMENDMENT_SHA256,
        "source_recovery_amendment": contract["amendment"], "source_code_sha256": sources, "prior_reference": prior["identity"],
        "assets": [], "packages": {"fixture": "offline"}, "python": "offline-fixture", "environment": {"device": "fixture"},
        "protocol": {"models": models, "selection": selection}}
    plan_hash = module._hash(plan)
    freeze = {"schema": "nwl-linked-reference-freeze-observation-v1", "protocol_sha256": plan_hash,
              "scientific_predeclaration_sha256": module.reference.PREDECLARATION_SHA256,
              "source_recovery_amendment_sha256": module.reference.SOURCE_AMENDMENT_SHA256,
              "public_linked_model_forward_passes": 0, "selection": selection}
    locations = {}
    for key in ("shared", *module.MODEL_KEYS):
        attempt = directory / key / "attempt"
        attempt.mkdir(parents=True)
        locations[key] = attempt
        shutil.copytree(root, attempt / "executed-source")
        _json(attempt / "executed-source-manifest.json", sources)
        (attempt / "imported-prior").mkdir()
        (attempt / "imported-prior/authored-prior.json").write_bytes(prior_bytes)
        _json(attempt / "frozen-plan.json", plan)
        _json(attempt / "freeze-observation.json", freeze)
        _json(attempt.parent / "operational/freeze.stdout.log", {"status": "frozen", **freeze})
        shared = None if key == "shared" else {
            "protocol_sha256": plan_hash,
            "hosted_observation_sha256": module.core.digest((locations["shared"] / "hosted-freeze-observation.json").read_bytes()),
            "freeze_observation_sha256": module.core.digest((locations["shared"] / "freeze-observation.json").read_bytes())}
        hosted = {"schema": "nwl-linked-hosted-freeze-observation-v1", "attempt": module.ATTEMPT,
            "source_commit": "a" * 40, "repository": "authored/offline-fixture", "ref": module.BRANCH,
            "run_id": "123", "run_attempt": "1", "job": "shared-freeze" if key == "shared" else "generation",
            "recorded_at_utc": "2026-12-09T00:00:00+00:00", "protocol_sha256": plan_hash,
            "scientific_predeclaration_sha256": module.reference.PREDECLARATION_SHA256,
            "source_recovery_amendment_sha256": module.reference.SOURCE_AMENDMENT_SHA256,
            "driver_freeze_observation_sha256": module.core.digest((attempt / "freeze-observation.json").read_bytes()),
            "driver_freeze_stdout_sha256": module.core.digest((attempt.parent / "operational/freeze.stdout.log").read_bytes()),
            "public_linked_model_forward_passes_before_freeze": 0, "shared_freeze": shared}
        _json(attempt / "hosted-freeze-observation.json", hosted)
        if key == "shared":
            continue
        model_dir = attempt / key
        raw = _measurements(module, models[key])
        _json(model_dir / "raw-result.json", raw)
        _json(model_dir / "comparison.json", raw["comparison"])
        _json(model_dir / "restoration.json", raw["restoration"])
        _json(model_dir / "execution-started.json", {"protocol_sha256": plan_hash})
        _json(model_dir / "prompt-manifest.json", {"examples": [{"id": name, "input_ids": value["input_ids"]}
              for name, value in models[key]["native_inputs"].items()]})
        summary = {"schema": "nwl-linked-reference-summary-v1", "status": "completed", "error": None,
            "protocol_sha256": plan_hash, "model": models[key]["model"], "selection": selection,
            "scientific_predeclaration_sha256": module.reference.PREDECLARATION_SHA256,
            "source_recovery_amendment_sha256": module.reference.SOURCE_AMENDMENT_SHA256,
            **{field: plan[field] for field in ("source_code_sha256", "prior_reference", "assets", "packages", "python", "environment")},
            "source_files_unchanged": True, "implementation_files_unchanged": True,
            "prior_artifacts_unchanged": True, "archived_sources_unchanged": True,
            "raw_result_sha256": module.core.digest((model_dir / "raw-result.json").read_bytes()), "partial_result_sha256": None,
            "result": module.core._redacted_result(raw), "cost": {"elapsed_seconds": 0.0, "process_peak_rss_bytes": 0}}
        _json(model_dir / "summary.json", summary)
    return root, locations


def _payload(publication, monkeypatch, tmp_path):
    root, locations = _frozen_fixture(publication, monkeypatch, tmp_path)
    payload = publication.build_linked_payload(locations["shared"], root,
        model_attempts={key: locations[key] for key in publication.MODEL_KEYS})
    return payload, root, locations


def test_completed_authored_observations_roundtrip_every_numerical_value_without_text(publication, monkeypatch, tmp_path):
    payload, root, _ = _payload(publication, monkeypatch, tmp_path)
    path = root / "docs/evidence/authored-linked-fixture.json"
    manifest = publication.write_bundle(payload, path)
    actual, files = publication.verify_bundle(path)
    assert publication.core.canonical_bytes(actual) == publication.core.canonical_bytes(payload)
    assert len(manifest["parts"]) > 1
    assert all((path.parent / item["path"]).stat().st_size <= 96_000 for item in manifest["parts"])
    assert len(files) == 1 + len(manifest["parts"]) + len(payload["required_evidence_files_sha256"])
    assert "Authored private wrong answer" not in json.dumps(actual)
    assert "Authored publication fixture passage" not in json.dumps(actual)
    assert manifest["overview"]["models_pooled"] is False
    assert actual["models"]["smollm2"]["result"]["comparison"]["aggregate"]["mean_delta"] < 0
    assert actual["models"]["qwen2.5"]["result"]["comparison"]["aggregate"]["mean_delta"] == 0
    assert actual["models"]["qwen2.5"]["result"]["restoration"]["final_workspace_revision"] == 0
    second = publication.write_bundle(payload, path.with_name("second-fixture.json"))
    assert [item["sha256"] for item in manifest["parts"]] == [item["sha256"] for item in second["parts"]]
    with pytest.raises(FileExistsError, match="immutable"):
        publication.write_bundle(payload, path)


@pytest.mark.parametrize("change", ["raw_hash", "partial", "source", "archive", "imported_prior", "worker_run", "worker_plan_bytes",
                                    "worker_shared", "stdout", "native_tokens", "restoration", "state_identity", "history", "rng",
                                    "policy", "report_status", "aggregate_status", "answer_score", "case_mapping", "case_outcome", "case_totals"])
def test_incomplete_misbound_or_unrestored_workers_cannot_publish(publication, monkeypatch, tmp_path, change):
    root, locations = _frozen_fixture(publication, monkeypatch, tmp_path)
    attempt = locations["smollm2"]
    directory = attempt / "smollm2"
    if change == "source":
        (root / "neural_weight_lab/__init__.py").write_bytes(b"# Changed source fixture\n")
    elif change == "archive":
        (attempt / "executed-source/neural_weight_lab/__init__.py").write_bytes(b"# Changed archive fixture\n")
    elif change == "imported_prior":
        (attempt / "imported-prior/authored-prior.json").write_bytes(b"{}\n")
    elif change == "worker_plan_bytes":
        with (attempt / "frozen-plan.json").open("ab") as stream:
            stream.write(b" ")
    elif change in {"worker_run", "worker_shared"}:
        path = attempt / "hosted-freeze-observation.json"
        value = publication._read(path)
        if change == "worker_run":
            value["run_id"] = "456"
        else:
            value["shared_freeze"]["hosted_observation_sha256"] = "f" * 64
        _json(path, value)
    elif change == "stdout":
        path = attempt.parent / "operational/freeze.stdout.log"
        value = publication._read(path)
        value["public_linked_model_forward_passes"] = 1
        _json(path, value)
    elif change == "native_tokens":
        path = directory / "prompt-manifest.json"
        value = publication._read(path)
        value["examples"][0]["input_ids"].append(99)
        _json(path, value)
    elif change == "partial":
        path = directory / "summary.json"
        value = publication._read(path)
        value["status"] = "failed"
        _json(path, value)
    else:
        raw_path = directory / "raw-result.json"
        raw = publication._read(raw_path)
        if change == "raw_hash":
            raw["final_edit_applied"] = True
        elif change == "restoration":
            raw["restoration"]["workspace_overlay_restored"] = False
        elif change == "state_identity":
            raw["restoration"]["loaded_state_after_sha256"] = "e" * 64
        elif change == "history":
            raw["restoration"]["final_workspace_revision"] = 4
        elif change == "rng":
            raw["comparison"]["restoration"]["rng"]["torch_cpu"] = False
        elif change == "policy":
            raw["imported_policy"]["candidate_sha256"] = "e" * 64
        elif change == "report_status":
            raw["comparison"]["status"] = "failed"
        elif change == "aggregate_status":
            raw["comparison"]["aggregate"]["status"] = "failed"
        elif change == "answer_score":
            raw["comparison"]["tasks"][0]["comparison"]["baseline"]["examples"][0]["metrics"]["normalized_exact_match"] = 0.0
        elif change == "case_mapping":
            raw["comparison"]["aggregate"]["case_results"][0]["members"]["original_instruction"] = "another-case"
        elif change == "case_totals":
            raw["comparison"]["aggregate"]["case_outcomes"]["cases_with_any_regression"] = 0
        else:
            raw["comparison"]["aggregate"]["case_results"][0]["mean_delta"] = 1.0
        _json(raw_path, raw)
        if change != "raw_hash":
            # Preserve internally matching serialization to exercise semantic
            # integrity checks beyond ordinary stale-hash rejection.
            _json(directory / "comparison.json", raw["comparison"])
            _json(directory / "restoration.json", raw["restoration"])
            summary = publication._read(directory / "summary.json")
            summary.update(raw_result_sha256=publication.core.digest(raw_path.read_bytes()),
                           result=publication.core._redacted_result(raw))
            _json(directory / "summary.json", summary)
    with pytest.raises((ValueError, OSError)):
        publication.build_linked_payload(locations["shared"], root,
            model_attempts={key: locations[key] for key in publication.MODEL_KEYS})


@pytest.mark.parametrize("change", ["missing", "modified", "extra", "traversal", "wrong_count", "overview", "retained_partial", "declaration"])
def test_release_bundle_requires_every_bounded_part_and_historical_dependency(publication, monkeypatch, tmp_path, change):
    payload, root, _ = _payload(publication, monkeypatch, tmp_path)
    path = root / "docs/evidence/authored-linked-fixture.json"
    manifest = publication.write_bundle(payload, path)
    part = path.parent / manifest["parts"][0]["path"]
    if change == "missing":
        part.unlink()
    elif change == "modified":
        part.write_bytes(part.read_bytes() + b" ")
    elif change == "extra":
        (part.parent / "extra.json").write_bytes(b"{}")
    elif change == "traversal":
        manifest["parts"][0]["path"] = "../untrusted.json"
    elif change == "wrong_count":
        manifest["parts"][0]["records"] += 1
    elif change == "overview":
        manifest["overview"]["models_pooled"] = True
    elif change == "retained_partial":
        old = next(path.parent.glob("v0.6.0-generation-recovery-attempt02-partial.parts/part-*.json"))
        old.write_bytes(old.read_bytes() + b" ")
    else:
        declaration = path.parent / Path(publication.reference.SOURCE_AMENDMENT).name
        declaration.write_bytes(declaration.read_bytes() + b" ")
    _json(path, manifest)
    with pytest.raises((ValueError, OSError)):
        publication.verify_bundle(path)


@pytest.mark.parametrize("target", ["part", "part_directory", "manifest", "declaration"])
def test_linked_bundle_rejects_symbolic_link_substitution(publication, monkeypatch, tmp_path, target):
    payload, root, _ = _payload(publication, monkeypatch, tmp_path)
    path = root / "docs/evidence/authored-linked-fixture.json"
    manifest = publication.write_bundle(payload, path)
    part = path.parent / manifest["parts"][0]["path"]
    original = {"part": part, "part_directory": part.parent, "manifest": path,
                "declaration": path.parent / Path(publication.reference.SOURCE_AMENDMENT).name}[target]
    moved = tmp_path / ("moved-" + original.name)
    original.rename(moved)
    try:
        original.symlink_to(moved, target_is_directory=target == "part_directory")
    except OSError:
        pytest.skip("Symbolic links are unavailable for this operating-system account")
    with pytest.raises((ValueError, OSError)):
        publication.verify_bundle(path)


@pytest.mark.parametrize("field", ["prompt", "completion", "input_ids", "changes"])
def test_redacted_publication_never_accepts_raw_fields(publication, monkeypatch, tmp_path, field):
    payload, root, _ = _payload(publication, monkeypatch, tmp_path)
    payload["models"]["smollm2"]["result"][field] = "Authored private data"
    with pytest.raises(ValueError, match="Unredacted"):
        publication.write_bundle(payload, root / "docs/evidence/rejected-fixture.json")


def test_partial_report_cannot_be_promoted_by_keeping_a_complete_aggregate(publication, monkeypatch, tmp_path):
    payload, _, _ = _payload(publication, monkeypatch, tmp_path)
    payload["models"]["smollm2"]["result"]["comparison"]["status"] = "failed"
    with pytest.raises(ValueError, match="Incomplete"):
        publication.overview(payload)


@pytest.mark.parametrize("change", ["restoration", "state_identity", "rng", "policy"])
def test_public_overview_requires_consistent_restoration_and_policy_identity(publication, monkeypatch, tmp_path, change):
    payload, root, _ = _payload(publication, monkeypatch, tmp_path)
    result = payload["models"]["smollm2"]["result"]
    if change == "restoration":
        result["restoration"]["all_loaded_weights_flags_gradients_hooks_restored"] = False
    elif change == "state_identity":
        result["restoration"]["loaded_state_after_sha256"] = "e" * 64
    elif change == "rng":
        result["comparison"]["restoration"]["rng"]["python"] = False
    else:
        result["imported_policy"]["accepted"] = False
    with pytest.raises(ValueError, match="inconsistent"):
        publication.write_bundle(payload, root / "docs/evidence/rejected-fixture.json")
