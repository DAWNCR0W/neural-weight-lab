"""Validated research protocols and asynchronous job routes."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from .atlas import AtlasPlan, _source, run_atlas
from .exact import ExactPlan, open_exact, run_exact
from .exact_api import register_exact_routes
from .exact_query import ExactSearch, search_exact
from .atlas_analysis import AtlasDose, AtlasRoles, run_analysis
from .atlas_api import register_atlas_routes
from .influence import InfluenceRequest


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RuntimeCheckInput(Input):
    """The bounded readiness check has no user-tunable inference parameters."""


Index = Annotated[int, Field(ge=0, strict=True)]


class Example(Input):
    prompt: str = Field(max_length=8192)
    target: str = Field(min_length=1, max_length=2048)
    group: str = Field(default="default", min_length=1, max_length=80)


class DatasetInput(Input):
    dataset: str | list[dict[str, Any]] | dict[str, Any]


class PromptFormatInput(Input):
    mode: Literal["raw", "chat"] = "raw"
    system: str = Field(default="", max_length=2048)
    template_name: str | None = Field(default=None, min_length=1, max_length=128)
    enable_thinking: Annotated[bool, Field(strict=True)] | None = None


class BenchmarkInput(DatasetInput):
    split: Literal["edit", "validation", "holdout"] = "holdout"
    max_new_tokens: int = Field(default=32, ge=1, le=128)
    stop: list[str] = Field(default_factory=lambda: ["\n"], max_length=8)
    bootstrap_samples: int = Field(default=1000, ge=100, le=5000)
    seed: int = Field(default=1729, ge=0, le=2**32 - 1)
    prompt_format: PromptFormatInput = Field(default_factory=PromptFormatInput)


class SuiteInput(Input):
    suite: str | dict[str, Any]


class EvaluationSuiteInput(SuiteInput):
    bootstrap_samples: int = Field(default=1000, ge=100, le=5000)
    seed: int = Field(default=1729, ge=0, le=2**32 - 1)


class MultipleChoiceInput(DatasetInput):
    split: Literal["edit", "validation", "holdout"] = "holdout"
    normalization: Literal["sum", "char", "token"] = "sum"
    bootstrap_samples: int = Field(default=1000, ge=100, le=5000)
    seed: int = Field(default=1729, ge=0, le=2**32 - 1)


class CampaignInput(Input):
    plan: str | dict[str, Any]


class SemanticExample(Input):
    id: str = Field(min_length=1, max_length=80)
    prompt: str = Field(max_length=8192)
    target: str = Field(min_length=1, max_length=2048)
    preserve_target: str = Field(min_length=1, max_length=2048)
    label: Annotated[int, Field(ge=0, le=1, strict=True)]
    split: Literal["discovery", "holdout"]


class SemanticInput(Input):
    artifact_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    examples: list[SemanticExample] = Field(min_length=8, max_length=64)
    feature_index: Index
    hypothesis: str = Field(min_length=1, max_length=240)
    threshold: FiniteFloat | None = None
    injection: FiniteFloat | None = None
    max_delta_l2: FiniteFloat = Field(default=4.0, gt=0, le=100)
    permutation_samples: int = Field(default=1000, ge=100, le=5000)
    seed: int = Field(default=1729, ge=0, le=2**32 - 1)


class AlignmentExample(Input):
    prompt: str = Field(max_length=8192)
    target: str = Field(min_length=1, max_length=2048)


class FrameworkAlignmentInput(Input):
    examples: list[AlignmentExample] = Field(min_length=1, max_length=8)
    profiles: list[Literal["raw", "legacy_centered"]] = Field(default_factory=lambda: ["raw", "legacy_centered"], min_length=1, max_length=2)
    prepend_bos: Annotated[bool, Field(strict=True)] = True


class SAEImportInput(Input):
    source_path: str = Field(min_length=1, max_length=4096)
    module: str = Field(min_length=1, max_length=2048)
    source_url: str = Field(min_length=1, max_length=2048)
    source_revision: str = Field(min_length=1, max_length=256)
    license_id: str = Field(min_length=1, max_length=256)
    probe_prompt: str = Field(default="", max_length=8192)


class Coordinate(Input):
    indices: list[Index] = Field(max_length=32)
    direction: FiniteFloat


class DirectionalInput(Input):
    examples: list[Example] = Field(min_length=1, max_length=64)
    tensor: str = Field(min_length=1, max_length=2048)
    coordinates: list[Coordinate] = Field(min_length=1, max_length=4096)
    step_size: FiniteFloat = Field(default=0.01, gt=0, le=1)
    probe_size: FiniteFloat = Field(default=0.005, gt=0, le=1)


class GuardedInput(Input):
    target_examples: list[Example] = Field(min_length=1, max_length=32)
    preserve_examples: list[Example] = Field(min_length=1, max_length=32)
    holdout_examples: list[Example] = Field(min_length=1, max_length=32)
    tensor: str = Field(min_length=1, max_length=2048)
    step_size: FiniteFloat = Field(default=0.01, gt=0, le=1)
    max_parameters: int = Field(default=1024, ge=1, le=4096)
    max_preserve_drop: FiniteFloat = Field(default=0.001, ge=0, le=100)
    max_holdout_drop: FiniteFloat = Field(default=0.001, ge=0, le=100)
    min_target_gain: FiniteFloat = Field(default=0, ge=0, le=100)
    max_backtracks: int = Field(default=8, ge=0, le=12)


class ActivationPatchInput(Input):
    clean_prompt: str = Field(max_length=8192)
    corrupted_prompt: str = Field(max_length=8192)
    target: str = Field(min_length=1, max_length=2048)
    module: str = Field(min_length=1, max_length=2048)
    clean_positions: list[Index] | None = Field(default=None, max_length=64)
    corrupt_positions: list[Index] | None = Field(default=None, max_length=64)
    features: list[Index] | None = Field(default=None, max_length=4096)


class ProfileExample(Example):
    label: Annotated[int, Field(ge=0, le=1, strict=True)]
    split: Literal["discovery", "holdout"]


class ProfileInput(Input):
    module: str = Field(min_length=1, max_length=2048)
    examples: list[ProfileExample] = Field(min_length=4, max_length=64)
    top_k: int = Field(default=6, ge=1, le=16)


class SAETrainInput(Input):
    module: str = Field(min_length=1, max_length=2048)
    train_examples: list[Example] = Field(min_length=2, max_length=64)
    holdout_examples: list[Example] = Field(min_length=2, max_length=64)
    n_features: int = Field(default=64, ge=2, le=256)
    steps: int = Field(default=100, ge=1, le=1000)
    l1: FiniteFloat = Field(default=0.01, ge=0, le=10)
    seed: int = Field(default=1729, ge=0, le=2**32 - 1)


class SAEEvaluateInput(Input):
    artifact_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    examples: list[Example] = Field(min_length=1, max_length=64)
    feature_index: Index | None = None
    feature_scale: FiniteFloat = Field(default=0.0, ge=-10, le=10)


class CertificateInput(Input):
    prompt: str = Field(max_length=8192)
    coordinates: list[Annotated[list[Index], Field(min_length=2, max_length=2)]] = Field(min_length=1, max_length=4096)
    epsilon: FiniteFloat = Field(default=0.01, ge=0, le=1)


MODELS = {"atlas_exact": ExactPlan, "atlas_exact_search": ExactSearch,
          "atlas_roles": AtlasRoles, "atlas_dose": AtlasDose, "atlas": AtlasPlan, "influence": InfluenceRequest, "benchmark": BenchmarkInput, "directional": DirectionalInput,
          "guarded_optimize": GuardedInput, "activation_patch": ActivationPatchInput,
          "profile": ProfileInput, "sae_train": SAETrainInput, "sae_evaluate": SAEEvaluateInput,
          "certificate": CertificateInput, "multiple_choice": MultipleChoiceInput,
          "campaign": CampaignInput, "sae_import": SAEImportInput,
          "replication": CampaignInput, "semantic_validate": SemanticInput,
          "framework_alignment": FrameworkAlignmentInput, "runtime_check": RuntimeCheckInput,
          "evaluation_suite": EvaluationSuiteInput}

COMPLETE_EVIDENCE_KINDS = {"atlas_exact", "atlas_exact_search", "atlas_dose", "atlas_roles", "atlas", "influence", "replication", "semantic_validate", "framework_alignment", "runtime_check",
                           "benchmark", "evaluation_suite"}


class JobInput(Input):
    kind: Literal["atlas_exact", "atlas_exact_search", "atlas_dose", "atlas_roles", "atlas", "influence", "benchmark", "directional", "guarded_optimize", "activation_patch", "profile", "sae_train", "sae_evaluate", "certificate", "multiple_choice", "campaign", "sae_import", "replication", "semantic_validate", "framework_alignment", "runtime_check", "evaluation_suite"]
    payload: dict[str, Any]
    session_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    revision: int = Field(ge=0)


def _audit_tokenizer_identity(result):
    """Conservative token comparability; absent provenance never means equal."""
    provenance = result.get("runtime")
    leakage = result.get("leakage_checks")
    if not isinstance(provenance, dict) or not isinstance(leakage, dict):
        return None
    from .campaigns import PROMPT_FINGERPRINT_SCHEME
    if leakage.get("prompt_fingerprint_scheme") != PROMPT_FINGERPRINT_SCHEME:
        return None
    metadata = provenance.get("metadata")
    backend = provenance.get("backend")
    if backend not in {"torch-demo", "transformers"} or not isinstance(metadata, list) or not 1 <= len(metadata) <= 128:
        return None
    entries = []
    for entry in metadata:
        if not isinstance(entry, dict):
            return None
        name, digest = entry.get("name"), entry.get("sha256")
        if (not isinstance(name, str) or not name or len(name) > 512
                or not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None):
            return None
        entries.append((name, digest))
    names = {name for name, _ in entries}
    if len(names) != len(entries):
        return None
    if backend == "torch-demo" and "nwl_model.json" not in names:
        return None
    if backend == "transformers" and not any(
        name in {"tokenizer.json", "vocab.json", "vocab.txt"} or name.endswith((".model", ".tiktoken")) for name in names
    ):
        return None
    # Include all recorded metadata, including fallback-token/model config. This
    # may miss a shared tokenizer, but never treats bare integer IDs as identity.
    payload = {"backend": backend, "metadata": sorted(entries), "scheme": PROMPT_FINGERPRINT_SCHEME}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _audit_normalized_prompts(result):
    from .evaluation import normalized_text
    plan = result.get("plan")
    rows = plan.get("audit_examples") if isinstance(plan, dict) else None
    if not isinstance(rows, list) or not 1 <= len(rows) <= 32:
        return set()
    prompts = [row.get("prompt") if isinstance(row, dict) else None for row in rows]
    if any(not isinstance(prompt, str) or len(prompt) > 8192 for prompt in prompts):
        return set()
    return {hashlib.sha256(normalized_text(prompt).encode("utf-8")).hexdigest() for prompt in prompts}


def _audit_token_hashes(result):
    values = result.get("audit_prompt_token_sha256")
    if (not isinstance(values, list) or not 1 <= len(values) <= 32
            or any(not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None for value in values)):
        return set()
    return set(values)


def _saved_audit_reuse(result, records):
    """Classify declared overlap separately from previously evaluated audits."""
    identity = _audit_tokenizer_identity(result)
    tokens, texts = _audit_token_hashes(result), _audit_normalized_prompts(result)
    campaigns = []
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not isinstance(record.get("result"), dict):
            continue
        if record.get("kind") == "campaign":
            campaigns.append(record)
        elif record.get("kind") == "replication":
            cells = record["result"].get("cells")
            if isinstance(cells, list) and len(cells) <= 12:
                campaigns.extend({"id": record["id"], "result": cell["campaign_result"]}
                                 for cell in cells if isinstance(cell, dict)
                                 and isinstance(cell.get("campaign_result"), dict))
    reused, token_reused, text_reused, declared, unknown = [], [], [], [], []
    evaluated, comparable = 0, 0
    for record in campaigns:
        previous = record["result"]
        token_compatible = identity is not None and identity == _audit_tokenizer_identity(previous)
        token_overlap = token_compatible and bool(tokens.intersection(_audit_token_hashes(previous)))
        text_overlap = bool(texts.intersection(_audit_normalized_prompts(previous)))
        observed = previous.get("audit_evaluated")
        if observed is True:
            evaluated += 1
            comparable += int(token_compatible)
            if token_overlap:
                token_reused.append(record["id"])
            if text_overlap:
                text_reused.append(record["id"])
            if token_overlap or text_overlap:
                reused.append(record["id"])
        elif token_overlap or text_overlap:
            (declared if observed is False else unknown).append(record["id"])
    def unique(values):
        return list(dict.fromkeys(values))
    return {"overlapping_experiment_ids": unique(reused),
            "evaluated_token_overlap_experiment_ids": unique(token_reused),
            "evaluated_normalized_text_overlap_experiment_ids": unique(text_reused),
            "declared_only_overlap_experiment_ids": unique(declared),
            "unknown_evaluation_overlap_experiment_ids": unique(unknown),
            "records_checked": len({record["id"] for record in campaigns}), "evaluated_records_checked": evaluated,
            "campaign_observations_checked": len(campaigns),
            "token_compatible_evaluated_records_checked": comparable,
            "current_audit_evaluated": result.get("audit_evaluated") is True,
            "tokenizer_identity_sha256": identity,
            "audit_normalized_prompt_sha256": sorted(texts),
            "scope": "Saved campaigns and returned campaign cells in replication records in this workspace's bounded journal only. Evaluated counts concern campaign observations, which may share a record. Evaluated overlaps require audit_evaluated=true; declared-only overlaps do not establish observation. Token matches require identical backend, recorded model/tokenizer metadata and fingerprint scheme. Text matches compare exact NFKC/casefold/whitespace-normalized prompts across models, irrespective of targets. Unreturned failed/cancelled, missing and external uses are unknown; zero matches is not proof of an untouched audit."}


def _saved_semantic_reuse(result, records):
    """Expose prior held-out observations without certifying independence."""
    from .evaluation import normalized_text
    from .semantic_validation import NORMALIZED_PROMPT_FINGERPRINT_SCHEME

    def digests(values):
        if (not isinstance(values, list) or not 1 <= len(values) <= 64
                or any(not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None for value in values)):
            return set()
        return set(values)

    def identity(value):
        holdout = value.get("holdout")
        return _audit_tokenizer_identity({"runtime": value.get("runtime_provenance"),
            "leakage_checks": holdout if isinstance(holdout, dict) else {}})

    plan = result.get("frozen_plan", {})
    rows = plan.get("request", {}).get("examples", [])
    all_tokens = plan.get("prompt_token_sha256", [])
    comparable_rows = isinstance(rows, list) and isinstance(all_tokens, list) and len(rows) == len(all_tokens) <= 64
    current = {}
    for split in ("discovery", "holdout"):
        selected = [(row, token) for row, token in zip(rows, all_tokens)
                    if isinstance(row, dict) and row.get("split") == split] if comparable_rows else []
        current[split] = {
            "tokens": digests([token for _, token in selected]),
            "texts": {hashlib.sha256(normalized_text(row["prompt"]).encode()).hexdigest()
                      for row, _ in selected if isinstance(row.get("prompt"), str) and len(row["prompt"]) <= 8192}}
    current_identity = identity(result)
    checked, evaluated, comparable = 0, 0, 0
    overlaps, unknown = [], []
    for record in records:
        if (not isinstance(record, dict) or record.get("kind") != "semantic_validate"
                or not isinstance(record.get("id"), str) or not isinstance(record.get("result"), dict)):
            continue
        previous = record["result"]
        heldout = previous.get("holdout")
        if not isinstance(heldout, dict):
            continue
        checked += 1
        token_compatible = current_identity is not None and current_identity == identity(previous)
        previous_tokens = digests(heldout.get("prompt_token_sha256")) if token_compatible else set()
        previous_texts = (digests(heldout.get("normalized_prompt_sha256"))
                          if heldout.get("normalized_prompt_fingerprint_scheme") == NORMALIZED_PROMPT_FINGERPRINT_SCHEME else set())
        shared = {split: {"normalized_prompt_sha256": sorted(value["texts"] & previous_texts),
                          "prompt_token_sha256": sorted(value["tokens"] & previous_tokens)}
                  for split, value in current.items()}
        if heldout.get("evaluated") is True:
            evaluated += 1
            comparable += int(token_compatible)
            if any(values["normalized_prompt_sha256"] or values["prompt_token_sha256"] for values in shared.values()):
                overlaps.append({"experiment_id": record["id"], "current_splits": shared})
        elif any(values["normalized_prompt_sha256"] or values["prompt_token_sha256"] for values in shared.values()):
            unknown.append(record["id"])
    return {"overlapping_experiment_ids": list(dict.fromkeys(row["experiment_id"] for row in overlaps)),
            "evaluated_holdout_overlaps": overlaps, "unknown_evaluation_overlap_experiment_ids": unknown,
            "records_checked": checked, "evaluated_records_checked": evaluated,
            "token_compatible_evaluated_records_checked": comparable, "tokenizer_identity_sha256": current_identity,
            "scope": "Saved semantic-hypothesis records in this workspace's bounded journal only. Compare current discovery and holdout prompts with explicitly evaluated prior holdouts, irrespective of labels, feature or target. Token matches require identical recorded backend/model/tokenizer metadata and fingerprint scheme. Normalized text matches require the recorded NFKC/casefold/whitespace scheme. Other protocols, missing/failed records, paraphrases and external uses remain unknown; zero matches does not certify untouched data."}


def register_research_routes(app, lab):
    register_atlas_routes(app, lab)
    register_exact_routes(app, lab)

    def artifact_path(identifier):
        if not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise ValueError("Invalid SAE artifact identifier.")
        directory = lab.sae_dir / identifier
        if lab.sae_dir.is_symlink() or directory.is_symlink() or directory.resolve().parent != lab.sae_dir.resolve():
            raise ValueError("SAE artifacts must remain inside the workspace.")
        return directory

    def run(kind, payload, check_cancel):
        runtime = lab.require_runtime()
        values = payload.model_dump()
        if kind in {"atlas_exact", "atlas_exact_search"}:
            lab.exact_snapshot = {"state": lab.state(), "source": _source(runtime.workspace, runtime)}
            try:
                if kind == "atlas_exact":
                    return run_exact(runtime, lab.work_dir, payload, cancel_check=check_cancel)
                with open_exact(runtime.workspace, lab.work_dir, payload.scan_id) as scan:
                    result = search_exact(scan, payload, cancel_check=check_cancel)
                    return {**result, "execution": scan.plan["execution"]}
            finally:
                lab.exact_snapshot = None
        if kind in {"atlas_dose", "atlas_roles"}:
            return run_analysis(runtime, lab.work_dir, payload, cancel_check=check_cancel)
        if kind == "atlas":
            return run_atlas(runtime, lab.work_dir, payload, cancel_check=check_cancel)
        if kind == "influence":
            from .influence import run_influence
            return run_influence(runtime, payload, cancel_check=check_cancel)
        if kind == "runtime_check":
            return runtime.verify(cancel_check=check_cancel)
        if kind == "benchmark":
            from .evaluation import _partial_result, compare_evaluation, parse_dataset
            from .prompting import prepare_prompt_dataset
            dataset = parse_dataset(values.pop("dataset"))
            effective, manifest = prepare_prompt_dataset(runtime, dataset, values.pop("prompt_format"),
                                                         check_cancel=check_cancel)
            try:
                result = compare_evaluation(runtime, effective, check_cancel=check_cancel, **values)
            except BaseException as exc:
                partial = getattr(exc, "partial_result", None)
                if isinstance(partial, dict) and partial.get("schema") == "nwl-evaluation-report-v1":
                    partial.update(source_dataset_sha256=dataset["dataset_sha256"], prompt_manifest=manifest)
                    exc.partial_result = _partial_result(partial, partial.get("phase", "comparison"), exc)
                raise
            result.update(source_dataset_sha256=dataset["dataset_sha256"], prompt_manifest=manifest)
            return result
        if kind == "evaluation_suite":
            from .evaluation_suites import compare_suite
            return compare_suite(runtime, check_cancel=check_cancel,
                                 progress=getattr(check_cancel, "report_progress", None), **values)
        if kind == "multiple_choice":
            from .multiple_choice import compare_multiple_choice
            return compare_multiple_choice(runtime, check_cancel=check_cancel, **values)
        if kind == "campaign":
            from .campaigns import run_campaign
            result = run_campaign(runtime, values["plan"], cancel_check=check_cancel)
            result["saved_audit_reuse"] = _saved_audit_reuse(result, lab.experiments())
            if result["saved_audit_reuse"]["overlapping_experiment_ids"]:
                observation = "This run evaluated its audit." if result["audit_evaluated"] else "This run did not evaluate its declared audit."
                result.setdefault("warnings", []).append("Final audit inputs overlap an evaluated audit in a previous saved campaign. " + observation + " Reusing observed audit results for tuning compromises independence.")
            return result
        if kind == "replication":
            from .replication import run_replication
            result = run_replication(runtime, values["plan"], cancel_check=check_cancel)
            annotate_replication(result)
            return result
        if kind == "semantic_validate":
            from .semantic_validation import validate_semantic_hypothesis
            identifier = values.pop("artifact_id")
            result = validate_semantic_hypothesis(runtime, artifact_path(identifier), cancel=check_cancel, **values)
            result["saved_holdout_reuse"] = _saved_semantic_reuse(result, lab.experiments())
            if result["saved_holdout_reuse"]["overlapping_experiment_ids"]:
                result.setdefault("warnings", []).append("Current discovery or holdout inputs overlap a previously evaluated semantic holdout in the saved journal. Further tuning against observed outcomes compromises independence.")
            return {**result, "artifact_id": identifier}
        if kind == "framework_alignment":
            from .framework_alignment import verify_framework_alignment
            return verify_framework_alignment(runtime, cancel=check_cancel, **values)
        if kind == "sae_import":
            from .app import _inside
            from .sae_adapters import import_saelens
            source = _inside(lab.models_dir.resolve(), values.pop("source_path"))
            identifier = uuid.uuid4().hex
            result = import_saelens(runtime, source, artifact_path(identifier), cancel=check_cancel, **values)
            return {**result, "artifact_id": identifier}
        if kind == "directional":
            return runtime.directional_sensitivity(cancel_check=check_cancel, **values)
        if kind == "guarded_optimize":
            return runtime.optimize_guarded(cancel_check=check_cancel, **values)
        if kind == "certificate":
            from .certificates import certify_frozen_head
            return certify_frozen_head(runtime, cancel_check=check_cancel, **values)
        from . import interpretability
        if kind == "activation_patch":
            return interpretability.activation_patch(runtime, cancel=check_cancel, **values)
        if kind == "profile":
            return interpretability.contrastive_profile(runtime, cancel=check_cancel, **values)
        if kind == "sae_train":
            identifier = uuid.uuid4().hex
            result = interpretability.train_sae(runtime, directory=artifact_path(identifier), cancel=check_cancel, **values)
            return {**result, "artifact_id": identifier}
        identifier = values.pop("artifact_id")
        result = interpretability.evaluate_sae(runtime, artifact_path(identifier), cancel=check_cancel, **values)
        return {**result, "artifact_id": identifier}

    def annotate_replication(result):
        records = lab.experiments()
        for cell in result.get("cells", []):
            campaign = cell.get("campaign_result")
            if isinstance(campaign, dict):
                campaign["saved_audit_reuse"] = _saved_audit_reuse(campaign, records)
                if campaign["saved_audit_reuse"]["overlapping_experiment_ids"]:
                    result.setdefault("warnings", []).append(
                        f"Cell {cell.get('id', 'unknown')} reuses audit inputs observed in a prior saved experiment. The fixed plan does not establish a fresh independent audit.")

    @app.post("/api/datasets/validate")
    def validate_dataset(data: DatasetInput):
        from .evaluation import parse_dataset
        return parse_dataset(data.dataset)

    @app.post("/api/datasets/validate-choices")
    def validate_choices(data: DatasetInput):
        from .multiple_choice import validate_multiple_choice
        return validate_multiple_choice(data.dataset)

    @app.post("/api/evaluation-suite/validate")
    def validate_evaluation_suite(data: SuiteInput):
        from .evaluation_suites import parse_suite
        return parse_suite(data.suite)

    @app.post("/api/campaigns/validate")
    def validate_campaign_plan(data: CampaignInput):
        from .campaigns import validate_campaign
        return validate_campaign(data.plan)

    @app.post("/api/replications/validate")
    def validate_replication_plan(data: CampaignInput):
        from .replication import validate_replication
        return validate_replication(data.plan)

    @app.get("/api/resources")
    def resources(tensor: str | None = None, analysis: str = "inference",
                  selected_parameters: int = Query(1, ge=1, le=4096)):
        with lab.idle():
            return lab.require_runtime().resource_estimate(tensor, analysis, selected_parameters)

    @app.get("/api/modules")
    def modules():
        with lab.idle():
            runtime = lab.require_runtime()
            runtime._ensure_model()
            return {"modules": [{"name": name, "type": type(module).__name__}
                                for name, module in runtime.model.named_modules() if name][:5000],
                    "revision": runtime.revision,
                    "scope": "Listed modules may have unsupported output shapes; intervention validates each run."}

    @app.post("/api/jobs", status_code=202)
    def submit_job(data: JobInput):
        try:
            payload = MODELS[data.kind].model_validate(data.payload)
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
        if lab.session_id != data.session_id or not lab.workspace or lab.workspace.revision != data.revision:
            raise HTTPException(409, "Model session or revision changed. Refresh before starting an experiment.")

        def runner(check_cancel):
            with lab.lock:
                check_cancel()
                if lab.session_id != data.session_id or lab.require_workspace().revision != data.revision:
                    raise ValueError("Queued experiment is stale: model session or revision changed.")
                try:
                    result = run(data.kind, payload, check_cancel)
                except BaseException as exc:
                    from .jobs import partial_evidence
                    partial = partial_evidence(exc)
                    if partial is not None and data.kind in {"replication", "evaluation_suite", "benchmark"}:
                        try:
                            if data.kind == "replication":
                                annotate_replication(partial)
                            record = lab.record(data.kind, payload.model_dump(), partial)
                            partial.update(experiment_id=record["id"], journal_status="recorded")
                        except Exception:
                            logging.getLogger(__name__).exception("Could not confirm incomplete %s journal", data.kind)
                            partial.update(experiment_id=None, journal_status="unconfirmed",
                                           journal_warning="Incomplete evidence remains in this job, but its journal record could not be confirmed. The study has no complete aggregate.")
                        exc.partial_result = partial
                    raise
                # SAE save is itself a complete result. A late cancellation
                # after its atomic rename still records that finished artifact.
                artifact_committed = data.kind in {"sae_train", "sae_import"}
                if artifact_committed:
                    result = {**result, "committed": True}
                elif data.kind not in COMPLETE_EVIDENCE_KINDS:
                    check_cancel()
                try:
                    # Atlas protocols distinguish omitted options (e.g. a natural-language
                    # direction or an unchanged scan on resume) from explicit defaults.
                    inputs = payload.model_dump(exclude_unset=data.kind.startswith("atlas"))
                    record = lab.record(data.kind, inputs, result)
                except Exception:
                    if data.kind in COMPLETE_EVIDENCE_KINDS:
                        logging.getLogger(__name__).exception("Completed %s measurement; journal persistence failed", data.kind)
                        return {**result, "experiment_id": None, "journal_status": "unconfirmed",
                                "journal_warning": "Measurement completed and its evidence remains in this job, but journal persistence could not be confirmed. Save this result before closing the server; repeating the run observes the same data again and does not create fresh evidence."}
                    if not artifact_committed:
                        raise
                    logging.getLogger(__name__).exception("Saved SAE artifact %s; journal persistence failed", result["artifact_id"])
                    return {**result, "experiment_id": None, "journal_status": "unconfirmed",
                            "journal_warning": "The SAE artifact was saved, but its experiment record could not be confirmed. Use the existing artifact_id or artifact_directory to inspect or evaluate it; repeating this operation creates another artifact."}
                if artifact_committed:
                    return {**result, "experiment_id": record["id"], "journal_status": "recorded", "journal_warning": None}
                if data.kind in COMPLETE_EVIDENCE_KINDS:
                    return {**result, "experiment_id": record["id"], "journal_status": "recorded", "journal_warning": None}
                return {**result, "experiment_id": record["id"]}

        return lab.jobs.submit(data.kind, data.session_id, data.revision, runner)

    @app.get("/api/influence/history")
    def influence_history(query: str = Query(default="", max_length=256),
                          limit: int = Query(default=30, ge=1, le=100), current_only: bool = False):
        from .influence_history import search_history
        return search_history(lab, query, limit=limit, current_only=current_only)

    @app.get("/api/jobs")
    async def jobs():
        snapshot = lab.jobs.list()
        return {"jobs": snapshot, "busy": any(j["status"] in {"queued", "running"} for j in snapshot),
                "cancellation": "Cooperative: current kernel finishes before temporary state is restored."}

    @app.get("/api/jobs/{identifier}")
    async def job(identifier: str):
        return lab.jobs.get(identifier)

    @app.post("/api/jobs/{identifier}/cancel")
    async def cancel_job(identifier: str):
        return lab.jobs.cancel(identifier)

    @app.get("/api/sae")
    def sae_artifacts():
        if lab.sae_dir.is_symlink():
            raise ValueError("SAE artifact root must not be a symbolic link.")
        candidates = []
        for path in lab.sae_dir.glob("*/nwl_sae.json"):
            try:
                if path.is_symlink() or path.parent.is_symlink():
                    continue
                stat = path.stat()
                if stat.st_size <= 1_048_576:
                    candidates.append((stat.st_mtime_ns, path))
            except OSError:
                continue
        artifacts = []
        for _, path in sorted(candidates, key=lambda item: (item[0], item[1].parent.name), reverse=True)[:128]:
            try:
                artifacts.append({"id": path.parent.name, "manifest": json.loads(path.read_text(encoding="utf-8"))})
            except (ValueError, OSError):
                continue
        return {"artifacts": artifacts}

    @app.get("/api/sae/{identifier}/{filename}")
    def download_sae(identifier: str, filename: Literal["nwl_sae.json", "sae.safetensors", "source_cfg.json"]):
        path = artifact_path(identifier) / filename
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError("SAE artifact not found.")
        return FileResponse(Path(path), filename=f"{identifier}-{filename}")
