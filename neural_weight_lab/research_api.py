"""Validated research protocols and asynchronous job routes."""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


Index = Annotated[int, Field(ge=0, strict=True)]


class Example(Input):
    prompt: str = Field(max_length=8192)
    target: str = Field(min_length=1, max_length=2048)
    group: str = Field(default="default", min_length=1, max_length=80)


class DatasetInput(Input):
    dataset: str | list[dict[str, Any]] | dict[str, Any]


class BenchmarkInput(DatasetInput):
    split: Literal["edit", "validation", "holdout"] = "holdout"
    max_new_tokens: int = Field(default=32, ge=1, le=128)
    stop: list[str] = Field(default_factory=lambda: ["\n"], max_length=8)
    bootstrap_samples: int = Field(default=1000, ge=100, le=5000)
    seed: int = Field(default=1729, ge=0, le=2**32 - 1)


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


MODELS = {"benchmark": BenchmarkInput, "directional": DirectionalInput,
          "guarded_optimize": GuardedInput, "activation_patch": ActivationPatchInput,
          "profile": ProfileInput, "sae_train": SAETrainInput, "sae_evaluate": SAEEvaluateInput,
          "certificate": CertificateInput}


class JobInput(Input):
    kind: Literal["benchmark", "directional", "guarded_optimize", "activation_patch", "profile", "sae_train", "sae_evaluate", "certificate"]
    payload: dict[str, Any]
    session_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    revision: int = Field(ge=0)


def register_research_routes(app, lab):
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
        if kind == "benchmark":
            from .evaluation import compare_evaluation, parse_dataset
            dataset = parse_dataset(values.pop("dataset"))
            return compare_evaluation(runtime, dataset, check_cancel=check_cancel, **values)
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

    @app.post("/api/datasets/validate")
    def validate_dataset(data: DatasetInput):
        from .evaluation import parse_dataset
        return parse_dataset(data.dataset)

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
                result = run(data.kind, payload, check_cancel)
                # SAE save is itself a complete result. A late cancellation
                # after its atomic rename still records that finished artifact.
                if data.kind != "sae_train":
                    check_cancel()
                record = lab.record(data.kind, payload.model_dump(), result)
                return {**result, "experiment_id": record["id"]}

        return lab.jobs.submit(data.kind, data.session_id, data.revision, runner)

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
    def download_sae(identifier: str, filename: Literal["nwl_sae.json", "sae.safetensors"]):
        path = artifact_path(identifier) / filename
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError("SAE artifact not found.")
        return FileResponse(Path(path), filename=f"{identifier}-{filename}")
