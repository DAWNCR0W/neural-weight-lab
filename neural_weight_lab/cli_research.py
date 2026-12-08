"""File-based v0.3 protocols; downloads are an explicit, separate preparation step."""
from __future__ import annotations

import hashlib
import io
import json
import uuid
from pathlib import Path

from . import __version__

COMMANDS = {"validate-choices", "evaluate-choices", "prepare-arc", "validate-campaign", "campaign", "import-sae"}
MAX_TEXT_BYTES = 2 * 1024 * 1024
MAX_SOURCE_BYTES = 64 * 1024 * 1024


def add_research_commands(commands):
    choices = commands.add_parser("validate-choices", help="Validate a multiple-choice dataset and split identities")
    choices.add_argument("dataset", type=Path)
    evaluate = commands.add_parser("evaluate-choices", help="Compare original/current conditional choice likelihoods")
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--dataset", type=Path, required=True)
    evaluate.add_argument("--patch", type=Path)
    evaluate.add_argument("--split", choices=["edit", "validation", "holdout"], default="holdout")
    evaluate.add_argument("--normalization", choices=["sum", "char", "token"], default="sum")
    evaluate.add_argument("--bootstrap-samples", type=int, default=1000)
    evaluate.add_argument("--seed", type=int, default=1729)
    evaluate.add_argument("--output", type=Path)
    arc = commands.add_parser("prepare-arc", help="Convert a local official ARC Parquet or extracted JSON file; no download")
    arc.add_argument("source", type=Path)
    arc.add_argument("--config", choices=["ARC-Easy", "ARC-Challenge"], default="ARC-Easy")
    arc.add_argument("--source-split", choices=["train", "validation", "test"], default="test")
    arc.add_argument("--split", choices=["edit", "validation", "holdout"], default="holdout")
    arc.add_argument("--limit", type=int, default=64)
    arc.add_argument("--seed", type=int, default=1729)
    arc.add_argument("--output", type=Path, required=True)
    validate = commands.add_parser("validate-campaign", help="Validate an ordered edit campaign before model inference")
    validate.add_argument("plan", type=Path)
    campaign = commands.add_parser("campaign", help="Simulate a frozen sequential-edit plan and one final audit")
    campaign.add_argument("--model", type=Path, required=True)
    campaign.add_argument("--plan", type=Path, required=True)
    campaign.add_argument("--patch", type=Path)
    campaign.add_argument("--output", type=Path)
    sae = commands.add_parser("import-sae", help="Convert an explicitly supported local SAELens ReLU artifact")
    sae.add_argument("--model", type=Path, required=True)
    sae.add_argument("--source", type=Path, required=True)
    sae.add_argument("--destination", type=Path, required=True)
    sae.add_argument("--module", required=True)
    sae.add_argument("--source-url", required=True)
    sae.add_argument("--source-revision", required=True)
    sae.add_argument("--license", dest="license_id", required=True)
    sae.add_argument("--probe-prompt", default="")
    sae.add_argument("--output", type=Path)


def _read_bytes(path, limit):
    if path.stat().st_size > limit:
        raise ValueError(f"{path.name} must be at most {limit} bytes")
    # Bound the read too, so a growing file cannot bypass the stat preflight.
    with path.open("rb") as stream:
        value = stream.read(limit + 1)
    if len(value) > limit:
        raise ValueError(f"{path.name} exceeded the {limit}-byte input limit")
    return value


def _text(path, limit=MAX_TEXT_BYTES):
    return _read_bytes(path, limit).decode("utf-8")


def _new_output(path, directory):
    result = path or Path(".nwl") / directory / f"{uuid.uuid4().hex}.json"
    if result.exists() or result.is_symlink():
        raise ValueError("output already exists; choose a new report path")
    return result


def _write_json(path, value):
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    print(str(path.resolve()))


def _arc_rows(path, raw):
    if path.suffix.lower() != ".parquet":
        from .evaluation import _loads
        rows = _loads(raw.decode("utf-8"))
        if not isinstance(rows, list):
            raise ValueError("Extracted ARC JSON must contain an array of dataset rows")
        return rows
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Reading ARC Parquet requires the evaluation extra: pip install 'neural-weight-lab[evaluation]'") from exc
    try:
        file = pq.ParquetFile(io.BytesIO(raw))
        metadata = file.metadata
        if metadata.num_rows > 20_000:
            raise ValueError("ARC input exceeds the bounded 20,000-row preparation budget")
        uncompressed = sum(metadata.row_group(i).column(j).total_uncompressed_size
                           for i in range(metadata.num_row_groups) for j in range(metadata.num_columns))
        if uncompressed < 0 or uncompressed > MAX_SOURCE_BYTES * 2:
            raise ValueError("ARC Parquet exceeds the decompressed source budget")
        return file.read().to_pylist()
    except (OSError, ValueError):
        raise
    except Exception as exc:
        raise ValueError(f"Cannot read this local ARC Parquet file: {exc}") from exc


def run_research_command(args, parser):
    if args.command not in COMMANDS:
        return False
    try:
        if args.command == "validate-choices":
            from .multiple_choice import validate_multiple_choice
            result = validate_multiple_choice(_text(args.dataset))
            print(json.dumps({key: value for key, value in result.items() if key != "examples"}, ensure_ascii=False, indent=2))
            return True
        if args.command == "validate-campaign":
            from .campaigns import validate_campaign
            result = validate_campaign(_text(args.plan))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return True
        if args.command == "prepare-arc":
            from .benchmarks import import_arc_rows
            output = _new_output(args.output, "datasets")
            raw = _read_bytes(args.source, MAX_SOURCE_BYTES)
            rows = _arc_rows(args.source, raw)
            result = import_arc_rows(rows, config=args.config, source_split=args.source_split,
                split=args.split, limit=args.limit, seed=args.seed, source_file_sha256=hashlib.sha256(raw).hexdigest(),
                source_file=f"{args.config}/{args.source.name}")
            _write_json(output, result)
            return True
        from .runtime import ResearchRuntime
        from .tensors import TensorWorkspace
        output = _new_output(args.output, "campaigns" if args.command == "campaign" else "evaluations")
        # Validate input files before loading the model or creating an SAE artifact.
        if args.command == "evaluate-choices":
            from .multiple_choice import validate_multiple_choice
            dataset = validate_multiple_choice(_text(args.dataset))
        elif args.command == "campaign":
            from .campaigns import validate_campaign
            plan = validate_campaign(_text(args.plan))
        with TensorWorkspace(args.model) as workspace:
            if getattr(args, "patch", None):
                from .evaluation import _loads
                workspace.apply_patch(_loads(_text(args.patch, 16 * 1024 * 1024)))
            runtime = ResearchRuntime(workspace)
            if args.command == "evaluate-choices":
                from .multiple_choice import compare_multiple_choice
                result = compare_multiple_choice(runtime, dataset, split=args.split, normalization=args.normalization,
                    bootstrap_samples=args.bootstrap_samples, seed=args.seed)
            elif args.command == "campaign":
                from .campaigns import run_campaign
                result = run_campaign(runtime, plan)
            else:
                from .sae_adapters import import_saelens
                result = import_saelens(runtime, args.source, args.destination, args.module, args.source_url,
                    args.source_revision, args.license_id, probe_prompt=args.probe_prompt)
                result["committed"] = True
            try:
                result.update(app_version=__version__, weight_patch=workspace.patch())
                _write_json(output, result)
            except Exception as exc:
                if args.command != "import-sae":
                    raise
                # import_saelens has already atomically published this artifact.
                # A failed/partial report write must preserve that outcome and
                # must not invite a second import or overwrite an existing file.
                outcome = {**result, "app_version": __version__, "report_status": "unconfirmed",
                           "report_path": str(output.absolute()), "report_error": f"{type(exc).__name__}: {exc}",
                           "report_warning": "The SAE artifact was saved. Report publication could not be confirmed; inspect the existing artifact_directory instead of repeating import."}
                parser.exit(status=1, message=json.dumps(outcome, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        return True
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
