"""Small CLI; the server deliberately binds only to loopback."""

import argparse
import json
import os
import uuid
from pathlib import Path

from . import __version__


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _runtime_options(parser) -> None:
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"],
                        help="Execution device; overrides NWL_DEVICE for this process")
    parser.add_argument("--max-runtime-parameters", type=_positive_integer,
                        help="Explicit execution size limit; overrides NWL_MAX_RUNTIME_PARAMETERS")
    parser.add_argument("--memory-budget-mb", type=_positive_integer,
                        help="Known-buffer preflight budget in MiB, not a bound on total peak memory")


def _apply_runtime_options(args) -> None:
    for field, variable in (("device", "NWL_DEVICE"),
                            ("max_runtime_parameters", "NWL_MAX_RUNTIME_PARAMETERS"),
                            ("memory_budget_mb", "NWL_MEMORY_BUDGET_MB")):
        value = getattr(args, field, None)
        if value is not None:
            os.environ[variable] = str(value)


def main() -> None:
    parser = argparse.ArgumentParser(prog="nwl", description="Neural Weight Lab — local weight research")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start the local workbench")
    serve.add_argument("--models-dir", type=Path, default=Path("models"))
    serve.add_argument("--workspace", type=Path, default=Path(".nwl"))
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--demo", action="store_true", help="Create and open the tiny offline demo")
    _runtime_options(serve)
    check = commands.add_parser("check-model", help="Inspect local compatibility; optionally load and verify one forward pass")
    check.add_argument("model", type=Path)
    check.add_argument("--load", action="store_true", help="Validate exact parameter binding and a bounded finite forward pass")
    check.add_argument("--output", type=Path, help="New JSON report; otherwise print JSON to stdout")
    _runtime_options(check)
    demo = commands.add_parser("demo", help="Create the reproducible offline model")
    demo.add_argument("--output", type=Path, default=Path("models/tiny-demo"))
    validate = commands.add_parser("validate-dataset", help="Validate JSON/JSONL splits and duplicate prompts")
    validate.add_argument("dataset", type=Path)
    evaluate = commands.add_parser("evaluate", help="Compare original and edited weights on an explicit dataset split")
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--dataset", type=Path, required=True)
    evaluate.add_argument("--patch", type=Path, help="Apply a verified sparse patch in memory before comparison")
    evaluate.add_argument("--split", choices=["edit", "validation", "holdout"], default="holdout")
    evaluate.add_argument("--max-new-tokens", type=int, default=32)
    evaluate.add_argument("--bootstrap-samples", type=int, default=1000)
    evaluate.add_argument("--seed", type=int, default=1729)
    evaluate.add_argument("--output", type=Path, help="New JSON report; existing files are never overwritten")
    from .cli_research import add_research_commands, run_research_command
    add_research_commands(commands)
    args = parser.parse_args()
    _apply_runtime_options(args)
    if args.command == "check-model":
        from .cli_models import check_model
        check_model(args, parser)
        return
    if run_research_command(args, parser):
        return
    if args.command in {"evaluate", "validate-dataset"}:
        from .evaluation import MAX_DATASET_BYTES, compare_evaluation, parse_dataset
        try:
            if args.dataset.stat().st_size > MAX_DATASET_BYTES:
                raise ValueError(f"dataset must be at most {MAX_DATASET_BYTES} bytes")
            dataset = parse_dataset(args.dataset.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if args.command == "validate-dataset":
            print(json.dumps({key: value for key, value in dataset.items() if key != "examples"},
                             ensure_ascii=False, indent=2))
            return
        from .runtime import ResearchRuntime
        from .tensors import TensorWorkspace
        output = args.output or Path(".nwl/evaluations") / f"{uuid.uuid4().hex}.json"
        if output.exists():
            parser.error("output already exists; choose a new report path")
        with TensorWorkspace(args.model) as workspace:
            if args.patch:
                if args.patch.stat().st_size > 16 * 1024 * 1024:
                    parser.error("patch must be at most 16 MiB")
                workspace.apply_patch(json.loads(args.patch.read_text(encoding="utf-8")))
            result = compare_evaluation(ResearchRuntime(workspace), dataset, split=args.split,
                max_new_tokens=args.max_new_tokens, bootstrap_samples=args.bootstrap_samples, seed=args.seed)
            result.update(app_version=__version__, weight_patch=workspace.patch())
            encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
        print(str(output.resolve()))
        return
    if args.command == "demo":
        from .runtime import create_demo

        print(create_demo(args.output.resolve()))
        return
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    from .app import create_app
    import uvicorn

    app = create_app(args.models_dir, args.workspace, preload_demo=args.demo)
    print(f"Neural Weight Lab {__version__}: http://127.0.0.1:{args.port}")
    print(f"Model directory: {args.models_dir.resolve()}")
    print("Model inputs and experiment results stay on this computer.")
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
