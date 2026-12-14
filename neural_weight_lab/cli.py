"""Small CLI; the server deliberately binds only to loopback."""

import argparse
import json
import os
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
    parser.add_argument("--execution-dtype", choices=["reference", "native"],
                        help="Compute precision policy; overrides NWL_EXECUTION_DTYPE. "
                             "Use native to retain a uniform half-precision checkpoint dtype.")
    parser.add_argument("--max-runtime-parameters", type=_positive_integer,
                        help="Explicit execution size limit; overrides NWL_MAX_RUNTIME_PARAMETERS")
    parser.add_argument("--memory-budget-mb", type=_positive_integer,
                        help="Known-buffer preflight budget in MiB, not a bound on total peak memory")


def _apply_runtime_options(args) -> None:
    for field, variable in (("device", "NWL_DEVICE"),
                            ("execution_dtype", "NWL_EXECUTION_DTYPE"),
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
    start = serve.add_mutually_exclusive_group()
    start.add_argument("--open-model", help="Open a checkpoint relative to --models-dir without running it")
    start.add_argument("--demo", action="store_true", help="Create and open the tiny offline demo")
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
    evaluate.add_argument("--prompt-format", choices=["raw", "chat"], default="raw",
                          help="Raw completion or explicit native chat formatting for this evaluation")
    evaluate.add_argument("--system-prompt", default="", help="Explicit chat system message; requires --prompt-format chat")
    evaluate.add_argument("--chat-template", help="Name of a locally stored native chat template")
    evaluate.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=None,
                          help="Explicit native template option, only when the selected template supports it")
    _runtime_options(evaluate)
    from .cli_atlas import add_atlas_command, run_atlas_command
    from .cli_exact import add_exact_command, run_exact_command
    from .cli_research import add_research_commands, run_research_command
    add_atlas_command(commands, _runtime_options)
    add_exact_command(commands, _runtime_options)
    add_research_commands(commands, _runtime_options)
    args = parser.parse_args()
    _apply_runtime_options(args)
    if args.command == "atlas":
        run_atlas_command(args, parser)
        return
    if args.command == "exact":
        run_exact_command(args, parser)
        return
    if args.command == "check-model":
        from .cli_models import check_model
        check_model(args, parser)
        return
    if run_research_command(args, parser):
        return
    if args.command in {"evaluate", "validate-dataset"}:
        from .evaluation import MAX_DATASET_BYTES, compare_evaluation, parse_dataset
        from .cli_research import _new_output, _text
        try:
            dataset = parse_dataset(_text(args.dataset, MAX_DATASET_BYTES))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if args.command == "validate-dataset":
            print(json.dumps({key: value for key, value in dataset.items() if key != "examples"},
                             ensure_ascii=False, indent=2))
            return
        from .runtime import ResearchRuntime
        from .tensors import TensorWorkspace
        try:
            output = _new_output(args.output, "evaluations")
        except ValueError as exc:
            parser.error(str(exc))
        with TensorWorkspace(args.model) as workspace:
            if args.patch:
                workspace.apply_patch(json.loads(_text(args.patch, 16 * 1024 * 1024)))
            from .prompting import prepare_prompt_dataset
            runtime = ResearchRuntime(workspace)
            manifest = None
            try:
                effective, manifest = prepare_prompt_dataset(runtime, dataset,
                    {"mode": args.prompt_format, "system": args.system_prompt,
                     "template_name": args.chat_template, "enable_thinking": args.enable_thinking})
                result = compare_evaluation(runtime, effective, split=args.split,
                    max_new_tokens=args.max_new_tokens, bootstrap_samples=args.bootstrap_samples, seed=args.seed)
            except BaseException as exc:
                from .jobs import partial_evidence
                partial = partial_evidence(exc)
                if partial is None:
                    if isinstance(exc, (OSError, ValueError, RuntimeError)):
                        parser.error(str(exc))
                    raise
                partial.update(app_version=__version__, source_dataset_sha256=dataset["dataset_sha256"])
                if manifest is not None:
                    partial["prompt_manifest"] = manifest
                from .evaluation import _partial_result
                partial = _partial_result(partial, partial.get("phase", "comparison"), exc)
                try:
                    from .cli_research import _write_json
                    _write_json(output, partial)
                except Exception as write_error:
                    parser.exit(status=1, message=json.dumps({"status": partial["status"], "aggregate": None,
                        "report_status": "unconfirmed", "report_path": str(output.absolute()),
                        "error": str(exc), "report_error": str(write_error), "partial_result": partial},
                        ensure_ascii=False, allow_nan=False, indent=2) + "\n")
                parser.exit(status=1, message=f"{exc}\nIncomplete evidence saved to {output.resolve()}; no complete comparison was produced.\n")
            result.update(app_version=__version__, source_dataset_sha256=dataset["dataset_sha256"],
                          prompt_manifest=manifest)
            try:
                from .cli_research import _write_json
                result["weight_patch"] = workspace.patch()
                _write_json(output, result)
            except Exception as exc:
                outcome = {**result, "report_status": "unconfirmed", "report_path": str(output.absolute()),
                           "report_error": f"{type(exc).__name__}: {exc}",
                           "report_warning": "Measurement completed. Report publication could not be confirmed; preserve this returned evidence. Repeating the measurement does not create fresh held-out data."}
                parser.exit(status=1, message=json.dumps(outcome, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        return
    if args.command == "demo":
        from .runtime import create_demo

        print(create_demo(args.output.resolve()))
        return
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    from .app import create_app
    import uvicorn

    app = create_app(args.models_dir, args.workspace, preload_demo=args.demo, open_model=args.open_model)
    print(f"Neural Weight Lab {__version__}: http://127.0.0.1:{args.port}")
    print(f"Model directory: {args.models_dir.resolve()}")
    print("Model inputs and experiment results stay on this computer.")
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
