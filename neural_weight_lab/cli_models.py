"""Local model readiness reports with explicit execution and storage outcomes."""
from __future__ import annotations

import json
import sys

from . import __version__
from .runtime import ResearchRuntime
from .tensors import TensorWorkspace


def check_model(args, parser) -> None:
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("output already exists; choose a new report path")
    try:
        with TensorWorkspace(args.model) as workspace:
            runtime = ResearchRuntime(workspace)
            report = runtime.compatibility()
            if args.load and report["available"]:
                try:
                    report = runtime.verify()
                except Exception as exc:
                    # Native constructors can raise TypeError or other ordinary
                    # exceptions for malformed configs. Keep the failed check
                    # machine-readable; user interrupts still propagate.
                    report = runtime.compatibility()
                    report["execution_check"] = {
                        "status": "failed", "checked_revision": workspace.revision,
                        "error": str(exc)[:4000], "error_type": type(exc).__name__,
                        "error_truncated": len(str(exc)) > 4000,
                        "scope": "Exact loading or the bounded forward check failed. Source weights were not edited.",
                    }
            report.update(app_version=__version__, model_path=str(args.model.resolve()),
                          load_requested=args.load)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))

    failed = not report["available"] or (args.load and
        (report.get("execution_check") or {}).get("status") != "passed")
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.output:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(encoded)
        except OSError as exc:
            sys.stderr.write(encoded)
            parser.exit(1, f"Could not confirm the report file: {exc}. The measured report is printed above.\n")
        print(str(args.output.resolve()))
    else:
        print(encoded, end="")
    if failed:
        parser.exit(1)
