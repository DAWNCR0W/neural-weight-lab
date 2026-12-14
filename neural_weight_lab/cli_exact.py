"""Build, query, and transfer resumable exact weight evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import sys

from .cli import _positive_integer
from .cli_atlas import _is_demo, _nonnegative_float, _nonnegative_integer, _progress_callback, _read_object

_PLAN_OPTIONS = ("strategy", "precision", "batch_size", "verify_every")
_RUN_OPTIONS = (
    "max_cases", "start", "stop", "worker_index", "worker_count", "analytic_only", "only_priority", "verify_priority",
)
_SEARCH_OPTIONS = ("direction", "source", "targets", "layer", "min_effect", "min_stability", "min_examples", "limit")


def add_exact_command(commands, runtime_options):
    command = commands.add_parser(
        "exact", help="Measure weights independently and search saved evidence without estimates")
    command.add_argument("model", type=Path, help="Local SafeTensors checkpoint")
    command.add_argument("--workspace", type=Path, default=Path(".nwl"), help="Work directory shared with nwl serve")
    command.add_argument("--patch", type=Path, help="Use the same verified sparse patch as the original scan")

    action = command.add_mutually_exclusive_group()
    action.add_argument("--plan", type=Path, help="Create a scan from a JSON plan")
    action.add_argument("--preset", metavar="NAME", help="Create a scan from a built-in plan")
    action.add_argument("--from-atlas", metavar="ID", help="Create a scan with examples from a saved Atlas")
    action.add_argument("--presets", action="store_true", help="List built-in plans for this checkpoint")
    action.add_argument("--resume", metavar="ID", help="Resume a scan")
    action.add_argument("--scan", metavar="ID", help="Open a saved scan. Show its full coverage by default.")
    action.add_argument("--list", action="store_true", help="List scans for this checkpoint and patch (default)")

    operation = command.add_mutually_exclusive_group()
    operation.add_argument("--search", nargs="?", const="", metavar="QUERY",
                           help="Search saved effects using a behavior name, natural language, or a coordinate")
    operation.add_argument("--roles", type=Path, metavar="JSONFILE", help="Search with behavior conditions from JSON")
    operation.add_argument("--coordinate", metavar="TENSOR[INDICES]", help="Read all saved evidence for a weight")
    operation.add_argument("--merge-from", type=Path, metavar="WORKSPACE", help="Import compatible evidence from a worker")
    operation.add_argument("--export-shard", type=Path, metavar="DIRECTORY",
                           help="Save the scan manifest and a consistent database copy in a new workspace")

    command.add_argument("--examples", nargs="+", type=_nonnegative_integer, metavar="INDEX",
                         help="Select zero-based example indices for a run, search, or coordinate profile")
    command.add_argument("--tensor", help="Select a tensor by name or alias")
    command.add_argument("--output", type=Path, help="New JSON report. Defaults to stdout.")

    plan = command.add_argument_group("New scan settings")
    plan.add_argument("--strategy", choices=["auto", "full"],
                      help="Auto uses formulas and cached replay where supported. Full re-runs the model per edit.")
    plan.add_argument("--precision", choices=["reference", "native", "current"], help="Model execution precision")
    plan.add_argument("--batch-size", type=_positive_integer, metavar="N",
                      help="Number of independent interventions per batch where supported")
    plan.add_argument("--verify-every", type=_nonnegative_integer, metavar="N",
                      help="Compare every Nth coordinate with a separate full run (0 disables)")

    scan = command.add_argument_group("Run and resume scope")
    scan.add_argument("--max-cases", type=_positive_integer, metavar="N",
                      help="Stop after up to N new weight–example cases in this run")
    scan.add_argument("--start", type=_nonnegative_integer, metavar="OFFSET", help="First row-major flat offset")
    scan.add_argument("--stop", type=_nonnegative_integer, metavar="OFFSET", help="Exclusive last flat offset")
    scan.add_argument("--worker-index", type=_nonnegative_integer, metavar="INDEX", help="Zero-based range shard index")
    scan.add_argument("--worker-count", type=_positive_integer, metavar="N", help="Number of range shards")
    scan.add_argument("--analytic-only", action="store_true", default=None, help="Run available formula calculations only")
    scan.add_argument("--priority", action="append", metavar="TENSOR[INDICES]",
                      help="Run this coordinate first. Repeat for more coordinates.")
    scan.add_argument("--only-priority", action="store_true", default=None, help="Only run the priority coordinates")
    scan.add_argument("--verify-priority", action="store_true", default=None,
                      help="Add a full-run comparison for each priority case. Requires --only-priority.")

    search = command.add_argument_group("Search and profile settings")
    search.add_argument("--target", metavar="GROUP", action="append", dest="targets",
                        help="Require an effect on this behavior group. Repeat for more groups.")
    search.add_argument("--preserve", metavar=("GROUP", "MAX_DELTA"), nargs=2, action="append",
                        help="Keep absolute effects within MAX_DELTA on each example in this control group")
    search.add_argument("--direction", choices=["any", "positive", "negative"], help="Removal effect direction")
    search.add_argument("--source", choices=["any", "preferred", "analytic", "measured", "checked", "opposite", "zero"],
                        help="Require a specific evidence source")
    search.add_argument("--layer", help="Select a layer index or 'other'")
    search.add_argument("--min-effect", type=_nonnegative_float, help="Minimum score change")
    search.add_argument("--min-stability", type=_nonnegative_float, help="Minimum directional agreement from 0 to 1")
    search.add_argument("--min-examples", type=_positive_integer, help="Minimum qualifying examples per target group")
    search.add_argument("--epsilon", type=_nonnegative_float, help="Treat effects within this threshold as neutral")
    search.add_argument("--limit", type=_positive_integer, help="Maximum results, from 1 to 64")
    runtime_options(command)


def _specified(args, names):
    return {name: getattr(args, name) for name in names if getattr(args, name) is not None}


def _validate_args(args, parser):
    creating = bool(args.plan or args.preset or args.from_atlas)
    running = creating or bool(args.resume)
    searching = args.search is not None or args.roles is not None
    reading = searching or bool(args.coordinate)
    if (reading or args.export_shard or args.merge_from) and not args.scan:
        parser.error("--search, --roles, --coordinate, --merge-from, and --export-shard require --scan")
    if _specified(args, _PLAN_OPTIONS) and not creating:
        parser.error("New scan settings require --plan, --preset, or --from-atlas")
    if (_specified(args, _RUN_OPTIONS) or args.priority is not None) and not running:
        parser.error("Run and resume scope options require --plan, --preset, --from-atlas, or --resume")
    if args.examples is not None and not (running or reading):
        parser.error("--examples requires a scan run, search, or coordinate profile")
    if args.tensor is not None and not (running or searching):
        parser.error("--tensor requires a scan run or search")
    if (_specified(args, _SEARCH_OPTIONS) or args.preserve is not None) and not searching:
        parser.error("Search filters require --search or --roles")
    if args.epsilon is not None and not reading:
        parser.error("--epsilon requires --search, --roles, or --coordinate")


def _coordinate(value):
    from .atlas_semantics import parse_coordinate

    result = parse_coordinate(value)
    if result is None:
        raise ValueError("Enter a tensor and zero-based indices in TENSOR[INDICES] form")
    return result


def _scan_progress(operation, unit):
    callback = _progress_callback(operation, unit)
    previous = callback.report_progress
    saved_id = None

    def report(progress):
        nonlocal saved_id
        if progress["phase"] == "scanning" and progress["task_id"] not in (None, saved_id):
            saved_id = progress["task_id"]
            print(f"Exact scan {saved_id}", file=sys.stderr, flush=True)
        previous(progress)

    callback.report_progress = report
    return callback


def _run(args, workspace, root):
    from .atlas import open_atlas
    from .atlas_semantics import presets
    from .exact import ExactPlan, run_exact
    from .runtime import ResearchRuntime

    options = _specified(args, (*_PLAN_OPTIONS, *_RUN_OPTIONS, "tensor"))
    if args.examples is not None:
        options["example_indices"] = args.examples
    if args.priority is not None:
        options["priority"] = [_coordinate(value) for value in args.priority]
    if args.resume:
        plan_values = {"scan_id": args.resume}
    elif args.plan:
        plan_values = _read_object(args.plan, "Exact plan")
    elif args.from_atlas:
        atlas = open_atlas(workspace, root, args.from_atlas)
        plan_values = {"name": f"{atlas.plan['name']} (exact)"[:80], "examples": atlas.examples}
    else:
        plan_values = next((plan for plan in presets(_is_demo(workspace))
                            if plan["name"].casefold() == args.preset.casefold()), None)
        if plan_values is None:
            raise ValueError("Unknown preset. Use --presets to list the available names.")

    plan = ExactPlan.model_validate({**plan_values, **options})
    return run_exact(ResearchRuntime(workspace), root, plan,
                     cancel_check=_scan_progress("Exact scan", "cases"))


def _search(args, scan):
    from .exact_query import ExactSearch, search_exact

    values = _read_object(args.roles, "Exact role search") if args.roles else {"query": args.search}
    if "scan_id" in values and values["scan_id"] != scan.id:
        raise ValueError("The role file and --scan refer to different scans")
    filters = _specified(args, (*_SEARCH_OPTIONS, "epsilon", "tensor"))
    if args.examples is not None:
        filters["example_indices"] = args.examples
    if args.preserve is not None:
        preserve = {}
        for group, threshold in args.preserve:
            if group in preserve:
                raise ValueError(f"Control behavior {group!r} appears more than once")
            preserve[group] = _nonnegative_float(threshold)
        filters["preserve"] = preserve
    request = ExactSearch.model_validate({**values, **filters, "scan_id": scan.id})
    return search_exact(scan, request, cancel_check=_progress_callback("Exact search", "coordinates"))


def _export(scan, destination):
    # Exclusive publication of a new workspace also protects the source workspace.
    destination = destination.expanduser().absolute()
    destination.mkdir(parents=True, exist_ok=False)
    target = destination / "exact" / scan.id
    try:
        target.mkdir(parents=True)
        # Freeze committed ranges in a standalone DB even while a worker is active.
        scan.store.backup(target / "evidence.sqlite3")
        shutil.copyfile(scan.path / "manifest.json", target / "manifest.json")
    except BaseException:
        shutil.rmtree(destination)
        raise
    return {"id": scan.id, "workspace": str(destination)}


def _read(args, workspace, root):
    from .exact import merge_exact, open_exact
    from .exact_query import profile_exact

    if args.merge_from:
        return merge_exact(workspace, root, args.merge_from.expanduser().resolve(), args.scan,
                           cancel_check=_progress_callback("Merge evidence", "cases"))
    with open_exact(workspace, root, args.scan) as scan:
        if args.search is not None or args.roles:
            return _search(args, scan)
        if args.coordinate:
            result = profile_exact(scan, **_coordinate(args.coordinate), epsilon=args.epsilon or 0.0)
            if args.examples is not None:
                if len(set(args.examples)) != len(args.examples) or max(args.examples) >= len(scan.examples):
                    raise ValueError("Choose distinct example indices within the scan plan")
                result["observations"] = [observation for observation in result["observations"]
                                          if observation["example_index"] in args.examples]
            return result
        if args.export_shard:
            return _export(scan, args.export_shard)
        return scan.info(details=True)


def run_exact_command(args, parser):
    from .atlas_semantics import presets
    from .cli_research import _new_output, _text, _write_json
    from .evaluation import _loads
    from .tensors import TensorWorkspace

    _validate_args(args, parser)
    running = bool(args.plan or args.preset or args.from_atlas or args.resume)
    try:
        output = _new_output(args.output.expanduser(), "exact") if args.output else None
        root = args.workspace.expanduser().resolve()
        with TensorWorkspace(args.model.expanduser()) as workspace:
            if args.patch:
                workspace.apply_patch(_loads(_text(args.patch.expanduser(), 16 * 1024 * 1024)))
            if running:
                result = _run(args, workspace, root)
            elif args.presets:
                result = {"presets": presets(_is_demo(workspace))}
            elif args.scan:
                result = _read(args, workspace, root)
            else:
                from .exact import list_exact
                result = {"scans": list_exact(workspace, root)}
        if output is None:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        else:
            _write_json(output, result)
    except KeyboardInterrupt:
        if running or args.merge_from:
            parser.exit(130, "Interrupted. Use --list to find committed cases and resume or retry the operation.\n")
        parser.exit(130, "Interrupted.\n")
    except RecursionError:
        parser.error("Exact input JSON is nested too deeply")
    except (OSError, ValueError, RuntimeError, sqlite3.Error, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
