"""Run, query and export a persistent Weight Atlas from the command line."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

from .cli import _positive_integer


def _nonnegative_integer(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use a nonnegative integer") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("use a nonnegative integer")
    return number


def add_atlas_command(commands, runtime_options):
    command = commands.add_parser("atlas", help="Build and query a persistent atlas of weight effects")
    command.add_argument("model", type=Path, help="Local SafeTensors checkpoint")
    command.add_argument("--workspace", type=Path, default=Path(".nwl"), help="Share this directory with nwl serve")
    command.add_argument("--patch", type=Path, help="Use the same verified sparse patch as the original scan")
    action = command.add_mutually_exclusive_group()
    action.add_argument("--plan", type=Path, help="Run a JSON plan with a name and labeled examples")
    action.add_argument("--preset", metavar="NAME", help="Run a built-in plan by its displayed name")
    action.add_argument("--presets", action="store_true", help="List built-in plans for this checkpoint")
    action.add_argument("--resume", metavar="ID", help="Resume unfinished examples in an existing scan")
    action.add_argument("--scan", metavar="ID", help="Read a scan; without a query, show its metadata")
    action.add_argument("--list", action="store_true", help="List scans for this checkpoint and patch (default)")
    command.add_argument("--examples", nargs="+", type=_nonnegative_integer, metavar="INDEX",
                         help="Run only these zero-based example indices in a plan, preset or resume")
    query = command.add_mutually_exclusive_group()
    query.add_argument("--search", metavar="QUERY", help="Search for a capability, prompt, tensor or coordinate")
    query.add_argument("--coordinate", metavar="TENSOR[INDICES]", help="Read the profile for one weight")
    query.add_argument("--matrix", action="store_true", help="Show layer by capability summary")
    query.add_argument("--export", action="store_true", help="Stream signed scores to a new NumPy .npy file")
    command.add_argument("--group", help="Filter a search by capability label")
    command.add_argument("--layer", help="Filter a search by layer index or 'other'")
    command.add_argument("--direction", choices=["any", "positive", "negative"], help="Filter signed search scores")
    command.add_argument("--limit", type=_positive_integer, help="Search result limit from 1 to 32 (default 24)")
    command.add_argument("--example", metavar="INDEX", type=_nonnegative_integer,
                         help="Pick an example for a coordinate or export; required for export")
    command.add_argument("--tensor", help="Limit an export to one stored tensor or its alias")
    command.add_argument("--start", type=_nonnegative_integer, help="First flat element to export (default 0)")
    command.add_argument("--count", type=_positive_integer, help="Number of flat elements to export (default to end)")
    command.add_argument("--output", type=Path, help="New output file; JSON operations default to stdout")
    runtime_options(command)


def _validate_args(args, parser):
    writing = bool(args.plan or args.preset or args.resume)
    if args.examples is not None and not writing:
        parser.error("--examples requires --plan, --preset or --resume")
    if (args.search is not None or args.coordinate or args.matrix or args.export) and not args.scan:
        parser.error("--search, --coordinate, --matrix and --export require --scan")
    if any(item is not None for item in (args.group, args.layer, args.direction, args.limit)) and args.search is None:
        parser.error("--group, --layer, --direction and --limit require --search")
    if args.limit is not None and args.limit > 32:
        parser.error("--limit must be between 1 and 32")
    if args.example is not None and not (args.export or args.coordinate):
        parser.error("--example requires --export or --coordinate")
    if any(item is not None for item in (args.tensor, args.start, args.count)) and not args.export:
        parser.error("--tensor, --start and --count require --export")
    if args.export and (args.example is None or not args.output or args.output.suffix.lower() != ".npy"):
        parser.error("--export requires --example and a new .npy path in --output")


def _execute_scan(args, workspace, workspace_root):
    from .atlas import AtlasPlan, run_atlas
    from .atlas_semantics import presets
    from .cli_research import _text
    from .evaluation import _loads
    from .runtime import ResearchRuntime

    plan_options = {} if args.examples is None else {"example_indices": args.examples}
    if args.resume:
        plan = AtlasPlan(scan_id=args.resume, **plan_options)
    elif args.plan:
        plan_values = _loads(_text(args.plan))
        if not isinstance(plan_values, dict):
            raise ValueError("Atlas plan JSON must contain an object")
        plan = AtlasPlan.model_validate({**plan_values, **plan_options})
    else:
        choices = presets(_is_demo(workspace))
        selected = next((plan for plan in choices if plan["name"].casefold() == args.preset.casefold()), None)
        if selected is None:
            raise ValueError("Unknown Atlas preset. Use --presets to list their names")
        plan = AtlasPlan.model_validate({**selected, **plan_options})

    def check_cancel():
        # Ctrl+C raises KeyboardInterrupt throughout the scanner.
        pass

    def report_progress(progress):
        if sys.stderr.isatty():
            phase = progress["phase"]
            completed = progress["completed_tasks"]
            total = progress["total_tasks"]
            print(f"Atlas {phase} ({completed}/{total} examples)", file=sys.stderr)

    check_cancel.report_progress = report_progress
    return run_atlas(ResearchRuntime(workspace), workspace_root, plan, cancel_check=check_cancel)


def _is_demo(workspace):
    from .runtime import ResearchRuntime

    return ResearchRuntime(workspace).info()["demo"]


def _export_slices(scan, tensor, start, count):
    if tensor is None:
        selected = scan.tensors
    else:
        selected = [row for row in scan.tensors if tensor == row["tensor"] or tensor in row["aliases"]]
        if not selected:
            raise ValueError("Unknown Atlas tensor or alias")

    total = sum(row["count"] for row in selected)
    stop = total if count is None else start + count
    if start >= total or stop > total:
        raise ValueError(f"Export range must fit within the {total:,} coordinates in this scope")
    ranges = []
    offset = 0
    for row in selected:
        end = offset + row["count"]
        if start < end and stop > offset:
            ranges.append((row["tensor"], max(0, start - offset), min(row["count"], stop - offset)))
        offset = end
    return ranges, stop - start


def _export_scores(scan, args, output):
    import numpy as np

    if args.example not in scan.completed:
        raise ValueError("Complete the requested example before exporting its scores")
    ranges, length = _export_slices(scan, args.tensor, args.start or 0, args.count)
    score_dtype = np.dtype("<f4")
    created = False
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        if length * score_dtype.itemsize + 512 > shutil.disk_usage(output.parent).free:
            raise ValueError("Insufficient disk space for the export range")
        with scan.reader(args.example) as reader, output.open("xb") as stream:
            created = True
            np.lib.format.write_array_header_1_0(stream, {
                "descr": score_dtype.str, "fortran_order": False, "shape": (length,),
            })
            written = 0
            for tensor, start, stop in ranges:
                for _, values in reader.chunks(tensor, start=start, stop=stop):
                    chunk = np.ascontiguousarray(values, dtype=score_dtype)
                    stream.write(memoryview(chunk).cast("B"))
                    written += len(chunk)
            if written != length:
                raise ValueError(f"Incomplete Atlas export ({written:,} of {length:,} coordinates)")
        print(str(output.resolve()))
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise


def _read_scan(args, workspace, workspace_root, output):
    from .atlas import open_atlas
    from .atlas_query import matrix, profile, search
    from .atlas_semantics import parse_coordinate

    scan = open_atlas(workspace, workspace_root, args.scan)
    if args.export:
        _export_scores(scan, args, output)
        return None
    if args.search is not None:
        return {"hits": search(scan, query=args.search, group=args.group or "", layer=args.layer or "",
                               direction=args.direction or "any", limit=args.limit or 24)}
    if args.coordinate is not None:
        coordinate = parse_coordinate(args.coordinate)
        if coordinate is None:
            raise ValueError("Use the full tensor name and indices, for example 'head.weight[5,1]'")
        return profile(scan, workspace, **coordinate, example_index=args.example)
    if args.matrix:
        return {"matrix": matrix(scan)}
    return {**scan.info(), "tensors": scan.tensors, "skipped": scan.skipped}


def run_atlas_command(args, parser):
    from .atlas import list_atlases
    from .atlas_semantics import presets
    from .cli_research import _new_output, _text, _write_json
    from .evaluation import _loads
    from .tensors import TensorWorkspace

    _validate_args(args, parser)
    try:
        output = _new_output(args.output.expanduser(), "atlases") if args.output is not None else None
        workspace_root = args.workspace.expanduser().resolve()
        with TensorWorkspace(args.model.expanduser()) as workspace:
            if args.patch:
                workspace.apply_patch(_loads(_text(args.patch.expanduser(), 16 * 1024 * 1024)))
            if args.plan or args.preset or args.resume:
                result = _execute_scan(args, workspace, workspace_root)
            elif args.presets:
                result = {"presets": presets(_is_demo(workspace))}
            elif args.scan:
                result = _read_scan(args, workspace, workspace_root, output)
                if args.export:
                    return
            else:
                result = {"scans": list_atlases(workspace, workspace_root)}
        if output is None:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        else:
            _write_json(output, result)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Use --list to find committed scan progress and --resume to continue.\n")
    except RecursionError:
        parser.error("Atlas input JSON is nested too deeply")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
