"""Stream local scalar interventions over a contiguous checkpoint range.

Run from an installed research checkout, for example:

    python examples/sweep_influence.py models/tiny-demo \
        --plan examples/influence-demo.json --output first.jsonl --start 0 --count 32

Offsets are scoped to the full eligible coordinate space or the exact tensor
passed to --tensor. Use the same source, plan, and scope for successive shards.
An interrupted file can retain complete weight rows. Ignore a trailing line
without a newline and continue from the last complete offset plus one in a
new file. A shard is complete when its final record has type "complete".
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from neural_weight_lab import __version__
from neural_weight_lab.cli import _apply_runtime_options, _runtime_options
from neural_weight_lab.cli_research import _new_output, _text
from neural_weight_lab.evaluation import _loads
from neural_weight_lab.influence_probe import MAX_COORDINATES, probe
from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.tensors import TensorWorkspace


MAX_SHARD_COORDINATES = 65_536
SWEEP_SCHEMA = "nwl-influence-sweep-v1"


def _eligible_tensors(runtime, tensor):
    metadata = runtime.workspace.list_tensors()
    stored_uses = Counter(
        id(runtime._params[item["name"]])
        for item in metadata if item["name"] in runtime._params
    )
    eligible, skipped = [], Counter()
    for item in metadata:
        name = item["name"]
        if tensor is not None and tensor != name:
            continue
        parameter = runtime._params.get(name)
        if parameter is None:
            skipped["not_an_executable_parameter"] += item["count"]
        elif stored_uses[id(parameter)] != 1:
            skipped["multiple_stored_aliases"] += item["count"]
        elif not (item["editable"] and parameter.is_floating_point()):
            skipped["nonfloating_or_read_only"] += item["count"]
        elif item["count"]:
            eligible.append(item)
    if not eligible:
        raise ValueError("No eligible coordinates in this scope. Use an executable model and an exact stored tensor name.")
    return eligible, dict(skipped)


def _indices(flat, shape):
    coordinates = []
    for dimension in reversed(shape):
        flat, index = divmod(flat, dimension)
        coordinates.append(index)
    return coordinates[::-1]


def _coordinates(tensors, start, stop):
    tensor_offset = 0
    for tensor in tensors:
        end = tensor_offset + tensor["count"]
        for offset in range(max(tensor_offset, start), min(end, stop)):
            yield {
                "tensor": tensor["name"],
                "indices": _indices(offset - tensor_offset, tensor["shape"]),
            }
        tensor_offset = end
        if tensor_offset >= stop:
            break


def _write(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def run_sweep(workspace, request, output: Path, *, start: int, count: int, tensor: str | None = None):
    from neural_weight_lab.influence import prepare_examples

    if type(start) is not int or start < 0 or type(count) is not int or not 1 <= count <= MAX_SHARD_COORDINATES:
        raise ValueError(f"Use a nonnegative start and a count from 1 to {MAX_SHARD_COORDINATES:,}.")
    if request.coordinates:
        raise ValueError("Use a plan without explicit coordinates. This sweep derives coordinates from the selected range.")
    if request.scope and tensor is not None and request.scope != tensor:
        raise ValueError("The plan scope and --tensor must specify the same exact stored tensor.")
    tensor = tensor if tensor is not None else request.scope or None
    if tensor is not None and not any(item["name"] == tensor for item in workspace.list_tensors()):
        raise ValueError("Sweep scope requires one exact stored tensor name.")
    output = _new_output(output, "influence-sweeps")
    runtime = ResearchRuntime(workspace)
    revision = runtime.revision
    examples, manifest = prepare_examples(runtime, request)
    tensors, skipped = _eligible_tensors(runtime, tensor)
    total = sum(item["count"] for item in tensors)
    stop = start + count
    if stop > total:
        raise ValueError(f"Coordinate range [{start}, {stop}) exceeds this scope's {total:,} eligible coordinates.")

    patch = workspace.patch()
    patch.pop("created_at", None)
    header = {
        "type": "header",
        "schema": SWEEP_SCHEMA,
        "app_version": __version__,
        "model_revision": revision,
        "weight_patch": patch,
        "runtime_provenance": runtime.provenance(),
        "plan": request.model_dump(),
        "examples": examples,
        "prompt_manifest": manifest,
        "scope": tensor,
        "start": start,
        "stop": stop,
        "total_coordinates": total,
        "eligible_tensors": tensors,
        "skipped_coordinates_by_reason": skipped,
        "ordering": "Stored tensor name ascending, then zero-based row-major indices.",
        "protocol": {
            "fraction": request.fraction,
            "generation_tokens": 0,
            "pairs": 0,
            "batch_coordinates": MAX_COORDINATES,
            "maximum_shard_coordinates": MAX_SHARD_COORDINATES,
        },
        "interpretation": "Each scalar is tested independently with zero and storage-rounded signed changes "
                          "on the supplied inputs at this checkpoint revision.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    coordinates = _coordinates(tensors, start, stop)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        _write(stream, header)
        stream.flush()
        for offset in range(start, stop, MAX_COORDINATES):
            batch = [next(coordinates) for _ in range(min(stop - offset, MAX_COORDINATES))]
            result = probe(runtime, examples, batch, fraction=request.fraction, pairs=0, generation_tokens=0)
            _write(stream, {"type": "baseline", "offset": offset,
                            "observations": result["baseline"], "method": result["method"]})
            for index, weight in enumerate(result["weights"], start=offset):
                _write(stream, {"type": "weight", "offset": index, "baseline_offset": offset, **weight})
            stream.flush()
        if runtime.revision != revision:
            raise ValueError("The model revision changed during the sweep.")
        runtime._check_provenance()
        workspace.patch()
        _write(stream, {"type": "complete", "measured_coordinates": count, "next_start": stop,
                        "remaining_coordinates": total - stop})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("model", type=Path, help="Local executable SafeTensors checkpoint")
    parser.add_argument("--plan", type=Path, required=True, help="Influence plan with prompt examples and no coordinates")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file")
    parser.add_argument("--start", type=int, required=True, help="First coordinate offset, starting at zero")
    parser.add_argument("--count", type=int, required=True, help=f"Coordinate count up to {MAX_SHARD_COORDINATES:,}")
    parser.add_argument("--tensor", help="Optional exact stored tensor name")
    _runtime_options(parser)
    args = parser.parse_args()
    _apply_runtime_options(args)

    from neural_weight_lab.influence import InfluenceRequest

    try:
        request = InfluenceRequest.model_validate(_loads(_text(args.plan)))
        _new_output(args.output, "influence-sweeps")
        with TensorWorkspace(args.model) as workspace:
            run_sweep(workspace, request, args.output, start=args.start, count=args.count, tensor=args.tensor)
    except KeyboardInterrupt:
        parser.exit(130, "Sweep interrupted. Complete weight rows already written can be read from the partial report.\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
