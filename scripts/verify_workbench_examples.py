"""Re-run the five local Qwen walkthroughs without downloading or editing weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

if __package__:
    from .package_workbench_evidence import CHECKPOINT_FILES, load_trials
else:
    from package_workbench_evidence import CHECKPOINT_FILES, load_trials


ROOT = Path(__file__).resolve().parents[1]
ABSOLUTE_TOLERANCE = 1e-5


def verify_files(model: Path, expected: dict):
    if set(expected) != CHECKPOINT_FILES:
        raise ValueError("The trial must identify the three recorded checkpoint files.")
    for name in sorted(CHECKPOINT_FILES):
        digest = hashlib.sha256()
        with (model / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected[name]:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {name}")


def compare(record: dict, replay: dict, *, diagnostic=False) -> dict:
    """Always check trial identity. Only the reference run enforces CPU predictions."""
    locale = record["locale"]
    for key in ("method", "tensor", "indices", "current", "value", "target_id"):
        if replay[key] != record[key]:
            raise ValueError(f"{locale} trial differs at {key}")
    maximum = target_maximum = 0.0
    differences = []
    for i, (saved, measured) in enumerate(zip(record["contexts"], replay["contexts"], strict=True)):
        if saved["prompt"] != measured["prompt"]:
            raise ValueError(f"{locale} prompt {i + 1} differs")
        for stage in ("before", "after"):
            for kind in ("top", "target"):
                left, right = saved[stage][kind], measured[stage][kind]
                label = f"{locale} prompt {i + 1}, {stage} {kind}"
                if not 0.0 <= right["probability"] <= 1.0:
                    raise ValueError(f"Invalid probability for {label}")
                if left["token_id"] != right["token_id"] and kind == "top" and diagnostic:
                    differences.append({"prompt_number": i + 1, "stage": stage,
                                        "recorded_token_id": left["token_id"], "observed_token_id": right["token_id"]})
                    continue  # Do not subtract probabilities for two different tokens.
                if (left["token_id"], left["token"]) != (right["token_id"], right["token"]):
                    raise ValueError(f"Token differs for {label}")
                delta = abs(left["probability"] - right["probability"])
                if not math.isfinite(delta) or (not diagnostic and delta > ABSOLUTE_TOLERANCE):
                    raise ValueError(f"Probability differs for {label} by {delta:.8g}")
                maximum = max(maximum, delta)
                if kind == "target":
                    target_maximum = max(target_maximum, delta)
    summary = {"locale": locale, "prompts": len(record["contexts"])}
    if diagnostic:
        return {**summary, "different_top_tokens": differences,
                "max_target_probability_difference": target_maximum,
                "first_prompt": {stage: {"top_token_id": replay["contexts"][0][stage]["top"]["token_id"],
                                         "target_probability": replay["contexts"][0][stage]["target"]["probability"]}
                                 for stage in ("before", "after")}}
    return {**summary, "max_probability_difference": maximum}


def verify(model: Path, *, compare_device=None, precision="reference"):
    diagnostic = compare_device is not None
    if not diagnostic and precision != "reference":
        raise ValueError("Use --compare-device for a different precision.")
    trials = load_trials(ROOT)
    expected = trials[0][3]["sha256"]
    verify_files(model, expected)
    from neural_weight_lab.runtime import ResearchRuntime
    from neural_weight_lab.studio_readout import capture
    from neural_weight_lab.studio_replay import verify as replay
    from neural_weight_lab.tensors import TensorWorkspace
    import torch
    import transformers

    results = []
    with TensorWorkspace(model) as workspace:
        runtime = ResearchRuntime(workspace, execution_precision=precision)
        execution = runtime.verify()["execution_check"]
        if execution["device"].split(":")[0] != (compare_device or "cpu"):
            raise ValueError("The loaded device differs from the requested device.")
        for _, _, _, trial in trials:
            trace = capture(runtime, [row["prompt"] for row in trial["contexts"]])
            result = replay(runtime, trace, trial["tensor"], trial["indices"], trial["value"], trial["target_id"])
            results.append(compare(trial, result, diagnostic=diagnostic))
            parameter = runtime._params[trial["tensor"]]
            if parameter[tuple(trial["indices"])].item() != trial["current"] or workspace.revision != 0:
                raise ValueError("The executable model or workspace was not restored after replay.")
    verify_files(model, expected)
    outcome = ({"status": "compared", "reference_device": "cpu", "reference_precision": "reference"}
               if diagnostic else {"status": "passed", "absolute_probability_tolerance": ABSOLUTE_TOLERANCE})
    return {**outcome, "torch": torch.__version__, "transformers": transformers.__version__,
            "device": execution["device"], "threads": torch.get_num_threads(), "execution_precision": precision,
            "compute_dtype": execution["compute_dtype"], "verified_before_and_after": sorted(expected),
            "trials": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen2.5-1.5B directory matching the records")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for replay (default 4)")
    parser.add_argument("--compare-device", choices=("cpu", "mps", "cuda"),
                        help="Report differences on this device instead of enforcing the CPU reference tolerance")
    parser.add_argument("--precision", choices=("reference", "native"), default="reference",
                        help="Execution precision for a device comparison")
    args = parser.parse_args()
    if not 1 <= args.threads <= 128:
        parser.error("--threads must be between 1 and 128")
    if not args.compare_device and args.precision != "reference":
        parser.error("--precision native requires --compare-device")
    os.environ.update(HF_HUB_OFFLINE="1", NWL_DEVICE=args.compare_device or "cpu", TOKENIZERS_PARALLELISM="false")
    try:
        import torch
        torch.set_num_threads(args.threads)
        report = verify(args.model.expanduser(), compare_device=args.compare_device, precision=args.precision)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        print(f"Example verification failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
