#!/usr/bin/env python3
"""Run the v0.9 source-frozen authored engineering reference on one pinned model."""
from pathlib import Path
import sys

import v09_reference_contract as contract
from runtime_reference_runner import RuntimeReferenceRunner

ROOT = Path(__file__).resolve().parents[1]
runner = RuntimeReferenceRunner(ROOT, contract)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    runner.main()
