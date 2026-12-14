"""Repeat the authored engineering protocol on a development checkout."""
from pathlib import Path
import sys
import tomllib

import v09_reference_contract as reference
from runtime_reference_contract import RuntimeReferenceContract
from runtime_reference_runner import RuntimeReferenceRunner

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = "docs/evidence/development-runtime-predeclaration.json"
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
ATTEMPT = "development-reference"
CONTRACT = RuntimeReferenceContract(
    VERSION, "development", DECLARATION,
    (*reference.SCRIPT_FILES, "scripts/validate_development_reference.py"), attempt=ATTEMPT,
)
SCHEMA, PLAN_SCHEMA = CONTRACT.schema, CONTRACT.plan_schema
MODELS = reference.MODELS
canonical, dataset, digest, suite = reference.canonical, reference.dataset, reference.digest, reference.suite
source_identity, verify_record = CONTRACT.source_identity, CONTRACT.verify_record


if __name__ == "__main__":
    if ".dev" not in VERSION:
        raise SystemExit("Use this command from a development checkout.")
    sys.path.insert(0, str(ROOT))
    RuntimeReferenceRunner(ROOT, sys.modules[__name__]).main()
