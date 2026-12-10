"""Release-specific identities for the v0.9 fixed engineering reference."""
from __future__ import annotations

import v08_reference_contract as common
from runtime_reference_contract import RuntimeReferenceContract

VERSION = "0.9.0"
DECLARATION = "docs/evidence/v0.9.0-runtime-predeclaration.json"
SCRIPT_FILES = (
    "scripts/v09_reference_contract.py", "scripts/validate_v09_reference.py",
    "scripts/runtime_reference_contract.py", "scripts/runtime_reference_runner.py",
    "scripts/v08_reference_contract.py", "scripts/validate_multimodel_reference.py",
    "scripts/validate_arc_reference.py", "scripts/validate_external_sae_reference.py",
    ".github/workflows/runtime-reference-v09.yml",
)
CONTRACT = RuntimeReferenceContract(VERSION, "v09", DECLARATION, SCRIPT_FILES,
                                    attempt="runtime-reference-attempt02")
SCHEMA, PLAN_SCHEMA, ATTEMPT = CONTRACT.schema, CONTRACT.plan_schema, CONTRACT.attempt
MODELS, METRICS, EOS = common.MODELS, common.METRICS, common.EOS
RESTORATION_CHECKS, INTEGRATION_CHECKS = common.RESTORATION_CHECKS, common.INTEGRATION_CHECKS
canonical, digest = common.canonical, common.digest
legacy_contract, dataset, suite = common.legacy_contract, common.dataset, common.suite
verify_diagnostics, verify_prompt_manifest = common.verify_diagnostics, common.verify_prompt_manifest
source_identity, verify_record = CONTRACT.source_identity, CONTRACT.verify_record
