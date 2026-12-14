from pathlib import Path
import runpy

import pytest


check_route = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_git_flow.py"))["check_route"]


@pytest.mark.parametrize("base,head,version,previous", [
    ("main", "release/0.10.0", "0.10.0", "0.10.0.dev0"),
    ("main", "release/0.10.0", "0.10.0", "0.9.0"),
    ("main", "hotfix/0.10.1", "0.10.1", "0.10.0"),
    ("develop", "sync/v0.10.0", "0.11.0.dev0", "0.10.0.dev0"),
    ("develop", "feature/new-model", "0.11.0.dev0", "0.11.0.dev0"),
    ("develop", "dependabot/npm_and_yarn/tests/ui/example", "0.11.0.dev0", "0.11.0.dev0"),
])
def test_supported_routes(base, head, version, previous):
    check_route(base, head, version, previous)


@pytest.mark.parametrize("base,head,version", [
    ("main", "feature/new-model", "0.11.0"),
    ("main", "develop", "0.11.0"),
    ("main", "release/0.11.0", "0.11.0.dev0"),
    ("main", "release/0.11.0", "0.11.1"),
    ("main", "release/0.10.0", "0.10.0"),
    ("main", "release/0.9.0", "0.9.0"),
    ("main", "hotfix/0.11.0", "0.11.0"),
    ("main", "hotfix/0.10.3", "0.10.3"),
    ("develop", "main", "0.11.0.dev0"),
    ("develop", "feature/new-model", "0.10.0"),
    ("develop", "release/0.11.0", "0.11.0.dev0"),
])
def test_rejected_routes(base, head, version):
    with pytest.raises(ValueError):
        check_route(base, head, version, "0.10.0")
