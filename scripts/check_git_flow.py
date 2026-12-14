"""Check the PR route and the version of the proposed merge before CI packaging."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tomllib


STABLE = r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}"
DEVELOPMENT = STABLE + r"\.dev(?:0|[1-9][0-9]*)"


def check_route(base: str, head: str, version: str, previous: str) -> None:
    if base == "main":
        if not re.fullmatch(STABLE, version) or head not in {f"release/{version}", f"hotfix/{version}"}:
            raise ValueError("Target develop for normal changes. Only release/X.Y.Z or hotfix/X.Y.Z "
                             "with the matching stable version can enter main.")
        prior = tuple(map(int, previous.split(".")[:3]))
        current = tuple(map(int, version.split(".")))
        if current < prior or (current == prior and ".dev" not in previous):
            raise ValueError("A release must advance the current main version.")
        if head.startswith("hotfix/") and current != (*prior[:2], prior[2] + 1):
            raise ValueError("A hotfix must increment the patch version by one.")
    elif base == "develop":
        if not re.fullmatch(r"(?:feature|fix|docs|chore|dependabot|sync)/.+", head):
            raise ValueError("Use feature/, fix/, docs/, chore/, dependabot/ or sync/ for develop.")
        if not re.fullmatch(DEVELOPMENT, version):
            raise ValueError("Keep develop on a development version such as X.Y.Z.dev0.")
    # PRs into temporary branches can be used for release stabilization.


def main() -> None:
    base, head = os.environ["GITHUB_BASE_REF"], os.environ["GITHUB_HEAD_REF"]
    # actions/checkout fetches the proposed merge and its parents at depth 2.
    old = subprocess.check_output(["git", "show", os.environ["BASE_SHA"] + ":pyproject.toml"], text=True)
    previous = tomllib.loads(old)["project"]["version"]
    version = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    check_route(base, head, version, previous)
    print(f"Verified {head} -> {base} for {version}")


if __name__ == "__main__":
    main()
