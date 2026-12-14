"""Check tracked text for accidental East Asian language regressions.

Repository prose is maintained in English outside the translation files and
localization fixtures listed below. This script does not identify every human
language. Mathematical notation and accented/fullwidth Latin fixtures pass.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

DISALLOWED_SCRIPT = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af\u3040-\u30ff\u4e00-\u9fff]")
LOCALIZED_READMES = {"README.md", "README.ko.md", "README.ja.md", "README.zh-CN.md", "README.es.md"}
LOCALIZED_MEDIA = {
    name
    for locale in ("ko", "ja", "zh-CN", "es")
    for name in (f"docs/images/banner-{locale}.svg", f"docs/evidence/qwen-week-{locale}.json")
}
LOCALIZED_CODE = re.compile(r"(?:neural_weight_lab/static/i18n[^/]*\.js|tests/ui/i18n[^/]*\.mjs)")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).split(b"\0")
    violations = []
    checked = 0
    for encoded in tracked:
        if not encoded:
            continue
        name = encoded.decode("utf-8")
        if DISALLOWED_SCRIPT.search(name):
            violations.append(f"{name}: non-English path")
        if name in LOCALIZED_READMES or name in LOCALIZED_MEDIA or LOCALIZED_CODE.fullmatch(name):
            continue
        path = root / name
        if not path.is_file():
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue
        checked += 1
        for line_number, line in enumerate(text.splitlines(), 1):
            if DISALLOWED_SCRIPT.search(line):
                violations.append(f"{name}:{line_number}: non-English script")
    if violations:
        print("Repository text outside localization files must be maintained in English.", file=sys.stderr)
        print("\n".join(violations), file=sys.stderr)
        return 1
    print(f"Repository language guard passed for {checked} tracked UTF-8 files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
