import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unicodedata
from xml.etree import ElementTree
from urllib.parse import unquote, urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[1]
READMES = ("README.md", "README.ko.md", "README.ja.md", "README.zh-CN.md", "README.es.md")
FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})(.*)$")
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)(?:\s+#+)?\s*$")
INLINE_CODE = re.compile(r"(\x60+).*?\1(?!\x60)")
LINK = re.compile(r"\]\(\s*(?:<([^>]+)>|([^\s)]+))(?=\s|\))")
HTML_ANCHOR = re.compile(r"""<a\b[^>]*\b(?:id|name)=["']([^"']+)["']""", re.IGNORECASE)


def read_markdown(path):
    prose = []
    blocks = []
    closing = None
    language = ""
    example = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fence = FENCE.match(line)
        if closing:
            if closing.fullmatch(line):
                blocks.append((language, tuple(example)))
                closing = None
            else:
                example.append(line)
        elif fence:
            marker, info = fence.groups()
            closing = re.compile(rf"^ {{0,3}}{marker[0]}{{{len(marker)},}}\s*$")
            language = info.strip()
            example = []
        else:
            prose.append(line)
    assert closing is None, f"{path.name} has an unclosed code fence"
    return prose, blocks


def markdown_anchors(path):
    prose, _ = read_markdown(path)
    anchors = set()
    for line in prose:
        heading = HEADING.match(line)
        if heading:
            title = heading.group(1).lower()
            slug = "".join(
                char for char in title
                if char in " -_" or unicodedata.category(char)[0] in "LMN"
            ).replace(" ", "-")
            anchor = slug
            suffix = 1
            while anchor in anchors:
                anchor = f"{slug}-{suffix}"
                suffix += 1
            anchors.add(anchor)
        anchors.update(HTML_ANCHOR.findall(line))
    return anchors


@pytest.mark.parametrize("name", READMES)
def test_readme_navigation(name):
    readme = ROOT / name
    prose, _ = read_markdown(readme)
    translation_links = set()
    section_links = set()
    for line in prose:
        for link in LINK.finditer(INLINE_CODE.sub("", line)):
            destination = link.group(1) or link.group(2)
            url = urlsplit(destination)
            if url.scheme or url.netloc:
                continue
            path = unquote(url.path)
            fragment = unquote(url.fragment)
            target = (readme.parent / path).resolve() if path else readme
            assert target.is_relative_to(ROOT), f"{name} links outside the repository: {destination}"
            assert target.exists(), f"{name} links to a missing path: {destination}"
            if fragment and target.suffix == ".md":
                assert fragment in markdown_anchors(target), (
                    f"{name} links to a missing heading: {destination}"
                )
            if target.parent == ROOT and target.name in READMES:
                if target != readme and not fragment:
                    translation_links.add(target.name)
                elif target == readme and fragment:
                    section_links.add(fragment)
    missing = (set(READMES) - {name}) - translation_links
    assert not missing, f"{name} is missing language links: {', '.join(sorted(missing))}"
    assert section_links, f"{name} is missing section navigation"


@pytest.mark.parametrize("name", READMES[1:])
def test_localized_readmes_keep_the_same_fenced_examples(name):
    _, original = read_markdown(ROOT / READMES[0])
    _, translation = read_markdown(ROOT / name)
    assert original
    assert translation == original


def test_readme_media_and_measurements_match_each_language():
    content = set()
    for name in READMES:
        locale = name.split(".")[1] if name != "README.md" else "en"
        suffix = "" if locale == "en" else "-" + locale
        readme = (ROOT / name).read_text(encoding="utf-8")
        assert f"http://127.0.0.1:8765/?lang={locale}#studio-example" in readme
        banner = f"docs/images/banner{suffix}.svg"
        files = {banner, f"docs/images/model-library{suffix}.png",
                 f"docs/images/weight-studio{suffix}.png", f"docs/images/weight-studio{suffix}.gif"}
        assert {link.group(1) for link in re.finditer(r"\]\((docs/images/[^)]+)\)", readme)} == files
        assert ElementTree.parse(ROOT / banner).getroot().get(
            "{http://www.w3.org/XML/1998/namespace}lang"
        ) == locale
        for file in files:
            fingerprint = hashlib.sha256((ROOT / file).read_bytes()).digest()
            assert fingerprint not in content, f"{file} duplicates another language's media"
            content.add(fingerprint)
        evidence = f"docs/evidence/qwen-week{suffix}.json"
        assert f"]({evidence})" in readme
        trial = json.loads((ROOT / evidence).read_text(encoding="utf-8"))
        assert trial["locale"] == locale
        assert trial["method"] == "full_model_replay"
        assert trial["tensor"] + str(trial["indices"]) in readme
        assert all(str(trial[key]) in readme for key in ("current", "value"))
        main, *controls = trial["contexts"]
        assert main["prompt"] in readme
        assert (main["before"]["top"]["token"], main["after"]["top"]["token"]) == ("7", "8")
        assert len(controls) == 3 and not any(row["top_changed"] for row in controls)
        for side in ("before", "after"):
            probability = str(round(main[side]["target"]["probability"] * 100, 2))
            assert probability in readme.replace(",", ".")


def test_repository_language_guard_exempts_only_localization_content(tmp_path):
    guard = tmp_path / "scripts/check_repository_language.py"
    guard.parent.mkdir()
    shutil.copyfile(ROOT / "scripts/check_repository_language.py", guard)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, timeout=30)

    def stage_file(name, content):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        subprocess.run(["git", "add", "--", name], cwd=tmp_path, check=True, timeout=30)

    localized_text = "\uD55C\uAD6D\uC5B4\n"
    for name in (*READMES, "neural_weight_lab/static/i18n-ko.js", "tests/ui/i18n-catalog.mjs"):
        stage_file(name, localized_text)
    accepted = subprocess.run([sys.executable, str(guard)], capture_output=True, timeout=30)
    assert accepted.returncode == 0, accepted.stderr

    for name in ("README.ko.backup.md", "docs/README.ko.md", "neural_weight_lab/static/i18n/nested.js"):
        stage_file(name, localized_text)
    stage_file("neural_weight_lab/static/i18n-\uD55C.js", localized_text)
    rejected = subprocess.run([sys.executable, str(guard)], capture_output=True, timeout=30)
    assert rejected.returncode == 1
    assert b"README.ko.backup.md:1: non-English script" in rejected.stderr
    assert b"docs/README.ko.md:1: non-English script" in rejected.stderr
    assert b"neural_weight_lab/static/i18n/nested.js:1: non-English script" in rejected.stderr
    assert b": non-English path" in rejected.stderr
