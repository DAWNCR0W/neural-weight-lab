"""Rendered Chromium checks against real demo and native MoE checkpoints."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[2]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_multilingual(browser, origin, report, errors):
    headings = {
        "ja": "\u91cd\u307f\u30b9\u30bf\u30b8\u30aa",
        "ko": "\uac00\uc911\uce58 \uc2a4\ud29c\ub514\uc624",
        "es": "Estudio de pesos",
        "zh-CN": "\u6743\u91cd\u5de5\u4f5c\u53f0",
    }
    localized = browser.new_page(locale="ja-JP", viewport={"width": 1440, "height": 1000},
                                 reduced_motion="reduce")
    localized.on("pageerror", lambda error: errors.append(str(error)))
    language = localized.locator("#nwl-language")
    prompt = localized.locator("#ws-prompt")
    target = localized.locator("#ws-target")

    def expect_locale(locale, preference):
        expect(localized.locator("html")).to_have_attribute("lang", locale)
        expect(language).to_have_value(preference)
        expect(localized.get_by_role("heading", name=headings[locale], exact=True)).to_be_visible()

    try:
        localized.goto(origin + "/#studio", wait_until="networkidle")
        expect_locale("ja", "auto")
        literal_prompt = '  \u65e5\u672c\u8a9e <tag> & "quotes" \'apostrophe\' \u00a0 '
        literal_target = " \uac00 & < > \u00a0"
        prompt.fill(literal_prompt)
        target.fill(literal_target)
        localized.locator("#ws-settings summary").click()
        comparisons = localized.locator("#ws-comparisons")
        literal_comparisons = "\n  first line  \n<tag> & {label}\n"
        comparisons.fill(literal_comparisons)

        for selection, locale in (("ko", "ko"), ("es", "es"), ("zh-CN", "zh-CN"), ("auto", "ja")):
            language.select_option(selection)
            expect_locale(locale, selection)
            expect(prompt).to_have_value(literal_prompt)
            expect(target).to_have_value(literal_target)
            expect(comparisons).to_be_visible()
            assert comparisons.input_value() == literal_comparisons
            if locale == "es":
                localized.set_viewport_size({"width": 320, "height": 1000})
                dimensions = localized.evaluate("({document:document.documentElement.scrollWidth,viewport:innerWidth})")
                assert dimensions["document"] <= dimensions["viewport"] + 1, (
                    f"Spanish Studio overflow at 320px: {dimensions}"
                )
                report["viewports"].append(
                    {"width": 320, "tab": "studio", "locale": locale, "page_overflow": False}
                )
                localized.set_viewport_size({"width": 1440, "height": 1000})

        language.select_option("es")
        expect_locale("es", "es")
        localized.reload(wait_until="networkidle")
        expect_locale("es", "es")
        report["checks"].append(
            "Japanese browser default, Korean, Spanish and Simplified Chinese selections, and Auto preserve "
            "the literal Studio draft during switching. The selected language survives reload."
        )

        # Force a new document while keeping the saved Spanish preference.
        localized.goto(origin + "/?smoke=deep-link#studio-ko-example", wait_until="networkidle")
        expect_locale("ko", "ko")
        localized.locator("#ws-apply:enabled").wait_for()
        report["checks"].append("The legacy Korean Studio example opens and runs in Korean")
    finally:
        localized.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("test-results/browser"))
    parser.add_argument("--browser-executable", default=os.environ.get("NWL_BROWSER_EXECUTABLE"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    python = os.environ.get("NWL_TEST_PYTHON", sys.executable)
    report = {"status": "running", "checks": [], "viewports": [], "screenshots": [],
              "playwright": importlib.metadata.version("playwright"),
              "scope": "Real Chromium, offline synthetic demo and untrained native Qwen3-MoE checkpoint; common flows, expert editing and bounded responsive checks. No screen-reader or model-quality claim."}
    checks = report["checks"]
    started = time.monotonic()
    page = None
    playwright = None
    browser = None
    with tempfile.TemporaryDirectory(prefix="nwl-browser-") as temporary:
        temporary = Path(temporary)
        models, workspace = temporary / "models", temporary / "workspace"
        subprocess.run([python, str(ROOT / "tests/ui/make_expert_model.py"),
                        str(models / "expert-fixture")], cwd=ROOT, check=True,
                       capture_output=True, text=True, timeout=120)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        origin = f"http://127.0.0.1:{port}"
        with (output / "server.log").open("w", encoding="utf-8") as log:
            server = subprocess.Popen([python, "-m", "neural_weight_lab", "serve", "--demo",
                "--models-dir", str(models), "--workspace", str(workspace), "--port", str(port)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 120
                while True:
                    if server.poll() is not None:
                        raise RuntimeError("The browser test server exited; inspect server.log")
                    try:
                        with urlopen(origin + "/api/state", timeout=1) as response:
                            initial = json.load(response)
                        break
                    except (URLError, TimeoutError):
                        if time.monotonic() >= deadline:
                            raise TimeoutError("The browser test server did not become ready") from None
                        time.sleep(0.1)
                source_hashes = {str(path.relative_to(models)): file_hash(path)
                                 for path in models.rglob("*.safetensors")}
                assert source_hashes, "The real demo checkpoint must exist"
                report["application_version"] = initial["version"]
                playwright = sync_playwright().start()
                executable = args.browser_executable
                if not executable:
                    executable = shutil.which("google-chrome") or shutil.which("google-chrome-stable")
                if not executable and Path(playwright.chromium.executable_path).is_file():
                    executable = playwright.chromium.executable_path
                if not executable:
                    executable = shutil.which("chromium") or shutil.which("chromium-browser")
                if not executable:
                    raise RuntimeError("Install Chromium with playwright install chromium, or set NWL_BROWSER_EXECUTABLE")
                browser = playwright.chromium.launch(executable_path=executable, headless=True)
                report["browser"] = browser.version
                report["browser_executable"] = executable
                page = browser.new_page(locale="en-US", viewport={"width": 1440, "height": 1000},
                                        reduced_motion="reduce")
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on("requestfailed", lambda request: errors.append(f"Request failed: {request.url}"))

                def idle():
                    page.wait_for_function("document.querySelector('#busy-overlay')?.hidden === true")

                def navigate(tab):
                    menu = page.locator(".menu-toggle")
                    if menu.is_visible():
                        menu.click()
                    item = page.locator(f'.side-nav [data-tab="{tab}"]')
                    if not item.is_visible():
                        page.locator(".more-nav summary").click()
                    item.click()
                    idle()
                    assert page.locator("#main").evaluate("element => element === document.activeElement")

                def api(route):
                    response = page.request.get(origin + "/api" + route)
                    assert response.ok, f"Unexpected HTTP {response.status}: {route}"
                    return response.json()

                def disclosure(name, opened=True):
                    node = page.locator(f'details[data-disclosure="{name}"]')
                    if node.evaluate("element => element.open") != opened:
                        node.locator(":scope > summary").click()

                def tensor_values(name, size=32):
                    from urllib.parse import urlencode
                    return api("/tensor?" + urlencode({"name": name, "row": 0, "col": 0,
                                                       "rows": size, "cols": size}))["values"]

                def screenshot(name):
                    dismiss = page.get_by_role("button", name="Dismiss notification", exact=True)
                    while dismiss.count():
                        dismiss.first.click()
                    page.evaluate("window.scrollTo(0, 0)")
                    page.wait_for_function("window.scrollX === 0 && window.scrollY === 0")
                    path = output / name
                    page.screenshot(path=str(path), full_page=True)
                    report["screenshots"].append({"file": name, "sha256": file_hash(path)})

                page.goto(origin, wait_until="networkidle")
                page.locator(".task-grid").wait_for()
                page.get_by_role("button", name="Use light theme").click()
                assert page.locator("html").get_attribute("data-theme") == "light"
                page.reload()
                page.locator(".task-grid").wait_for()
                page.get_by_role("button", name="Use dark theme").click()
                checks.append("The selected theme survives reload and can be changed back")
                check_multilingual(browser, origin, report, errors)
                # Release the actual inventory response between press and release. A
                # background pane refresh must leave the sidebar and landmark mounted.
                page.evaluate("""() => {
                    const fetch = window.fetch.bind(window);
                    window.fetch = async (...args) => {
                      const result = await fetch(...args);
                      if (args[0] === '/api/hub/library') {
                        window.fetch = fetch;
                        await new Promise(resolve => { window.releaseInventory = resolve; });
                      }
                      return result;
                    };
                }""")
                navigate("library")
                page.wait_for_function("typeof window.releaseInventory === 'function'")
                page.locator("#library-local").click()
                page.locator("#library-open-path").wait_for()
                page.locator("#library-hub").click()
                page.locator("#library-query").wait_for()
                page.locator('.side-nav [data-tab="convert"]').hover()
                page.mouse.down()
                page.evaluate("""() => {
                    window.libraryPanel = document.querySelector('#library-root');
                    window.releaseInventory();
                }""")
                page.wait_for_function("!window.libraryPanel.isConnected", timeout=10000)
                page.evaluate("delete window.libraryPanel; delete window.releaseInventory")
                page.mouse.up()
                page.locator("#convert-source").wait_for()
                idle()
                assert page.locator("#main").evaluate("element => element === document.activeElement")
                checks.append("A delayed model inventory response preserves an in-progress navigation click")
                navigate("studio")
                page.locator("#ws-run").click()
                page.locator("#ws-apply:enabled").wait_for()
                page.locator(".ws-picker summary").click()
                assert page.locator(".ws-candidate").first.is_visible()
                page.locator("[data-ws=ai-explain]").click()
                page.locator("#na-model").wait_for()
                page.locator("[data-na=preview]").click()
                page.locator("[data-na=send]").wait_for()
                page.keyboard.press("Escape")
                assert not page.locator("#nwl-assistant").is_visible()
                assert api("/patch")["edits"] == []
                checks.append("Local library, offline converter, Studio trace and assistant preview leave the model intact")
                navigate("explorer")
                assert page.locator("#expert-choice").count() == 0
                assert "Dense model" in page.locator("#expert-browser").inner_text()
                disclosure("advanced-weight-tools")
                disclosure("matrix-address")
                field = page.locator('[data-form="edit"] input')
                original = float(field.input_value())
                field.fill("1.234")
                page.locator('[data-form="window"] [name="row"]').fill("1")
                page.locator('[data-form="window"] [name="col"]').fill("2")
                page.locator('[data-form="transform"] select').select_option("add")
                page.locator('[data-form="transform"] input').fill("0.25")
                toggle = page.locator('[data-mode="numeric"]')
                toggle.focus()
                toggle.press("Enter")
                assert page.evaluate("document.activeElement.dataset.mode") == "numeric"
                assert field.input_value() == "1.234"
                assert page.locator('[data-form="window"] [name="row"]').input_value() == "1"
                assert page.locator('[data-form="window"] [name="col"]').input_value() == "2"
                assert page.locator('[data-form="transform"] select').input_value() == "add"
                assert page.locator('[data-form="transform"] input').input_value() == "0.25"
                assert api("/state")["model"]["revision"] == 0
                checks.append("Display changes preserve unsubmitted drafts and keyboard focus without edits")
                field.fill("")
                page.locator('[data-mode="heatmap"]').click()
                assert field.input_value() == ""
                page.locator(".cell.selected").focus()
                page.keyboard.press("ArrowRight")
                assert page.evaluate("document.activeElement.dataset.col") == "1"
                page.keyboard.press("ArrowLeft")
                assert float(field.input_value()) == original
                checks.append("Coordinate navigation resets cell drafts and retains a single keyboard target")
                field.fill(str(original + 0.02))
                field.press("Enter")
                idle()
                expected = struct.unpack("f", struct.pack("f", original + 0.02))[0]
                assert float(field.input_value()) == expected
                assert api("/state")["model"]["revision"] == 1
                page.locator('.head-actions [data-action="undo"]').click()
                idle()
                assert float(field.input_value()) == original
                assert not api("/patch")["edits"]
                assert page.locator('[data-form="transform"] select').input_value() == "scale"
                checks.append("Native form submission applies the actual rounded edit and undo restores weights")
                disclosure("advanced-weight-tools", False)
                disclosure("matrix-address", False)
                navigate("compare")
                page.locator('[data-research-form="run"] button[type="submit"]').click()
                page.locator("#research-result .answer-review").wait_for(timeout=90000)
                assert page.locator("#research-result .generation-diagnostics").count() == 1
                assert page.locator("#research-result .answer-stop").count() == 4
                measured = next(job for job in api("/jobs")["jobs"] if job["kind"] == "benchmark")
                envelope = api("/jobs/" + measured["id"])
                assert envelope["status"] == "succeeded"
                checks.append("The real generated-answer comparison renders paired answers and termination details")
                for width in [1440, 768, 390, 320]:
                    page.set_viewport_size({"width": width, "height": 1000})
                    for tab in ["start", "library", "convert", "studio", "explorer", "compare", "edit", "research", "experiments", "history"]:
                        navigate(tab)
                        if tab == "compare":
                            page.locator("#research-result .answer-review > summary").click()
                            page.locator("#research-result .answer-example > summary").first.click()
                        dimensions = page.evaluate("({document:document.documentElement.scrollWidth,viewport:innerWidth})")
                        assert dimensions["document"] <= dimensions["viewport"] + 1, f"Page overflow at {width}px on {tab}: {dimensions}"
                        report["viewports"].append({"width": width, "tab": tab, "page_overflow": False})
                        if width in [1440, 390]:
                            screenshot(f"{tab}-{width}.png")
                        if tab == "compare":
                            page.locator("#research-result .answer-example > summary").first.click()
                            page.locator("#research-result .answer-review > summary").click()
                    if width <= 700:
                        page.locator(".menu-toggle").click()
                        page.keyboard.press("Escape")
                        assert page.locator(".menu-toggle").get_attribute("aria-expanded") == "false"
                        assert page.locator(".menu-toggle").evaluate("element => element === document.activeElement")
                checks.append("Seven workspace routes render without document overflow at 1440, 768, 390 and 320 CSS pixels")
                checks.append("Mobile navigation closes with Escape and returns keyboard focus to its trigger")

                page.set_viewport_size({"width": 1440, "height": 1000})
                navigate("start")
                page.locator("#model-select").select_option("expert-fixture")
                page.locator('[data-form="open"] button[type="submit"]').click()
                idle()
                navigate("explorer")
                assert page.locator("#expert-component").input_value() == "down"
                page.locator("#expert-layer").select_option("1")
                idle()
                page.locator("#expert-choice").select_option("routed:2")
                idle()
                page.locator("#expert-component").select_option("up")
                idle()
                page.locator("#expert-component").select_option("down")
                idle()
                target = "model.layers.1.mlp.experts.2.down_proj.weight"
                neighbor = "model.layers.1.mlp.experts.3.down_proj.weight"
                assert target in page.locator('[data-disclosure="component-metadata"]').text_content()
                assert "Expert 2" in page.locator(".manual-target").inner_text()
                before, neighbor_before = tensor_values(target), tensor_values(neighbor)
                revision = api("/state")["model"]["revision"]
                assert len(before) == 32 and len(before[0]) == 32
                checks.append("Native MoE layer, expert and component selectors resolve the exact stored tensor")

                page.locator('[data-action="manual-percent"][data-percent="5"]').click()
                page.locator('[data-form="weight-preview"] button[type="submit"]').click()
                idle()
                page.locator(".weight-preview").wait_for()
                assert api("/state")["model"]["revision"] == revision
                assert not api("/patch")["edits"]
                assert "256" in page.locator(".weight-preview").inner_text()
                assert "1,024" in page.locator(".manual-target").inner_text()
                page.locator('[data-manual-field="percent"]').fill("10")
                assert page.locator('[data-action="weight-apply"]').count() == 0
                page.locator('[data-action="manual-percent"][data-percent="5"]').click()
                page.locator('[data-form="weight-preview"] button[type="submit"]').click()
                idle()
                page.locator('[data-action="weight-apply"]').click()
                idle()
                page.locator(".manual-applied").wait_for()
                after = tensor_values(target)
                for row in range(32):
                    for col in range(32):
                        expected = before[row][col]
                        if row < 16 and col < 16:
                            expected = struct.unpack("f", struct.pack("f", expected * 1.05))[0]
                        assert after[row][col] == expected, (row, col, after[row][col], expected)
                assert tensor_values(neighbor) == neighbor_before
                edits = api("/patch")["edits"]
                assert len(edits) == 256 and all(edit["tensor"] == target for edit in edits)
                assert api("/state")["model"]["revision"] == revision + 1
                checks.append("Preview does not edit; changed drafts invalidate Apply; apply changes only the displayed 256-value expert window with exact storage rounding")

                page.locator('.manual-applied [data-tab="compare"]').click()
                idle()
                for index, (prompt, answer) in enumerate([("hello", " world"), ("good", " morning")]):
                    if index:
                        page.locator('[data-action="research-add-dataset"]').click()
                    page.locator(f'[data-dataset-index="{index}"][data-dataset-field="prompt"]').fill(prompt)
                    page.locator(f'[data-dataset-index="{index}"][data-dataset-field="answer"]').fill(answer)
                page.locator('[data-research-form="run"] button[type="submit"]').click()
                page.locator("#research-result .answer-review").wait_for(timeout=90000)
                assert page.locator("#research-result .generation-diagnostics").count() == 1
                checks.append("The expert edit opens a real original-versus-edited generated-answer comparison on the untrained native MoE fixture")
                screenshot("expert-comparison-1440.png")
                navigate("explorer")
                assert "all current edits" in page.locator(".compare-scope-note").inner_text()
                page.locator('.head-actions [data-action="undo"]').click()
                idle()
                assert tensor_values(target) == before
                assert tensor_values(neighbor) == neighbor_before
                assert not api("/patch")["edits"]
                checks.append("One Undo restores the complete expert window and preserves the neighboring expert")

                page.locator('[data-action="manual-scope"][data-scope="cell"]').click()
                cell_value = before[0][0] + 0.001
                page.locator('[data-manual-field="cellValue"]').fill(str(cell_value))
                page.locator('[data-form="weight-preview"] button[type="submit"]').click()
                idle()
                page.locator('[data-action="weight-apply"]').click()
                idle()
                cell_edits = api("/patch")["edits"]
                assert len(cell_edits) == 1 and cell_edits[0]["tensor"] == target
                assert cell_edits[0]["indices"] == [0, 0]
                page.locator('.manual-applied [data-action="undo"]').click()
                idle()
                assert tensor_values(target) == before and not api("/patch")["edits"]
                checks.append("The one-weight flow edits exactly the selected coordinate and its contextual Undo restores it")

                for width in [1440, 768, 390, 320]:
                    page.set_viewport_size({"width": width, "height": 1000})
                    page.locator('[data-action="manual-percent"][data-percent="5"]').click()
                    page.locator('[data-form="weight-preview"] button[type="submit"]').click()
                    idle()
                    dimensions = page.evaluate("({document:document.documentElement.scrollWidth,viewport:innerWidth})")
                    assert dimensions["document"] <= dimensions["viewport"] + 1, f"Expert preview overflow at {width}px: {dimensions}"
                    report["viewports"].append({"width": width, "tab": "expert-preview", "page_overflow": False})
                    if width <= 700:
                        assert page.locator(".manual-matrix").bounding_box()["y"] < page.locator(".manual-controls").bounding_box()["y"]
                    if width in [1440, 390]:
                        screenshot(f"expert-preview-{width}.png")
                checks.append("Expert selection, numerical scope and exact preview remain usable without document overflow at four widths; mobile inspection precedes editing")
                assert not errors, errors
                assert {str(path.relative_to(models)): file_hash(path)
                        for path in models.rglob("*.safetensors")} == source_hashes
                assert not api("/patch")["edits"]
                checks.append("Source checkpoint bytes remain identical, edits restored, and no browser JavaScript or request failures")
                report["status"] = "passed"
            except BaseException as error:
                report["status"] = "failed"
                report["error"] = f"{type(error).__name__}: {error}"
                if page:
                    try:
                        page.screenshot(path=str(output / "failure.png"), full_page=True)
                    except Exception:
                        pass
                raise
            finally:
                if browser:
                    browser.close()
                if playwright:
                    playwright.stop()
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)
                report["elapsed_seconds"] = round(time.monotonic() - started, 3)
                (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
