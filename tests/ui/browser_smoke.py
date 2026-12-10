"""Rendered Chromium checks against a temporary real server and offline demo."""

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

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[2]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
              "scope": "Real Chromium, offline synthetic demo, common flows and bounded responsive checks; no screen-reader or model-quality claim."}
    checks = report["checks"]
    started = time.monotonic()
    page = None
    playwright = None
    browser = None
    with tempfile.TemporaryDirectory(prefix="nwl-browser-") as temporary:
        temporary = Path(temporary)
        models, workspace = temporary / "models", temporary / "workspace"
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
                page = browser.new_page(viewport={"width": 1440, "height": 1000}, reduced_motion="reduce")
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on("requestfailed", lambda request: errors.append(f"Request failed: {request.url}"))

                def idle():
                    page.wait_for_function("document.querySelector('#busy-overlay')?.hidden === true")

                def navigate(tab):
                    menu = page.locator(".menu-toggle")
                    if menu.is_visible():
                        menu.click()
                    page.locator(f'.side-nav [data-tab="{tab}"]').click()
                    idle()
                    assert page.locator("#main").evaluate("element => element === document.activeElement")

                def api(route):
                    response = page.request.get(origin + "/api" + route)
                    assert response.ok, f"Unexpected HTTP {response.status}: {route}"
                    return response.json()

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
                navigate("explorer")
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
                    for tab in ["start", "explorer", "compare", "edit"]:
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
                checks.append("Four common routes render without document overflow at 1440, 768, 390 and 320 CSS pixels")
                checks.append("Mobile navigation closes with Escape and returns keyboard focus to its trigger")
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
