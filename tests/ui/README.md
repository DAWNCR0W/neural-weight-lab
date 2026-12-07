# UI integration smoke test

This test evaluates the shipped JavaScript in **happy-dom** and drives its actual controls against a temporary **FastAPI + PyTorch** server. The harness starts the server, creates its deterministic offline demo, chooses an available loopback port, and removes its temporary model/workspace after completion. It does not use external model downloads, API keys, or a running user workspace.

## Run from the repository root

Requires Python 3.10+ with the application's research dependencies and Node.js 20+:

```bash
python -m pip install -e ".[research,dev]"
npm ci --prefix tests/ui
npm test --prefix tests/ui
```

If the desired Python executable is not `python`, set `NWL_TEST_PYTHON` to its executable path before running the test. The Node process and the Python subprocess must be able to communicate over loopback. CPU PyTorch is sufficient; no GPU is required.

The test exits nonzero on failure. It prints named checks and the validation scope on success, and includes the server log tail on failure.

## What it verifies

- Rendered values match the real checkpoint, including coordinate selection and basic control accessibility attributes.
- A UI edit produces the exact dtype-rounded value in the backend; undo and redo update the revision and restore the values correctly.
- Sensitivity compares actual autograd derivatives with an actual temporary intervention, and restores the model afterward.
- Evaluation, candidate ranking, ablation, SVD, and activation summaries come from the real runtime and satisfy numerical invariants.
- A measured projected-gradient proposal changes no weights until application; applying it creates one guarded revision.
- History, patch downloads, and per-experiment weight snapshots correspond to persisted server records.
- The original SafeTensors bytes are identical after all operations, and no JavaScript errors occurred.

Only browser download plumbing is adapted: object URLs and download clicks are captured in memory so their actual JSON content can be checked. API responses and research results are never mocked.

## What it does not verify

happy-dom does **not** lay out or render CSS. This test is not screenshot verification, a real-browser test, an accessibility audit, or a measurement of mobile layout. The interface includes responsive CSS, bounded scrollable tensor regions, explicit control labels, focus indicators, and a mobile navigation close control; those source-level provisions still warrant normal browser testing on target devices.

The initial development environment could not download the missing Chromium executable (HTTP 403), so no successful browser screenshot check is claimed.
