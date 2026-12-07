# UI integration smoke test · v0.2

This test evaluates the shipped JavaScript in **happy-dom** and drives its actual controls against a temporary **FastAPI + PyTorch** server. The harness starts the server, creates its deterministic offline demo, chooses an available loopback port, and removes its temporary model/workspace after completion. It does not use external model downloads, API keys, or a running user workspace.

## Run from the repository root

Requires Python 3.10+ with the application's research dependencies and Node.js 20+:

```bash
python -m pip install -e ".[research,dev]"
npm ci --prefix tests/ui
npm test --prefix tests/ui
```

If the desired Python executable is not `python`, set `NWL_TEST_PYTHON` to its executable path before running the test. The Node process and the Python subprocess must be able to communicate over loopback. CPU PyTorch is sufficient; no GPU is required.

The test exits nonzero on failure. The current v0.2 suite reports **15 named check groups**, prints its validation scope on success, and includes the server log tail on failure.

## What it verifies

- Rendered values match the real checkpoint, including coordinate selection and basic control accessibility attributes.
- A UI edit produces the exact dtype-rounded value in the backend; undo and redo update the revision and restore the values correctly.
- Sensitivity compares actual autograd derivatives with an actual temporary intervention, and restores the model afterward.
- Evaluation, candidate ranking, ablation, SVD, and activation summaries come from the real runtime and satisfy numerical invariants.
- A measured projected-gradient proposal changes no weights until application; applying it creates one revision-checked transaction.
- History, patch downloads, and per-experiment weight snapshots correspond to persisted server records.
- The research screen validates an explicit JSONL split, submits a real queued original/current comparison, displays task metrics, and makes known demo-training contamination visible.
- Activation patching uses prompt-only activations. Patching the complete final output vector for one target token reproduces the clean score.
- Sparse directional probes return forward measurements. Contrastive profiles render the submitted experiment and return six candidates explicitly labeled as unverified semantic hypotheses; detailed discovery/holdout numerical checks live in the Python suite.
- SAE controls train a small real ReLU dictionary, persist its artifact, and evaluate a residual-preserving feature intervention. A feature scale of one leaves the measured model score unchanged.
- The guarded-edit workflow evaluates a proposal before applying it. Repeated apply/refresh clicks emit exactly one application request and no competing metadata request, and the visible successful result corresponds to the new revision.
- The frozen-head certificate screen reports the narrow exact-real affine result and its scope; it does not present this as proof of general floating-point model behavior.
- The original SafeTensors bytes are identical after all operations, and no JavaScript errors occurred.

Only browser download plumbing is adapted: object URLs and download clicks are captured in memory so their actual JSON content can be checked. API responses and research results are never mocked. Research controls submit actual `/api/jobs` requests and wait for the exact completed experiment ID to appear in the result panel, including SAE evaluation; queuing is not simulated with fabricated measurements.

The UI smoke suite covers integration, not every mathematical or concurrency boundary. Python tests separately check cancellation and temporary-state restoration, stale sessions/revisions, queue limits, dataset overlap and bootstrap edge cases, SAE fingerprint/shape checks, heldout rejection, and exact affine bounds against exhaustive small boxes. See [architecture](../../docs/architecture.md), [evaluation](../../docs/evaluation.md), [editing](../../docs/editing.md), and [interpretability](../../docs/interpretability.md) for those contracts.

## What it does not verify

happy-dom does **not** lay out or render CSS. This test is not screenshot verification, a real-browser test, an accessibility audit, or a measurement of mobile layout. The interface includes responsive CSS, bounded scrollable tensor regions, explicit control labels, focus indicators, and a mobile navigation close control; those source-level provisions still warrant normal browser testing on target devices.

These small synthetic-model exercises are not a benchmark of language or coding ability, a demonstration of monosemantic features, or a measurement of large-model GPU speed and memory. Optional harness integration has separate Python coverage; this UI test does not download or run an external benchmark suite.

The initial development environment could not download the missing Chromium executable (HTTP 403), so no successful browser screenshot check is claimed.
