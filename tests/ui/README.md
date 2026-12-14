# UI integration and rendered-browser checks

This test evaluates the shipped JavaScript in **happy-dom** and drives its actual controls against a temporary **FastAPI + PyTorch** server. The harness starts the server, creates its deterministic offline demo, chooses an available loopback port, and removes its temporary model/workspace after completion. It does not use external model downloads, API keys, or a running user workspace.

## Run from the repository root

Requires Python 3.10+ with the application's research dependencies and Node.js 20+:

```bash
python -m pip install -e ".[research,dev]"
npm ci --prefix tests/ui
npm test --prefix tests/ui
```

If the desired Python executable is not `python`, set `NWL_TEST_PYTHON` to its executable path before running the test. The Node process and the Python subprocess must be able to communicate over loopback. CPU PyTorch is sufficient; no GPU is required.

The tests exit nonzero on failure. The common DOM suite reports **57 named check groups**; the separate `manual-weights.mjs` suite covers actual expert selection and numerical previews. Both print their validation scope on success and include the server log tail on failure.

## What it verifies

- Task-oriented Start, Weights, Compare effects, and Guided edit routes; advanced tools are progressively disclosed by purpose.
- Metadata-only model previews, actionable execution restrictions, missing-checkpoint errors, and preservation of the active edited session. A delayed real metadata response cannot replace readiness for a newer selection. A known relative path beyond bounded discovery can be checked and opened.
- An actual queued execution check performs exact loading and a bounded finite forward pass. Completed evidence survives a later busy queue. Actual queued cancellation is requested through the UI and restoration is awaited.
- Generated-answer, multiple-choice, and target/preservation/holdout editors submit actual structured data. JSON wrappers, metadata, leading spaces, and explicit answer indices are preserved.
- Opening another checkpoint requires confirmation when current edits have not been exported. Cancelling sends no open request. Inspection-only checkpoints retain weight browsing and disable unavailable execution paths. Unchanged demo defaults are cleared for a real-model session.
- Metadata-only eligibility excludes oversized and read-only tensors from guided gradients; this check does not allocate or execute a large embedding.
- Keyboard matrix selection uses one tab stop and arrow navigation with restored focus. Changed proposal inputs disable application until the measured settings are restored. A proposal submitted outside the current UI must load its actual recorded inputs and receive explicit review before application.

- Weight studio captures competing tokens and links a proposal to full-model checks. The demo verifies internal discovery, an arbitrary coordinate, a multi-value comparison, eight extra prompts, generated continuations, stale input invalidation, apply, and undo.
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
- The guarded-edit workflow evaluates a proposal before applying it. Repeated apply/navigation clicks emit exactly one application request and no competing metadata request, and the visible successful result corresponds to the new revision.
- The multiple-choice screen validates real candidates and displays original/current accuracy under sum, character and token normalization.
- The frozen two-step campaign renders its target retention matrix and final audit, restores the starting workspace, then applies an accepted proposal once through the UI.
- The external SAE screen imports a locally authored standard/ReLU fixture, downloads its source config, and evaluates a scale-one no-op. Unknown external training overlap is visibly distinct from an independent holdout. The fixture is generated by `make_external_sae.py`; no downloaded model or SAE is used in this suite.
- The frozen-head certificate screen reports the narrow exact-real affine result and its scope; it does not present this as proof of general floating-point model behavior.
- The replication screen validates a real two-cell plan, runs every cell from the current overlay, reports a shared-question interval, and has no winning-proposal apply control. An actually failed replication keeps its partial journal evidence and visible missing aggregate, and downloads the exact complete job/result envelope.
- The semantic screen evaluates the authored examples against the actually imported SAE, displays unverified hypothesis status, external training uncertainty, sham/removal/addition/random controls and held-out counterexamples.
- The framework screen exposes its bounded local GPT-2 requirements and displays the actual model-specific requirement and disables unsupported submission before a job is queued. Successful independent HF/TL execution and API/CLI paths are verified separately by the optional Python suite.
- Unsubmitted numerical edits and visible-window transformation drafts survive redraws without changing any weights. Drafts reset when the target, tensor, session or revision changes, and empty in-progress values remain empty.
- Cursor/focus restoration distinguishes same-named controls and ordinary prompt/path inputs. Single-dataset and suite results show exact paired returned strings, token counts and stopping reasons outside raw JSON.
- The original SafeTensors bytes are identical after all operations, and no JavaScript errors occurred.

Browser-only delivery and dialogs are adapted: the native model-switch confirmation is supplied a deterministic user choice, and object URLs and download clicks are captured in memory so their actual JSON content can be checked. API responses and research results are never mocked. One real metadata response is deliberately held before delivery to test a changed-selection race; its backend content is unchanged. Research controls submit actual `/api/jobs` requests and wait for the exact completed experiment ID to appear in the result panel, including SAE evaluation; queuing is not simulated with fabricated measurements.

The UI smoke suite covers integration, not every mathematical or concurrency boundary. Python tests separately check cancellation and temporary-state restoration, stale sessions/revisions, queue limits, dataset overlap and bootstrap edge cases, SAE fingerprint/shape checks, heldout rejection, and exact affine bounds against exhaustive small boxes. See [architecture](../../docs/architecture.md), [evaluation](../../docs/evaluation.md), [editing](../../docs/editing.md), and [interpretability](../../docs/interpretability.md) for those contracts.

## What it does not verify

happy-dom does **not** lay out or render CSS. This test is not screenshot verification, a real-browser test, an accessibility audit, or a measurement of mobile layout. The interface includes responsive CSS, bounded scrollable tensor regions, explicit control labels, focus indicators, and a mobile navigation close control; those source-level provisions still warrant normal browser testing on target devices.

These small synthetic-model exercises are not a benchmark of language or coding ability, a demonstration of monosemantic features, or a measurement of large-model GPU speed and memory. Optional harness integration has separate Python coverage; this UI test does not download or run an external benchmark suite.

The v0.3 development environment also returned HTTP 403 while downloading the missing Playwright Chromium executable. In v0.5 a cloud-browser attempt could not reach the local server and was then blocked by its URL security policy. Those historical groups were DOM integration checks; no successful browser screenshot or visual-audit check was claimed.

See [web workflows](../../docs/ui-workflows.md) for interaction contracts and verification limits.

## Rendered Chromium runner

The expert suite uses `make_expert_model.py` to save a small native untrained
Qwen3-MoE checkpoint. It also checks authored structural fixtures for shared,
unsupported fused, empty and oversized expert weights. Responses remain real;
one real preview is delayed to verify stale delivery. It checks exact values,
session/revision recovery and untouched neighboring experts. These fixtures do
not demonstrate pretrained model quality.

`browser_smoke.py` complements the DOM suite with actual browser layout and
native keyboard/form behavior. Install Python Playwright and either its browser
or a local Chrome executable:

```bash
python -m pip install playwright
python -m playwright install chromium
python tests/ui/browser_smoke.py --output-dir test-results/browser
```

Use `NWL_BROWSER_EXECUTABLE` or `--browser-executable /path/to/chrome` for an
existing browser. `NWL_TEST_PYTHON` selects the backend Python when different from
the runner's interpreter. On hosted Linux CI the runner can use preinstalled
Google Chrome. Browser absence and assertion failures exit nonzero.

The test launches a temporary real FastAPI/PyTorch demo and native Qwen3-MoE
checkpoint. It makes and undoes rounded edits, selects an actual expert, checks
exact partial-window and single-coordinate changes, compares generated answers,
and checks seven workspace routes plus expert preview at 1440, 768, 390 and 320
CSS-pixel widths. It checks page overflow, drafts, keyboard focus, native forms,
answer details and mobile menu dismissal. It saves a JSON report, server log and
seventeen full-page screenshots at desktop/mobile widths. Original SafeTensors
hashes and an empty final overlay are required.

It does not compare pixels against a golden screenshot, certify accessibility,
test a physical phone or test other browser engines. Retained screenshots must
be inspected before asserting a visual-quality result. The initial local v0.8
attempt could not launch the installed wrapper because its Chromium binary was
missing; the official Playwright CDN download returned HTTP 403. A hosted pass,
when available, is separate evidence and belongs in the release validation log.

## Languages

`npm run test:i18n --prefix tests/ui` exercises the locale selector, link
overrides, storage fallback, catalog registration and named placeholders.
The live Studio smoke test switches languages on a measured draft and
checks that it is still applicable without another model call. Browser
coverage includes a Japanese browser preference, a literal prompt with
special characters, reload persistence, a narrow Spanish layout, and the
legacy Korean example link.

## Workbench navigation

`node tests/ui/routes.mjs` checks session boundaries, deep links and history
navigation during a busy operation. The rendered suite follows a measured
trial from Studio to a specific cell, restores the draft with Back and
returns to the grid with Forward. It also simulates one failed check before
retrying against the local server, checks focus in the mobile search dialog
and visits the main panes across languages and screen sizes.
