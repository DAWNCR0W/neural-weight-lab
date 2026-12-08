# Validation record — v0.3.0, 2026-12-08

This record separates executable software checks from model-quality evidence. The new functionality measures submitted experiments; passing its tests does not establish universal semantic interpretation or general capability improvement.

## Executed local checks

| Check | Observed result |
|---|---|
| Offline Python suite with optional harness installed | **291 passed**, one dependency deprecation warning, in 22.32 seconds |
| Ruff, JavaScript syntax and whitespace checks | Passed |
| Real FastAPI/PyTorch UI DOM integration | **18 check groups passed**, no JavaScript page errors |
| SmolLM2-135M-Instruct and pinned ARC-Easy | Frozen two-step campaign and all 64 test comparisons completed; source/overlay/tensor restoration passed |
| Official GPT-2 and public standard/ReLU SAE | Import, independent source-formula comparison, reconstruction and interventions completed; state and file restoration passed |

The core tests require no network, external datasets or downloaded models. They create actual SafeTensors files and small executable models. The optional harness tests call the real `lm_eval` evaluator on an in-memory task. The two separately documented public-model runs use immutable source revisions and exact file hashes.

The UI suite drives shipped JavaScript with happy-dom against an actual temporary server. It covers validation, queued computations, exact result IDs, proposed/applied revisions, data-overlap labels, feature no-ops and immutable source bytes. **It does not render CSS or establish real-browser visual correctness.** A Playwright Chromium installation attempt returned HTTP 403; no screenshot verification is claimed.

## New numerical and lifecycle coverage

- Multiple-choice tests check independent likelihood calculations, joint token boundaries, all three denominators, answer-label mapping, ties, flips, paired comparisons and baseline restoration. Scientific case and Unicode symbols remain intact; exact or token-identical alternatives are rejected.
- Campaign tests exercise cumulative loss hidden by individually tolerated edits, acquisition versus later-best retention, earlier target protection, rejection, a once-only final audit, report-only audit labeling, overlapping coordinates, cancellation and exact restoration of gradients, loaded values and workspace state.
- External SAE tests compare both input-bias modes against independent `functional.linear` calculations and a direct intervention hook. They check config/weight contracts, tampering, atomic publication, cancellation, unknown training overlap, source immutability and scale-one behavior.
- API/CLI tests use actual models to check stale or rejected proposal application, path confinement, exclusive outputs, and downloaded source config. Injected post-commit persistence failures retain the saved artifact and report an unconfirmed journal/report rather than a failed import.
- Audit history tests distinguish an unused declaration, first actual observation and repeated observation. Bare token IDs are not comparable across unrelated tokenizers; normalized text overlap is checked independently.
- Official GPT-2 compatibility is reproduced in a tiny fixture with unprefixed parameter names and legacy F32 masks. Tests verify original logits, sensitivity, source-name baseline restoration, source immutability, exact mask validation and rejection of unrecognized buffers or non-source intervention aliases.
- Reference-script guards check source allowlists, symlinks, output boundaries and final implementation identities without model downloads. Distribution checks compare packaged code and build metadata with this checkout.

## Actual model results and limits

### ARC and cumulative editing

[The ARC reference record](arc-reference-validation.md) and its [aggregate JSON](evidence/v0.3.0-arc-summary.json) fix model and dataset revisions, 80 source IDs, two edit steps, tolerance 0.01 and all scoring choices before inference. The test subset is 64 questions; edit/gate/preservation inputs come from train and the final four audit inputs come from validation.

Step one was rejected by its holdout gate. Step two was accepted, producing four effective BF16 coordinate changes with L2 displacement 0.015625. Final target mean log-probability changed by about +0.002250; preservation mean changed by −0.001264, with worst individual change −0.003412. The four final audit inputs passed the prespecified 0.01 loss tolerance. Only one step was acquired, so backward transfer is `null`; this run does not demonstrate retention over multiple accepted edits.

Test accuracy did not improve: sum **32/64 → 32/64**, character **26/64 → 26/64**, token **31/64 → 31/64**, with no prediction flips. The primary mean gold-margin change was approximately −0.00015977. A degenerate accuracy-change bootstrap interval does not imply zero population risk. No model-pretraining overlap guarantee, official full ARC score, or broader task improvement is claimed.

The first attempt stopped before inference because case folding merged a legitimate capitalization-sensitive scientific choice. The validator correction preserved the original files, source IDs, seed and all thresholds. The failed preflight is retained; examples were not replaced based on outcomes.

### Public external SAE

[The external-SAE record](external-sae-reference-validation.md) and its [JSON](evidence/v0.3.0-external-sae-summary.json) use GPT-2 with 124,439,808 executable parameters and a 768 × 24,576 dictionary. The maximum encoder and reconstruction discrepancy against an independent source formula was approximately **1.1920929e-7**. Reconstruction MSE was about **0.0001258524**, and mean active features were **10.5**.

Prespecified feature 0 was inactive on all four authored inputs, so its removal changed no score. Scale one preserved complete prompt logits exactly. Reconstruction replacement changed the selected target log-probability by about +0.008458 on average; this is not an accuracy or general capability result.

The bound HF module is shape checked, not proven equivalent to the source TransformerLens hook. The source config declares a BOS convention that differs from this runtime, and centering/folding is unverified. External training overlap is `null`. The modern config license is unlisted; the identical weights' MIT provenance is recorded separately. No downloaded weights, configs or ARC question text are redistributed.

## Environment and release gates

Local execution used Linux and Python 3.12.16, CPU Torch 2.15.0+cpu, Transformers 4.57.6, NumPy 2.5.5, SafeTensors 0.8.0, FastAPI 0.165.2, Starlette 1.10.0, httpx 0.29.0, Pydantic 2.14.4 and Uvicorn 0.56.0. Development tools were pytest 9.2.0 and Ruff 0.17.6. Optional integration used lm-eval 0.4.13, datasets 3.6.0, huggingface-hub 0.36.2 and PyArrow 26.0.1. The suite emitted Starlette's warning that its httpx TestClient integration is deprecated; it caused no failure.

The required GitHub workflow executes core tests and builds on Ubuntu/Windows Python 3.11, optional harness tests on Ubuntu Python 3.12, and the real-backend DOM suite on Linux. The final main release job depends on all verification jobs. It checks same-run Linux distributions and their SHA-256 checksums before publishing the wheel, source archive and checksum manifest. [Actions](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml) is authoritative for each commit's remote pass/skip totals.

The first PR Windows run exposed a test-fixture newline mismatch: nine distribution-guard cases wrote their checkout with Windows-translated CRLF while their supposedly matching archive contained LF. The actual byte-equality guard correctly rejected those inconsistent fixtures; the other 280 core tests passed and two optional cases skipped. The fixture now writes explicit UTF-8 bytes on every platform, preserving all intended archive mutations. All 21 focused guard tests passed locally after this correction. The corrected PR and original main verification subsequently passed their Ubuntu/Windows core checks, optional harness checks and Linux UI checks before the original publication. Runtime/scoring code and published model measurements were unchanged.

The source archive contains the authored examples, both reproduction scripts, published aggregate evidence, current package source, build metadata and versioned release notes. It excludes model weights. This release does not publish to PyPI.

No CUDA, MPS, RTX 5090, multi-billion-parameter performance, complete ARC/SAEBench run or real-browser rendering measurement was performed. The next experimental gates remain explicit in the [research roadmap](research-roadmap.md).

## English history and release verification

All maintained prose, UI labels, authored examples and historical source snapshots are now English. The 13 inventoried historical commits were rebuilt with their original authors, dates, parent topology, paths and modes. A complete Git bundle backup was verified before rewriting. The language audit scanned 159 distinct historical blobs; the current main branch also contains this verification record and a language policy/CI guard. The [provenance record](history-and-language.md) explains changed hashes and platform-retained PR views.

The translated synthetic corpus has 37 vocabulary entries and 11,669 parameters. Local verification passed **54 Python tests and 9 DOM groups** for the final v0.1 implementation, **157 Python tests and 15 DOM groups** for v0.2.0, and **291 Python tests and 18 DOM groups** for v0.3.0. Optional harness tests were installed for these local totals. The v0.3 suite completed in 22.32 seconds with the same dependency deprecation warning.

The first translated v0.3 run exposed one numerical-test assumption: its fixed absolute tolerance of 1e-6 was smaller than one float32 step at a score near -23.83. Independent linear and matrix-multiply-plus-bias paths differed by exactly one representable step; the intervention effect was over 171,000 such steps. The test now permits exactly one score-dtype ULP, disables relative tolerance, and requires the intervention effect to exceed 16 ULPs. Both parameterizations and the complete suite passed. No scoring or SAE conversion algorithm changed.

Both public-model protocols were actually rerun with the English runtime hash. All scientific numerical outcomes matched; elapsed time, memory observations and execution hashes changed. These repeats reuse the same examples and add no independent evidence. Current aggregate JSON files are exact copies of the new summaries. Historical snapshots retain their originally recorded hashes, with an explicit old-to-English mapping instead of fabricated measurements.

The English reissue uses a dedicated maintenance workflow. It tests v0.2.0 and v0.3.0 on Ubuntu/Windows, runs both actual optional-harness integrations, builds each release, and verifies every shipped package byte against its exact tag checkout. Only after these jobs pass does publication atomically update the inventoried branches/tags with expected-SHA leases, replace release notes and assets, and verify remote SHA-256 digests. A final normal workflow is dispatched on the rewritten main commit. The workflow results are authoritative for remote completion.

## Reproduce software checks

```bash
python -m pip install -e '.[evaluation,dev]'
ruff check .
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
npm ci --prefix tests/ui
npm test --prefix tests/ui
python -m build
python scripts/prepare_release.py
```

The public-model records above contain separate commands with explicit `--download` for the immutable allowlists. Once cached, the same commands run offline. Use new result paths; existing evidence is never overwritten.
