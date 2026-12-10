# v0.9 validation record

This release addresses the missing expert-oriented editing workflow. Validation
separates exact checkpoint selection and numerical edits, rendered browser
behavior, native inference integration and model quality.

## Acceptance gates

- Offline Python tests against actual native saved MoE checkpoints, including
  metadata-only discovery, projection shapes, shared experts and rejected
  ambiguous layouts. A large synthetic metadata catalog checks bounded
  per-layer responses without allocating a large model.
- Numerical preview tests for exact F16/BF16/F32 storage rounding, cell/window
  scope, empty or scalar boundaries, atomic undo, capacity limits and rejected
  stale/tampered requests. Preview must leave values, history and revision
  unchanged. Apply must change only the declared coordinates.
- API tests for strict payloads, session/revision/source/metadata binding,
  authentication, pending jobs and inspection-only numeric editing.
- Real-backend DOM tests and a separate real Chromium workflow. The browser
  opens an untrained native Qwen3-MoE checkpoint, selects an actual layer/expert,
  previews and applies a window, verifies exact stored values and the untouched
  neighboring expert, compares generated answers, and restores the edit.
- Responsive checks at 1440, 768, 390 and 320 CSS pixels, including the populated
  expert preview. Keyboard navigation, draft preservation and source checkpoint
  hashes remain covered.
- Three pinned public models under the fresh
  [v0.9 source-frozen reference](v0.9-runtime-reference.md). Every current shipped
  implementation hash must match; repeated fixtures are not independent data.
- Ubuntu/Windows core CI, actual optional framework/harness execution, English
  repository guard, Ruff, distribution-byte checks and release-evidence archival.

## Observed local executions

The final complete optional Python environment passed **1,265 tests with no
skips** in **62.26 seconds**, including the final archive transport regressions.
This includes actual optional framework and evaluation-harness execution. The
common UI suite passed **57 real-backend DOM groups**, the separate generation
renderer checks passed, and the new manual-edit suite passed **16 groups**
covering native expert selection, stale requests and invalid layouts against
the actual server.

All 45 declared current implementation/protocol files remained byte-identical
across that final Python run. Its canonical source-inventory SHA-256 is
`a2f3cbf834cc9f3e3cddaaf916ab22c368389c2eeb786e100bd7a6747c75ff11`.
An existing Starlette `httpx` deprecation warning was observed; there were no
test failures or errors.

The [local Chromium report](evidence/v0.9.0-local-browser-report.json) passed
**13 functional groups and 20 route/viewport checks** in Chrome 158.0.8127.0
with Playwright 1.62.0 in 23.029 seconds. It verifies exact expert-window values,
the untouched neighboring expert, a real generated-answer comparison, atomic
Undo, single-cell editing, keyboard behavior and unchanged source bytes. The
desktop and mobile expert captures were inspected after the pass.

The final scale checks use 450 actual SafeTensors entries. They verify a
200-choice bound on raw lists and selectors, search across every tensor,
editing a target outside the initial visible choices, and retention of the
current target when a search has no matches. The expert desktop/mobile images
remain byte-identical to the compact-preview captures before this change.

The [first local browser attempt](evidence/v0.9.0-local-browser-attempt01.json)
retains its failure. The new test harness added one extra blank evaluation row,
so the actual backend correctly rejected the comparison. The harness was
corrected to populate the existing first row before adding the second. A
subsequent pass found the numerical preview unnecessarily long; its Apply
button was moved above the detailed samples and exact sample rows were made
scrollable. The recorded final local pass includes that compact preview.

Overlapping local and hosted checks are not counted as independent experiments.

## Interpretation

Catalog tests validate exact native split layouts for Mixtral, Qwen2-MoE,
Qwen3-MoE and Qwen3-Next. Only the first three have the existing bounded native
MoE inference/edit fixtures. Qwen3-Next catalog coverage establishes storage
navigation, not hybrid-model execution or pretrained quality.

The untrained browser fixture deliberately provides deterministic structures
and real model operations without pretending its outputs demonstrate language
ability. An actual comparison can complete even if its answers are poor or
unchanged. Negative observations are retained.

Rendered checks are bounded Chromium verification, not a screen-reader audit,
physical-device certification or all-browser guarantee. Catalog navigation
does not assign semantic labels, and numerical scaling does not measure an
expert's overall contribution.

Historical v0.8 source and results are preserved in an immutable source archive.
The v0.8 protocol verifies its historical bytes; v0.9 requires a fresh complete
source inventory. This keeps prior evidence verifiable without falsely
relabelling it as the new implementation.
