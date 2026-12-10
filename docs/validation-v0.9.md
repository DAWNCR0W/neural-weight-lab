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

<!-- nwl-v09-hosted-reference-48478663439:start -->
## Observed hosted execution

[Hosted run 48478663439](https://github.com/DAWNCR0W/neural-weight-lab/actions/runs/48478663439) completed all three source-frozen model jobs.
The [hosted reference results](v0.9-runtime-reference.md#observed-hosted-reference)
retain the actual paired counts, scores, unchanged answers and source identities.
Publication does not run model inference or convert repeated fixtures into an
independent model-quality study.

The [hosted Chromium report](evidence/v0.9.0-browser-report.json) passed
**13 functional groups and 20 route/viewport checks**
in Chrome 158.0.8127.88 with Playwright 1.65.3
in 30.772 seconds. All 11 original screenshot
SHA-256 values match the retained report. The
[browser artifact identity](evidence/v0.9.0-browser-artifact.json) binds the original
ZIP, report digest, reference run and source commit.

The rendered expert checks cover actual layer/expert selection, preview scope,
the exact applied window, an untouched neighboring expert, comparison, Undo and
single-cell editing on the untrained native fixture. These remain bounded
Chromium checks rather than pretrained quality or all-device certification.

### Disclosed source transport recovery

The original actions/upload-artifact@v4 upload omitted the nested .github directory because include-hidden-files was not enabled. Exactly one declared source file is absent from each original model ZIP. Its exact UTF-8 bytes were recovered from the frozen source commit, checked against all three pre-forward plans and the current 45-file source inventory, and retained separately. Original ZIP bytes were not changed.

The [recovery supplement](evidence/v0.9.0-runtime-source-recovery.json) and
[original artifact manifest](evidence/v0.9.0-workflow-artifacts.json) make this
distinction explicit. All 45 model execution sources remain byte-identical.
Publication helpers, archival checks and documentation add no new inference
observations and do not relabel earlier local or historical runs.
<!-- nwl-v09-hosted-reference-48478663439:end -->

## First PR Windows check and deterministic fixture correction

The [first PR verification run](https://github.com/DAWNCR0W/neural-weight-lab/actions/runs/48482174929)
passed Ubuntu, framework alignment, evaluation-adapter and Chromium gates.
Windows recorded **1 failure, 1,268 passes and 19 skips**: the configuration-change
test expected an unavailable catalog with the configuration_changed issue, but
received an ambiguous catalog. That failed execution remains in the PR history.

The authored fixture immediately rewrote hidden_size from 4 to 8 with the same
JSON byte length. The runtime's existing configuration guard compares filesystem
signatures: device, inode, size, modification time and creation/change time.
[Python 3.11 documents](https://docs.python.org/3.11/library/os.html#os.stat_result)
that Windows creation time does not identify content rewrites, and nanosecond
timestamp fields do not guarantee nanosecond filesystem precision. The Windows
log did not record the before/after signatures; a timing collision is inferred
from the accepted signature and later conflicting-shape path, not directly
measured by that log.

The corrected fixture explicitly advances modification time by two seconds and
asserts that the signature changed before requiring the original unavailable
status and configuration_changed issue. A separate regression performs a real
same-length content rewrite while making the catalog observe the original
signature. It requires ambiguous status, the shape_mismatch issue, an empty
layer list, no layout or selected layer, and no edit or model allocation.

These tests preserve the strict changed-signature gate and separately cover the
closed response to conflicting content when signature changes are unobservable.
They leave production detection unchanged and do not establish detection of
arbitrary content changes that preserve the complete filesystem signature.
All 45 frozen model execution sources remain unchanged; this correction changes
only the test and this validation note. Updated CI results remain separately
observable in the PR checks.

## Review corrections before the final source freeze

The initial hosted reference and local reports above remain observations of their
own source state. The subsequent review found and reproduced two UI defects:
choosing another cell reset a negative window percentage, and refreshing after
a same-checkpoint session replacement could attach the prior Apply confirmation
to the replacement session. The corrected UI preserves window settings, refreshes
coordinate-specific values, binds confirmation to the original session, and sends
session/revision guards with Undo and Redo. New real-response DOM tests cover both
races and verify that rejected stale mutations leave the patch unchanged.

Backend review also strengthens explicit-operand validation, tokenizer inspection
status changes, metadata checks surrounding proposal planning/commit, and the
acknowledgment of a committed operation if a later state read fails. Unsupported
configuration nesting and changes during catalog construction return no targets.
Single-dataset and integration failures retain available observations and completed
baselines as incomplete evidence, including through supported job/CLI callers.

The final current-source reference uses attempt02 and remains separate from the
[retained first hosted source](evidence/v0.9.0-attempt01-source-archive.json). The
[local provenance note](local-v0.9-observations.md) distinguishes reported local
results from independently reconstructable hosted source freezes. Browser ZIPs
are temporary Actions artifacts; the durable model-reference asset does not
include all eleven browser screenshots.

<!-- nwl-v09-hosted-reference-48487566748:start -->
## Observed hosted review-corrected execution

[Attempt02 run 48487566748](https://github.com/DAWNCR0W/neural-weight-lab/actions/runs/48487566748) passed all three source-frozen model jobs and the browser job.
All 45 source files are present and verified in each current original model ZIP.
The [current reference](v0.9-runtime-reference.md#observed-hosted-reference) retains actual paired scores
and unchanged/negative outcomes separately from attempt01.

The [current browser report](evidence/v0.9.0-browser-report.json) passed **13 functional groups**
and **20 route/viewport checks** in 27.628 seconds
using Chrome 158.0.8127.88 and Playwright 1.65.3.
All 11 original screenshot hashes were verified. This is bounded Chromium
verification with an untrained native MoE fixture, not pretrained quality or all-device certification.
The browser ZIP has finite Actions retention and is excluded from the durable model evidence ZIP.
<!-- nwl-v09-hosted-reference-48487566748:end -->
