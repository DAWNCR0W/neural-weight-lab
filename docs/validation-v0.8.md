# v0.8 validation record

This release separates implementation correctness, rendered UI behavior and
model capability. The new work addresses observed tokenizer provenance and
editor-state defects, validates three native MoE families, and makes generation
termination evidence visible without changing historical scoring.

## Acceptance gates

- Full offline Python suite with actual optional TransformerLens and evaluation
  harness execution; no downloaded model is required by these tests.
- Ubuntu and Windows core CI, separately pinned framework execution and actual
  harness integration. Distribution checks compare all shipped bytes with the
  checkout and reject incomplete or stale reference records.
- Real-backend DOM interactions plus a separate rendered Chromium workflow.
  Chromium checks native keyboard/form submission, actual edit/undo, generated
  answer diagnostics and four routes at 1440, 768, 390 and 320 CSS pixels.
- Three pinned public checkpoints under the
  [declared current-source reference](v0.8-runtime-reference.md). Engineering
  observations retain negative and unchanged effects; no gain is required.
- Whole-project Ruff, the repository English-language guard and whitespace.

## Observed executions

The full local suite on the frozen implementation passed **1,058 tests**, with
no skips, in 73.50 seconds. This includes actual optional TransformerLens and
evaluation-harness execution. The real-backend DOM runner passed **57 groups**;
the separate generated-answer renderer checks also passed. Release-archive
regressions added after the freeze are checked separately; these counts are not
pooled with repetitions in other environments.

[Hosted reference run 48456171628](https://github.com/DAWNCR0W/neural-weight-lab/actions/runs/48456171628)
completed successfully on attempt 1 at implementation commit
`639b3248e1b767c8a482c2a69c712bd54fd4686a`. Each model worker froze 39
implementation/protocol files before its first forward. The independent verifier
checked every recorded source hash against the release checkout after download.

| Pinned public checkpoint | Native integration checks | Comparison, source and restoration checks | Worker execution time |
| --- | ---: | ---: | ---: |
| GPT-2 | 8 / 8 | 7 / 7 | 18.652 s |
| SmolLM2-135M-Instruct | 8 / 8 | 7 / 7 | 16.608 s |
| Qwen2.5-0.5B-Instruct | 8 / 8 | 7 / 7 | 49.863 s |

These durations describe the fixed engineering worker on its hosted CPU runner;
they are not serving-throughput or hardware-comparison benchmarks. Exact raw
records and the frozen protocol are linked in the
[reference report](v0.8-runtime-reference.md#observed-hosted-results).

### Rendered browser

The same hosted run passed **7 functional groups** and **16 route/viewport
checks** in Chrome 158.0.8127.107 with Playwright 1.65.3. Start, Weights, Compare
effects and Guided edit were checked at 1440, 768, 390 and 320 CSS pixels. The
runner observed no document-level horizontal overflow, JavaScript exceptions or
failed requests. Actual edits, undo, preserved drafts, keyboard focus, generated
answers and the original checkpoint hashes were checked through a running
application.

The [exact browser report](evidence/v0.8.0-browser-report.json) and
[observed artifact identity](evidence/v0.8.0-browser-artifact.json) are retained
in the repository and source distribution. The original eight screenshots are
in [artifact 16359381958](https://github.com/DAWNCR0W/neural-weight-lab/actions/runs/48456171628/artifacts/16359381958),
with 14-day Actions retention. Success notifications obscure parts of some
original captures, so they are bounded visual evidence. The browser runner now
dismisses those notifications through their visible controls and returns to the
page top before later screenshot capture; the original report is not rewritten.

The pull-request and main-branch workflows additionally gate the final checkout
on Ubuntu/Windows core tests, the separately pinned optional integrations,
rendered-browser execution, exact distribution contents and evidence archival.
Their status remains visible in GitHub Actions; historical counts above describe
the specific observed executions, not a sum across repeated CI jobs.

## Scope

Native architecture tests use actual small upstream models, not mocked forwards.
The expanded matrix covers GPT-2, Llama, Qwen2, Qwen3, Gemma2, OPT, GPT-NeoX,
Phi-3, Mixtral, Qwen2-MoE and Qwen3-MoE. Expert tests explicitly distinguish a
routed expert from an unrouted expert and check effective edits and restoration.
This does not establish quality or performance of pretrained MoE checkpoints.

Tokenizer checks reproduce the prior external-file override and verify local
binding, changed metadata/content detection, load failure, independent working
directories, export/reload identity and Windows binary-safe copying. Supported
declared assets must be direct regular local files, with bounded reads.

Generation diagnostics are additive. Raw, normalized and F1 metrics, dataset and
suite identities, task weighting and bootstrap statistics retain their existing
definitions. A golden v1 statistical payload guards that separation. Matching
strings at a length limit, observed stops, unknown legacy reasons and
score-up/answer-down observations remain separate.

DOM checks do not render CSS. Rendered Chromium checks are bounded browser
verification, not a screen-reader audit or all-browser/device certification.
The local container lacks a usable Chromium binary and the official download
returned HTTP 403; rendered verification therefore runs in GitHub's hosted
browser environment and retains its report and screenshots.

Historical [v0.7](validation-v0.7.md) and [v0.6](validation-v0.6.md) counts and
scientific results remain bound to their recorded source versions. Counts from
overlapping CI environments are not added together as independent experiments.
