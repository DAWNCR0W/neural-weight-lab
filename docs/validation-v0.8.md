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

The release record below is completed from observed executions before merging.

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
