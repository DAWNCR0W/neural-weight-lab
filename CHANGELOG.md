# Changelog

## 0.11.0.dev0 — Unreleased

- Fix Apple GPU failures in Weight Studio, influence probes, exact replay and
  semantic validation. Show device or precision differences before replay and
  when comparing the new result with the saved trial. Compare the five
  examples on another device without relaxing the CPU verification criteria.

- Compare up to eight values at the same coordinate through MCP in one
  request. Reuse the fresh baseline and any identical stored values. Return
  one reviewed preview per request value, in order, even after rounding.

- Verify all four GitHub assets after publication. Check the tag, commit,
  sizes and digests against the tested build and recheck the downloaded
  checksum manifest. Include the verification commands in the source archive.

- Reopen a downloaded trial or a measured example, review the inputs and
  compare fresh measurements with the recorded predictions. New downloads
  omit transient session, trace and edit-preview identifiers.
- Verify the five recorded examples offline with a local Qwen2.5-1.5B
  checkpoint. Check the three recorded file hashes before and after replay.

- Synchronize up to 4,096 edited values directly after one transaction,
  undo or redo on verified independent parameters. Keep full streamed checks
  for stale, shared, strided or externally changed tensors.
- Compare up to eight custom values in Weight Studio. Reuse one fresh
  baseline, collapse identical stored values and stream the measurements.
  Show probability shifts on comparison prompts even if the winner stays
  the same. Preserve token-ID order when ranking tied vocabulary scores.

- Run the research, evaluation and independent alignment adapters on
  Transformers 5.27.1. Reinstall these extras with Python 3.11 or later.
- Expand the offline CPU checks to 90 decoder configurations including
  Qwen3.5, Qwen4 and Gemma 4 text models. Keep legacy GPT-2 masks and
  OpenLlama checkpoints verifiable.
- Preserve generic tokenizer rules, frozen chat token IDs and native GGUF
  conversion. Keep split expert weights individually editable after loading
  packed runtime parameters. Check gradients against a separate model.

## 0.10.0 — 2026-12-14

- Publish five measured examples with the release and verify their checksums
  alongside the wheel and source distribution. Keep archived research runs
  tied to their original versions.
- Update the optional alignment environment to PyArrow 23.0.1.

- Keep the language of a shared link across navigation and reload. Show the
  active language in the globe menu and localize new Studio examples.
- Follow the five README walkthroughs with dedicated recordings and local
  Qwen2.5-1.5B measurements for each language.

- Jump to a tool, tensor or exact coordinate with Quick search. Use browser
  Back and Forward to move between tools in the same session.
- Show the largest change on other prompts next to the edit decision, retry
  a failed measurement in place and review or undo a single applied value.
- Simplify model setup, conversion, expert selection, research forms, saved
  results and export. Improve narrow layouts and keyboard navigation.

- Use the offline workbench and README in English, Korean, Japanese,
  Simplified Chinese or Spanish. Switch language in place, keep the choice
  on this browser, and request AI explanations in the selected language.
  Experiment text, stored measurements and checkpoint data stay unchanged.

- Open a measured trial from the first screen. Put the scalar, probability
  change and Apply control together. Group advanced experiments separately.
- Search Hugging Face, review pinned files, download and restore managed
  checkpoints. Convert supported GGUF, GPTQ, AWQ, MLX, FP8, compressed-tensors
  and bitsandbytes layouts to separate editable SafeTensors copies.
- Expand CPU execution checks to 70 text model families. Disable automatic
  adapter resolution, and reject packed integer weights at execution preflight.
- Add a loopback workbench bridge for MCP hosts and a matching agent skill.
  Optionally draft inputs and interpret results with a reviewed AI request.
- Document real checkpoint experiments, include a demo recording and link the
  implementation to relevant research and conversion specifications.


- Add English and Korean Weight studio views. Inspect a token or coordinate,
  compare multiple single-weight replacements, measure spillover across
  prompts, generate paired continuations and apply or undo one verified edit.
  Enable handoff from Weights, both Atlas modes and current Influence results.

- Add exact single-weight intervention scans to the workbench and CLI.
  Measure each executable scalar with finite formulas or model replay,
  pair results with full forwards and search partial coverage. Resume
  saved ranges or merge disjoint worker results across machines.

- Add hybrid analytical output scoring, opt-in blockwise curvature estimates
  and per-scan execution and storage precision. Search all stored coordinates
  across target and control behaviors, then measure selected weights, pairs
  or a stratified sample. Reopen saved change curves and find disagreements
  from the workbench and Atlas CLI.

- Add Weight atlas with full-coordinate scans, local behavior and embedding
  search, layer maps, structural profiles and matched direct measurements.
  Resume interrupted scans, split examples across workers or export score
  ranges as NumPy arrays with the atlas CLI.
- Find and inspect influential weights with projection screening, group-specific
  effects, exact sparse probes, paired interventions and searchable saved reports.
- Start directly on a local checkpoint with `serve --open-model`. Opt into
  native precision for uniform floating-point checkpoints. Trace wider MLP
  projections within the activation and dictionary element budgets.
- Add the `influence` CLI, example plans and a streaming coordinate-sweep script.

- Start shows the active weight window, editing status and execution readiness.
  Switch themes or jump directly to model selection.
- Inspect weights before editing. Navigate by exact tensor indices and use the
  keyboard across matrix windows. Preview patch imports before applying them.
- Filter paired comparisons, inspect regressions, restore measured proposal
  inputs and retry job status checks without losing the current draft.
- Search experiment summaries and fetch a single full report on demand.
  Guard browser edits, model switches, patch requests and exports against stale tabs.
- Keep v0.9 observations bound to the archived release sources. Verify development
  builds separately and run the fixed model protocol with a development identity.


## 0.9.0 — 2026-12-10

Make manual MoE editing accessible through an explicit expert selector and a
reviewed numerical change, while keeping the scope of each change visible.

- Layer/expert/component navigation for exact split layouts in Mixtral,
  Qwen2-MoE, Qwen3-MoE and Qwen3-Next; shared experts are separate and large
  catalogs load one layer at a time.
- Storage-rounded, session/revision-bound previews for one coordinate or the
  displayed window; separate Apply, atomic Undo and direct answer comparison.
- A compact main workflow, collapsed tensor internals and mobile controls before
  the matrix. Expert targets survive navigation to Guided edit.
- Honest dense/unsupported/empty-checkpoint states and stale-request recovery.
- Actual native MoE browser interaction, exact edit-isolation checks, and fresh
  current-source public-model integration records. Qwen3-Next catalog coverage
  remains distinct from inference, and historical negative results are retained.

See [release notes](docs/releases/v0.9.0.md),
[expert workflow](docs/expert-workbench.md),
[validation](docs/validation-v0.9.md) and
[reference protocol](docs/v0.9-runtime-reference.md).

## 0.8.0 — 2026-12-10

Fix actual tokenizer provenance and numerical-editor state defects, validate
three native MoE families, and expose termination-aware generated-answer evidence.

- Local declared tokenizer binding, metadata/content mutation detection and
  portable byte-preserving export/reload; external overrides fail before loading.
- Mixtral, Qwen2-MoE and Qwen3-MoE integration, including routed/unrouted experts,
  nonzero sensitivity, effective sparse edits, undo and source restoration.
- Exact original/edited answer disclosures and additive stopping diagnostics for
  one dataset and fixed suites. Existing scoring, fingerprints and statistics
  remain unchanged, with unknown legacy reasons kept explicit.
- Context-bound numerical editor drafts and precise keyboard/cursor restoration.
- Successful-read-only tensor/window navigation and explicit clearing of stale
  numerical views after a failed post-edit refresh.
- Real Chromium common-flow and responsive checks as an additional release gate.
- Current-source public-model engineering records with fixed inputs and edits;
  previous benchmark observations retain their original source provenance.

See [release notes](docs/releases/v0.8.0.md),
[validation](docs/validation-v0.8.md),
[reference protocol](docs/v0.8-runtime-reference.md) and
[research decisions](docs/v0.8-research-sources.md).

## 0.7.0 — 2026-12-09

Compare explicitly related inputs as complete cases across fixed tasks. Keep the
existing Compare effects workflow and independent-task default, while exposing
the grouping and uncertainty assumptions needed to interpret related answers.

### Added

- An explicit `nwl-evaluation-suite-v2` schema with authored stable example IDs,
  complete task-to-example case membership, canonical ordering and a sampling
  fingerprint. Version 1 parsing, fingerprints and independent-task statistics
  remain unchanged.
- Joint paired-case bootstrap intervals for the equal-task mean, separate case
  and answer-pair counts, all-correct cases, within-case regressions, normalized
  completion changes and worst-case changes. Correctness consistency includes
  all-wrong cases and is not a truth or semantic-equivalence measure.
- A collapsed **Related inputs** section in **Compare effects → Task suite**.
  Links are explicit, additions remain unassigned, removals name the affected
  links, and edits/imports/reordering preserve membership. Setup downloads and
  collapsed case outcomes use the existing page and result workflow.
- A predeclared reference protocol for reusing a fixed prior editing policy on
  new BoolQ cases under two authored instruction variants, with source and
  policy provenance, known-overlap exclusions and no new fitting or selection.
- Lossless bounded linked-evidence publication, with exact source, prior-policy,
  shared-freeze, per-case outcome and restoration checks. Missing or incomplete
  workers cannot produce a completed record.
- A separate release evidence archive preserving the three original hosted
  ZIPs, attribution and exact digests beyond Actions' 30-day artifact retention.
  Model weights and caches remain excluded; repository evidence is redacted.

### Fixed

- Retain v2 sampling metadata and available completed evidence through failed or
  cancelled API jobs, CLI output, history and bounded report fallback, without
  producing an aggregate from an unfinished suite.
- Reject ambiguous or duplicate JSON membership keys before structured edits
  can collapse them. Preserve imported rows without IDs until the user authors
  the IDs explicitly; never bind cases through inferred row-position IDs.
- Display case and answer counts as integers, distinct from decimal metrics.

### Verification and measured scope

**978 Python tests pass with no skips in 81.92 seconds**, including actual
optional TransformerLens and evaluation-harness execution and **6 dedicated
API/CLI integration tests**. **50 named real-backend DOM check groups pass with
zero JavaScript errors**,
including the previous 46 groups and four linked-case workflow groups. They
exercise real validation/comparison, metadata preservation, saved evidence and
exact downloads. The API/CLI checks cover complete, failed and cancelled
comparisons. These checks do not establish visual-browser, mobile or
screen-reader behavior, or pretrained model quality.

The completed source-bound linked study retains a negative SmolLM2 result:
**15/40 to 14/40** strict complete-answer matches, a **-2.5 percentage-point**
change with a 95% joint-case interval of **[-7.5, 0]**. Its only changed answer
adds explanation and reaches the eight-token limit. Qwen2.5 remains **25/40**
with all 40 complete strings identical and a degenerate **[0, 0]** interval.
Both models restore their loaded state, workspace/history and measured RNG
scopes. Their prior sparse policies are reused exactly, without refitting or
selecting a favorable wording.

The 20 cases supply 40 answers per condition, not 40 independent source cases.
The eight-part record retains all measured outcomes and the original provenance.
These authored instruction variants do not establish validated paraphrases,
entity-level knowledge portability, general capability gains or universal
preservation. Neither model shows an accuracy gain in this study.

See [release notes](docs/releases/v0.7.0.md), [validation](docs/validation-v0.7.md),
[linked-case evaluation](docs/linked-evaluation.md), [reference protocol](docs/linked-reference-validation.md),
and [research decisions](docs/v0.7-research-sources.md).

## 0.6.0 — 2026-12-09

Compare actual generated answers across fixed tasks with explicit native chat
inputs and preserved evidence. Keep the common web workflow under Compare
effects, with structured tasks and collapsed format settings.

### Added

- Frozen suites with up to eight tasks, 256 selected and 1,024 declared examples;
  all-row preflight, cross-task input/token collision checks, source/current
  overlay comparisons, equal-task normalized exact match and stratified paired
  question uncertainty. Incomplete suites retain completed tasks without an
  aggregate, automatic winner or application.
- Explicit raw/chat formats, native system/named-template/thinking controls,
  rendered-string/native-token parity, known stochastic-tokenizer rejection,
  complete input manifests and named-template source/export integrity.
- API validation/jobs/progress, `validate-suite`, `evaluate-suite`, formatting
  flags for `evaluate`, and portable runtime flags on research commands.
- Predeclared ARC/BoolQ generated-answer study with two models, a campaign and
  two fixed controls; archived executed sources, prior-data exclusion, retained
  failure artifacts and publication hashes that preserve original schemes.
- Completed, separately identified hosted recovery-attempt03, with exact
  shared/worker provenance and a bounded 14-part numerical evidence bundle.
  Preserve the unavailable original record's identity, the intact historical
  integration record and the incomplete local attempt02 evidence.
- A separate release evidence ZIP retaining all six original hosted artifact
  ZIPs, source attribution and digests beyond Actions' 30-day artifact retention.
  Model weights and caches are excluded; package numerical evidence is redacted.

### Fixed

- Raw-evidence packaging accepts exact LF or Windows CRLF version markers
  while preserving original checksum bytes and rejecting other marker forms.
- Generated-answer evaluation honors native generation-config EOS lists and
  records the effective IDs; suite checks reject changed decoding/tokenizer
  state before recorded inputs can diverge from execution.
- Compact evidence accounting reserves annotation space across job boundaries.
  Journals use a shared 16 MiB complete-record writer/reader limit, avoiding
  successful writes that disappear from Saved results. Completed measurements
  survive journal/output failure; legacy records and snapshots remain readable.
- Editing an accepted-answer alias updates the scored target when appropriate.
  Structured suite edits preserve dataset wrappers, whitespace, aliases and
  focus. Stale validation responses do not validate changed data.
- The DOM harness handles only bounded, exact, read-only metadata lock conflicts
  and requires successful resolution in the same session; unexpected failures
  and mutation conflicts still fail verification.
- Windows named-template identity checks use fresh non-following path metadata
  while retaining descriptor identity, regular-file and mutation checks.
- Evidence reconstruction and distribution verification reject missing,
  altered or unsafe parts and preserve the exact completed and failed attempts.

### Verification

773 local Python tests passed with no skips, plus 46 real-backend DOM groups
with zero JavaScript errors. Hosted run `48209898104` completes current-source
GPT-2, SmolLM2 and Qwen2.5 integration: all eight recorded checks pass for each
model, including actual generation, sensitivity, edit/undo and restoration.
The separate completed recovery-attempt03 generated-answer study retains
strict-format failures, small regressions, controls and uncertainty; a local
likelihood gain is not treated as general capability improvement.

The accepted policy's strict generated-answer result is **1/32 to 0/32** for
SmolLM2 (one answer-format/termination regression; equal-task change -3.125
percentage points, 95% interval [-12.5, 0]) and **11/32 unchanged** for Qwen2.5
(identical completions, degenerate [0, 0] interval). Higher target likelihood is
not presented as a generated-answer accuracy gain. The original attempt01
reported outcomes remain historical, and the failed local attempt02 remains
incomplete. No recovery attempts are pooled as independent observations.

See [release notes](docs/releases/v0.6.0.md), [software validation](docs/validation-v0.6.md),
[public generated-answer evidence](docs/generation-suite-reference-validation.md),
[recovery and artifact verification](docs/v0.6-recovery.md), and
[research decisions](docs/v0.6-research-sources.md).

## 0.5.0 — 2026-12-08

Make the common web workflows easier to use, distinguish model eligibility from actual execution, and validate the complete edit/undo path across more native architectures and three public pretrained checkpoints.

### Added

- Four primary workflows: Start, Weights, Compare effects, and Guided edit. Structured example rows cover common generation, multiple-choice, target, preservation and holdout inputs; JSON and advanced research protocols remain available through disclosures.
- Metadata-only model previews and a versioned compatibility report, with actionable blockers, operation-specific availability, precision/context/resource details and a separate revision-bound execution check.
- An explicit queued exact-load/finite-forward check, `GET /api/compatibility`, `POST /api/models/check`, and `nwl check-model PATH [--load]`. Portable runtime device, parameter-limit and known-buffer-budget options are exposed on `serve` and `check-model`.
- Native architecture regression fixtures for GPT-2, Llama, Qwen2, Qwen3 dense, Gemma2, OPT, GPT-NeoX and Phi-3, including actual score parity, gradients, sparse edits, undo and source preservation. These are small engineering fixtures, not pretrained quality benchmarks.
- A frozen public reference driver, exact model/file/implementation identities, retained failed attempt, three-model integration evidence, and a predeclared Qwen/ARC policy-versus-control study.

### Fixed

- Synchronize checkpoint values in owned chunks of at most 1,048,576 elements, including overlays, BF16 conversion, strided destinations, tied aliases and legacy causal masks. This fixes Qwen's 136,134,656-element embedding without raising the full-tensor materialization cap. Complete Hugging Face model allocation is still required.
- Restore temporary gradient flags without replacing existing gradient buffers; preserve RNG across lazy model loading and explicit verification; discard partially synchronized runtimes after errors or cancellation while retaining the workspace overlay.
- Handle native configurations saved with `return_dict=False`, multiple generation EOS IDs, native context limits and tokenizer metadata identities. Ordinary CLI verification failures produce bounded JSON diagnostics and nonzero status.
- Retain completed job evidence before refreshing lock-protected metadata; defer refreshes behind queued work. Ignore stale model-preview responses, preserve unsaved edits during model selection, and permit bounded relative-path opening beyond the discovery list.
- Prevent old proposals from being applied as if they matched changed form settings. Saved proposals without a local submission signature require actual journal inputs and explicit review. Oversized gradient tensors remain browsable but cannot silently become guided-edit selections.
- Preserve significant whitespace, case, accepted-answer lists, correct-option identities, dataset wrappers and metadata in structured editors. Keep persistent errors, disclosure/focus state and one keyboard tab stop for the tensor matrix.

### Measured scope

Pinned GPT-2, SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct all pass actual execution, generation, nonzero sensitivity, edit propagation, undo and source/restoration checks. An arbitrary requested +0.02 norm-coordinate edit lowers the declared two-example mean target score for all three; effective changes differ with source dtype rounding. The initial Qwen load failure and the less compliant SmolLM2 chat completion are retained.

The fixed Qwen/ARC study accepts one of two steps, changing one BF16 coordinate with an effective L2 norm of 0.01348876953125. Baseline, policy and the exactly norm-matched opposite-sign control all score **23/32 (71.875%)** under primary summed likelihood, with no answer flips. The zero accuracy-change interval is degenerate on this sample, not a population guarantee. The policy's mean gold-margin change is +0.00012232 with a 95% interval of [-0.00129878, +0.00154313]; the worst question regresses by 0.00844955. Small preservation-score losses remain visible. This is a retained neutral result.

Local verification completed with **488 Python tests, no skips**, including actual TransformerLens and evaluation-harness execution, plus **38 real-backend DOM check groups with zero JavaScript errors**. Browser rendering was unavailable, so these checks do not establish CSS/mobile rendering or full accessibility compliance. CPU observations do not establish GPU/MPS, quantized, custom-code or every-checkpoint support.

See [v0.5 validation](docs/validation-v0.5.md), [public measurements](docs/multimodel-reference-validation.md), [model compatibility](docs/model-compatibility.md), [UI workflows](docs/ui-workflows.md), and [release notes](docs/releases/v0.5.0.md). Exact meanings for all weights, arbitrary-edit perfect prediction and improvement without loss of every other ability remain unresolved.

## 0.4.0 — 2026-12-08

Added fixed-condition replication, controlled semantic hypotheses and actual independent framework comparisons, with API/CLI/UI integration and reproducible public-model evidence.

### Added

- Frozen replication plans with up to 12 campaign cells, a common initial-current baseline, all proposals before shared test scores, rejected-baseline weighting, equal-cell aggregation and paired question bootstrap. Failed/cancelled studies retain partial reports with no aggregate; no winner is selected or applied.
- Fixed SAE feature hypotheses with discovery-only threshold/injection calibration, balanced held-out confusion/counterexamples, label-permutation diagnostics, residual-preserving removal/addition, exact sham, matched random controls, target/preservation effects and re-encoded drift.
- Actual independent TransformerLens 2.16.1 execution beside bounded CPU float32 HF GPT-2: explicit BOS/token identity, raw/centered residuals, complete log probabilities, fixed interventions, no-op checks, cloned source storage and source/tokenizer/config/RNG preservation.
- Optional pinned `alignment` dependency extra and a separate full-suite CI gate, alongside Ubuntu/Windows core and actual harness checks.
- Replication, semantic-hypothesis and framework screens, plus `validate-replication`, `replicate`, `validate-semantics` and `verify-framework` commands.
- Three public reference drivers, exact implementation/input identities, authored examples and packaged aggregate evidence. Historical v0.3 measurements remain versioned historical records.

### Fixed

- A bounded physical pending queue releases cancelled queued closures immediately, including retention/worker races.
- Incomplete replication is journaled when possible and remains visible in failed/cancelled jobs with `aggregate=null`.
- Completed measurement evidence survives journal/report persistence failure with an explicit unconfirmed status. A late cancellation does not erase a completed observation.
- Audit-reuse history includes returned campaign cells inside replication records. Semantic history reports current discovery/holdout reuse of previously evaluated semantic holdouts; token comparisons require compatible recorded metadata and schemes.
- Source-weight conversion clones actual upstream views before in-place reference processing. Optional-import RNG effects are included in the preservation boundary.

### Measured scope

Six fixed SmolLM2 editing conditions on 64 newly selected ARC-Easy questions produced a mean summed-accuracy change of **+0.520833 percentage points**, from a shared 34/64 baseline. Only one unique question supports the gain: two cells reach 35/64; four remain unchanged. The shared-question 95% percentile interval **[0, +1.5625] percentage points** includes zero. Other normalizations remain unchanged and small preservation/target regressions are retained.

The public GPT-2 raw framework comparison narrowly exceeds its frozen full-vocabulary error tolerance and remains failed; the centered profile passes. Actual SAE coordinate comparisons demonstrate why near-equal model outputs and matching tensor shapes do not identify original training preprocessing. The authored semantic study selected feature 65 only on discovery data; it was inactive on all 16 held-out examples, giving balanced accuracy 0.5, eight false negatives and zero intervention effects. The negative result is retained without retuning or promoting the label to a validated meaning.

See [v0.4 validation](docs/validation-v0.4.md), [release notes](docs/releases/v0.4.0.md), and the [updated roadmap](docs/research-roadmap.md). These bounded results do not establish general capability improvement, every weight's exact meaning, or preservation of all other abilities.

## 0.3.0 — 2026-12-08

Connected pinned public evaluation data, cumulative-edit interference measurements, and explicit external SAE conversion. Reproducible neutral and negative results on real models are published as well.

### Added

- Conditional multiple-choice evaluation: summed/character/token-normalized candidate loglikelihood, accuracy, gold margin, wins/losses, worst changes, paired bootstrap, and source-versus-current cumulative-overlay comparisons.
- ARC-Easy/Challenge importer for an official revision: label mapping, SHA-based deterministic subsets, actual source-file hashes, and provenance/license/preprocessing records. JSON and optional Parquet input.
- Frozen editing campaigns of at most 8 steps: per-step gates, previous-target matrices, loss since acquisition, cumulative preservation, one final-candidate audit, and atomic proposal application.
- Explicit SAELens standard/ReLU F32 conversion: input-centering/bias formulas, SafeTensors shape/dtype/finiteness checks, original config/file hashes, actual activation-width checks, and model/revision binding.
- Represent unknown external SAE training overlap as `null` and measure reconstruction, behavioral replacement, and residual-preserving feature interventions separately.
- Multiple-choice, cumulative-editing, and external-SAE screens in the English research UI, with 7 file-based CLI commands and input validators.
- Pinned SmolLM2/ARC and GPT-2/public-SAE reproduction scripts, aggregate JSON, and documentation of cost, source restoration, and protocol limits.
- Include new examples, measured evidence, and reproduction code in distributions; verify wheel/sdist code, metadata, and required reproduction files.

### Fixed

- Preserve meaningful capitalization in scientific choices: do not merge `Rr`/`rr` or `mW`/`MW`; reject exact-string duplicates and actual token aliases.
- Map official GPT-2 base-model names to the execution model unambiguously. Verify exact architectural parity of legacy F32 causal masks and reject edited derived masks.
- Require intervention names to be stored in the actual checkpoint, preventing execution-object aliases from bypassing resource checks and dtype contracts.
- Do not report journal/report failure after SAE storage as an artifact-save failure. Retain the saved artifact ID/path and unconfirmed-record status, and display them in the UI.
- Prevent SAE-list refresh failures from hiding results/downloads of already completed jobs.
- Distinguish declared-only audit overlap from overlap with actually evaluated audits. Compare token hashes only under compatible model/tokenizer metadata, and report text overlap separately.
- Restrict reproduction caches to exact file allowlists; reject source symlinks, additional checkpoint indexes/shards, and result paths inside input directories. Check implementation hashes before and after measurement.

### Measured scope

On the fixed 64-question ARC sample, the accepted edit of 4 BF16 coordinates left summed-score accuracy at **32/64 → 32/64**; character/token-normalized accuracies were also unchanged. The first of two steps was rejected by its holdout, and only the second was accepted. Some log-probability decreases were recorded as well.

With public GPT-2 and a 24,576-feature SAE, the maximum error against an independent source-formula implementation was approximately **1.19e-7**. Prespecified feature 0 was inactive on all four inputs, so its removal effect was also zero. Equivalence to the original TransformerLens hook/BOS/preprocessing and external training overlap were not established.

These results do not establish improved general intelligence, preservation of every ability, or decoding of every weight's meaning. The [v0.3 validation record](docs/validation-v0.3.md) and both public-model measurement documents state execution conditions and remaining limits.

## 0.2.0 — 2026-12-07

A research expansion connecting actual evaluation with causal experiments. The v0.1 file editor and APIs remain available.

### Added

- Explicit edit/validation/holdout JSON/JSONL splits, duplicate prompt/ID checks, and dataset fingerprints.
- Source-checkpoint versus cumulative-edit comparisons of greedy exact match, normalized match, token F1, and target log probability.
- Per-example/group changes, regression counts, worst changes, seeded paired bootstrap intervals, and training-overlap warnings.
- Optional actual `lm-eval` adapter: likelihood, rolling likelihood, and greedy generation, with cache/revision isolation.
- Prompt-only activation patching, explicit token mappings, and handling of undefined recovery ratios.
- Discovery/holdout contrastive profiles and actual per-feature removal experiments.
- Small ReLU SAE training, separate reconstruction/behavior measurements, validated artifact loading, and residual-preserving feature interventions.
- Forward-only directional differences and curvature for at most 4,096 coordinates; omit predictions when dtype rounding invalidates the direction.
- Guarded editing with a trust radius, backtracking, per-example/group preservation limits, and one holdout check after candidate selection.
- Exact rational box bounds restricted to the built-in demo's fixed activation and final affine layer.
- Resource planning, optional memory budgets, and recovery from failed model loading/synchronization.
- Sequential job queue, progress state, cooperative cancellation, and a new English research interface.
- `nwl validate-dataset` and `nwl evaluate` CLI commands, with reports containing exact patches.
- Linux/Windows CI, separate optional harness CI, and wheel/sdist build artifacts.
- Automatically publish distribution files/checksums verified in the same CI run to a GitHub release after main validation.

### Fixed

- Reject model changes promptly during long jobs and prevent read requests from occupying the worker.
- Expose job status/cancellation and a minimal session endpoint independently of the model lock, allowing cancellation after a page refresh.
- Allow experiment records to be read/exported while the model is computing.
- Derive the job list and busy flag from the same snapshot to prevent polling from stopping just before completion.
- Share a UI action guard for proposal application and metadata reads to prevent duplicate-click conflicts.
- Block application of rejected proposals and record proposal application as an experiment. If recording fails after the edit, explicitly return the committed revision and a warning.
- Add bounded retries for temporary status-read failures and list the most recent SAE artifacts first.
- Check SAE/contrastive-profile duplicates and holdout contamination using actual prompt token IDs. SAE manifest v2 requires token fingerprints.
- Project only selected gradients on CPU in float64, and prevent mean overflow, NaN, or Infinity evidence from approving an edit.
- Support canonical dataset reparsing, align CLI/UI 2 MiB limits, and record input error messages plus HF tokenizer/runtime versions.
- Reject symbolic links in internal workspace paths.
- Display training overlap, unverified semantics, and conditional-proof scope for SAE and evaluation results.

### Scope

Improvements on measured samples, SAE reconstruction, local derivatives, and conditional affine-circuit proofs are different results. This release does not claim automatic semantic decoding, general neural-network formal verification, perfect prediction of arbitrary edits, or improvement without harming any ability. GGUF/packed quantization, general external-SAE conversion, isolated execution of generated code, and measured GPU/large-model performance require separate validation.

## 0.1.0 — 2026-12-07

- SafeTensors inspection, reversible editing, source verification, patches, and export.
- Actual sensitivity, evaluation, candidate search, ablation, SVD, activations, and constrained-direction proposals.
- Local demo and Transformers causal-LM execution, with exact per-experiment snapshots.
- Initial public implementation. No separate GitHub release tag was created for this version.
