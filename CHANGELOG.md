# Changelog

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
