# Changelog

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
