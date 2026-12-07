# Validation record — v0.2.0, 2026-12-07

This record describes executed checks and their limits. Passing integration tests establishes the tested behavior, not a model capability improvement.

## Local results before the final review corrections

| Check | Observed result |
|---|---|
| Python test suite with optional harness installed | **129 passed**, no failures |
| Ruff | All checks passed |
| UI DOM integration with actual FastAPI/PyTorch | **15 check groups passed**, no JavaScript page errors |
| Actual `lm-eval` evaluator integration | In-memory dataset, real `evaluator.evaluate`, expected accuracy 0.5 |
| Python distributions | `neural_weight_lab-0.2.0-py3-none-any.whl` and `neural_weight_lab-0.2.0.tar.gz` built |
| Public pretrained checkpoint | SmolLM2-135M-Instruct: generation, sparse direction, edited/original evaluation, patching, SAE succeeded |

The 129 Python tests comprise 24 tensor-engine, 20 original runtime, 10 original HTTP/integration, 22 evaluation/harness, 18 interpretability, 15 new runtime, 7 certificate, 4 job, 8 research API, and 1 CLI tests. The two optional harness tests skip when `lm-eval` is not installed. The default test suite uses actual files and executable local models without model or dataset downloads.

The separate [pretrained-model validation](real-model-validation.md) used a fixed official checkpoint revision with 134,515,008 parameters. It records the exact outputs, negative findings, source hash, CPU timings, and reproduction code. It is a bounded integration run, not a statistically meaningful task benchmark. In that run, higher target log-probability did not improve the supplied generation metrics, and the small SAE generalized poorly.

## Final review and release gate

The local execution environment became unavailable after the checks above. Subsequent review corrections and their added regressions are verified by GitHub Actions, not presented as a second local run. Ubuntu and Windows execute the core suite and validate built distributions; the separate Python 3.12 job executes the optional harness cases. Linux also reruns the real-backend DOM suite. The main-branch release job depends on all those checks succeeding.

The final review adds regression cases for token-identical prompt aliases (including BOS fallback), invalid SAE fingerprint schemes, finite-score overflow and invalid candidate/holdout evidence, CPU projection under simulated device float64 restrictions, canonical dataset size boundaries, CLI errors and provenance, cancellation after losing the cached session token, committed edits with journal failures, and newest-first artifact retention. UI assertions now wait for the exact submitted experiment ID and count duplicate apply/refresh requests.

The [workflow runs](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml) identify the actual final commit and pass/skip totals. Distribution preparation checks wheel/source membership against that checkout and writes SHA-256 checksums before upload. This does not constitute MPS hardware validation or full external-benchmark validation.

## Environment used for the local run

- Linux, Python 3.12.16; CPU PyTorch 2.15.0+cpu.
- Transformers 4.57.6; SafeTensors 0.8.0; NumPy 2.3.5.
- FastAPI 0.141.1; Pydantic 2.13.4; Uvicorn 0.52.1.
- pytest 9.2.0; Ruff 0.17.6; happy-dom 21.0.4.
- Optional `lm-eval` 0.4.13, `datasets` 3.6.0, `huggingface-hub` 0.36.2.

One dependency deprecation warning from AnyIO's pytest plugin was emitted by the local suite; it did not cause a failure.

## Checked invariants

### Files and runtime state

- Original SafeTensors bytes remain identical after edits, temporary interventions, failures and Undo.
- BF16/F16 rounding, F64 precision, noncontiguous sparse restoration, stale revisions and conflicting patches are handled explicitly.
- Shard paths, tensor bounds, request sizes and export paths are validated; exports remain readable by the official SafeTensors library.
- Partial checkpoints cannot silently execute neighboring models. Missing tensor mappings and unsafe multiply stored aliases are rejected.
- Failed model loading/synchronization leaves a recoverable runtime. CUDA resource accounting is unit tested with simulated device statistics; it is not a GPU execution test.

### Evaluation and editing

- Normalized duplicate prompts and split leakage are rejected; canonical dataset identities are recomputed.
- Metrics, multiple references, paired bootstrap intervals, tiny-sample warnings and known demo training overlap are checked.
- The original-baseline context restores current edits even on failure; the optional harness performs actual rolling/conditional likelihood and greedy generation.
- Forward-only direction probes agree with autograd on the tested fixture, recover known curvature, and withhold invalid rounded-direction predictions.
- Guarded editing catches per-example regression hidden by a group mean, respects the rounded L2 radius, checks holdout once after candidate selection and rejects failed proposals without applying them.

### Interpretability and certificates

- Activation sources contain prompt tokens only; patch mappings, invalid recovery denominators and hook cleanup are checked.
- Contrastive candidates are chosen on discovery data and measured separately on holdout data.
- SAE training is seeded and split checked using both normalized text and the actual prompt token IDs, including fallback tokens. Save/load identities, fingerprint scheme versioning, artifact tampering, replacement effects and residual-preserving feature scaling are covered; scale 1 is a behavioral no-op.
- Exact rational affine margin bounds match exhaustive vertices of small boxes. Ties return `unknown`; float display overflow does not alter exact proof decisions.
- Runtime certificates reject existing hooks, tied storage and nonterminal outputs, and explicitly concern a frozen demo activation rather than the full neural network.

### API and UI

- The serial queue handles capacity, cancellation, failure recovery and retention. Successful late-completed evidence is not mislabeled as cancelled.
- Status, minimal session metadata, cancellation, and saved experiment records remain available during a locked model job. Model mutations and model-dependent reads reject promptly when unavailable; stale queued work is rejected.
- All new protocols are exercised through actual HTTP requests. Successful jobs persist their inputs, results and exact weight snapshots.
- UI workflows cover dataset validation, measured comparison, patching, profiles, SAE training and intervention, directional analysis, certificate scope, and guarded proposal application.
- A concurrent metadata-loading conflict discovered by the UI test was corrected by requesting the shared-lock endpoints sequentially.
- Job list and busy state share one snapshot, so a just-completed worker cannot make the client stop polling a displayed running job. Repeated apply/refresh clicks share the normal UI action guard.

## Validation boundaries

No CUDA, MPS, RTX 5090 or multi-billion-parameter performance measurement was performed. The local host was Linux; native Windows verification runs in GitHub Actions. The [Actions page](https://github.com/DAWNCR0W/neural-weight-lab/actions) contains the authoritative remote results for each commit.

The UI check uses DOM interaction against the actual backend. **No real-browser visual rendering or screenshot verification is claimed.** The optional harness uses a local in-memory fixture; no MMLU, HumanEval or other full external benchmark run is claimed. No universal semantic interpretation, perfect arbitrary-edit prediction, or global capability-preservation guarantee follows from these checks.

## Reproduce

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[evaluation,dev]"
ruff check .
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
npm ci --prefix tests/ui
npm test --prefix tests/ui
python -m build
```

On PowerShell, set `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` through `$env:` before running `pytest`. Installing `[research,dev]` instead of `[evaluation,dev]` runs the core suite and skips the two optional harness tests. See [UI test instructions](../tests/ui/README.md) for the interpreter override.

CI is configured for Ubuntu and Windows Python 3.11 tests/builds, Linux DOM integration, and a separate Python 3.12 optional-harness job. Distribution artifacts are retained by each matrix build. Real-model validation is documented separately so normal CI remains offline and bounded.
