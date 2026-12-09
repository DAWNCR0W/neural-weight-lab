# v0.7 validation record

This document separates implementation checks from observations on pretrained
models. The linked-suite implementation and its public reference protocol are
described in [linked evaluation](linked-evaluation.md) and
[reference validation](linked-reference-validation.md).

## Software behavior

The complete local optional environment passed **971 Python tests with no
skips** in 85.43 seconds, including actual TransformerLens and
evaluation-harness execution. The environment used Python 3.12.16,
Transformers 4.57.6, TransformerLens 2.16.1 and NumPy 1.26.4, with both
Hugging Face offline flags enabled. Its one warning concerns the upstream
Starlette/httpx test-client transition. Whole-project Ruff and whitespace
checks passed. These software fixtures do not provide pretrained ability
measurements.

The engine checks the declared complete balanced mapping before execution.
Analytical fixtures cover perfectly correlated task changes, opposite changes
within each case, one-case and degenerate intervals, stable ordering, explicit
selected-row identities, partial failures and state restoration. A golden v1
fixture checks the original parsed payload, fingerprint and statistics.

Dedicated API/CLI integration checks passed **6 tests** against the real local
runtime. The full DOM integration gate passed **50 groups** with the actual
Python/PyTorch backend, no JavaScript errors, and no unresolved metadata
conflicts. This verifies DOM behavior and application integration; it is not
visual-browser, mobile or assistive-technology verification.

The reference-driver fixture executes a small native GPT-2 model with an
imported sparse edit, checks that its values reach the runtime, and checks full
loaded-weight, gradient, flag, RNG and workspace restoration after apply/undo.
Other driver tests validate input selection and reject corrupted prior evidence
without running a public model.

## Public reference acceptance

The public study remains incomplete until both pinned model executions produce
source-bound completed records, all raw evidence and imported policy hashes
verify, and full restoration is confirmed. Missing, failed or interrupted model
results must remain visible and cannot be replaced by an aggregate of the
surviving model or tasks.

The study has **20 declared cases and 40 answer observations per condition and
model**. Source and current each generate 40 answers. The two instruction forms
stay together when cases are resampled, and the two models are reported
separately. Neither repeated wordings nor the second model increase the number
of independent source cases.

Strict complete-answer accuracy, target likelihood, all-correct cases,
correctness consistency, changed completions and regressions have different
meanings. In particular, all-wrong cases are correctness-consistent. The study
does not validate the wordings as question paraphrases or claim a general
capability gain.

## Release acceptance

Publication requires the complete current-source Python and DOM gates, actual
optional-framework and harness checks, Ubuntu/Windows CI, English repository
checks, verified wheel/source contents and checksums, and the full bounded
evidence bundles in the source distribution. Results are reported only after
their corresponding checks finish.
