# v0.7 validation record

Validation date: **2026-12-09**.

This document separates implementation checks from observations on pretrained
models. The linked-suite implementation and its public reference protocol are
described in [linked evaluation](linked-evaluation.md) and
[reference validation](linked-reference-validation.md).

## Software behavior

The complete local optional environment passed **978 Python tests with no
skips** in 81.92 seconds, including actual TransformerLens and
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

The Python total includes **6 dedicated API/CLI integration tests** against the
real local runtime. The separate DOM integration gate passed **50 groups** with the actual
Python/PyTorch backend, no JavaScript errors, and no unresolved metadata
conflicts. This verifies DOM behavior and application integration; it is not
visual-browser, mobile or assistive-technology verification.

The reference-driver fixture executes a small native GPT-2 model with an
imported sparse edit, checks that its values reach the runtime, and checks full
loaded-weight, gradient, flag, RNG and workspace restoration after apply/undo.
Other driver tests validate input selection and reject corrupted prior evidence
without running a public model.

## Completed public reference

Both pinned model workers complete in successful
[run 48216061983](https://github.com/DAWNCR0W/neural-weight-lab/actions/runs/48216061983),
initial attempt, at commit `5542110614e9341b81a54082b099c4e58cfd242a`.
The original shared freeze is byte-identical to the verified local preflight
and records zero linked-model forwards before execution. It binds 20 selected
cases, 32 source/provenance identities and 79 imported prior records. Both
workers preserve the same frozen plan and exact prior policy identities; raw
hashes, numerical summaries, case mappings and restoration checks verify.

| Model | Strict matches, source to policy | Change, percentage points | 95% joint-case interval, percentage points |
|---|---:|---:|---:|
| SmolLM2-135M-Instruct | 15/40 to 14/40 | -2.5 | [-7.5, 0] |
| Qwen2.5-0.5B-Instruct | 25/40 to 25/40 | 0 | [0, 0] |

SmolLM2 has one regressed answer in one case and no improvement. Its original
instruction scores 5/20 to 4/20; the alternative stays at 10/20. A complete
`Yes` ending at EOS becomes an explanatory continuation ending at the
eight-token limit. Qwen preserves all 40 complete strings byte-for-byte, with
original/alternative counts of 14/20 and 11/20 under both conditions. Its
[0, 0] interval carries the explicit degenerate-bootstrap warning and does not
establish zero population uncertainty. Neither model demonstrates an accuracy
gain.

The policies remain the same accepted 16-coordinate SmolLM2 and two-coordinate
Qwen edits from v0.6 recovery-attempt03. Both references verify full loaded-weight
hashes, gradient flags/buffers, hooks/training state, final empty overlays and
application/undo history; final revision is two. The comparison also restores
its initial edited workspace and Python/NumPy/Torch CPU RNG scopes. Source
assets, current/archived implementation and imported evidence remain unchanged.

| Model | Reference CPU elapsed seconds | Process peak RSS bytes |
|---|---:|---:|
| SmolLM2 | 194.616028633 | 1,543,131,136 |
| Qwen2.5 | 417.261481275 | 3,970,027,520 |

The measured CPU float32 study uses two fixed native-chat instruction forms,
a 512-token context budget including up to eight generated tokens, and separate
hosted workers. Cost depends on those execution conditions. This does not
validate GPU/MPS performance, larger models, quantized checkpoints or universal
architecture compatibility.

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

All-correct cases change from 2 to 1 for SmolLM2 and stay at 10 for Qwen.
Correctness-consistent cases change from 9 to 8 and stay at 15, respectively;
these counts include seven and five all-wrong cases. Independent read-only
verification recomputed strict scores from original strings and frozen accepted
answers, then recomputed case totals without rescoring a model. The
[full measurement record](linked-reference-validation.md#completed-linked-reference-attempt01)
retains per-form outcomes, policy norms, costs, source identities and limitations.
These results are not pooled with or directly compared to the different v0.6
ARC/BoolQ cohort.

## Release acceptance

Publication requires the complete current-source Python and DOM gates, actual
optional-framework and harness checks, Ubuntu/Windows CI, English repository
checks, verified wheel/source contents and checksums, and the full bounded
evidence bundles in the source distribution. Results are reported only after
their corresponding checks finish.

The linked publication helper validates both completed workers against the
original shared freeze, exact imported policies, case membership and full
restoration before constructing a completed record. Bounded JSON parts retain
every redacted numerical observation and provenance value. The completed
[linked bundle](evidence/v0.7.0-linked-reference-summary.json) has eight parts
and reconstructs to 544,948 canonical JSON bytes. Its verifier returns 23
required relative paths; release verification also separately requires the
complete v0.6 generation bundle and its dependencies. Missing, altered or
unsafe parts and missing immutable recovery dependencies fail reconstruction
and release verification. The original v0.6 attempt01 disclosure and incomplete
attempt02 evidence remain required history; no attempt is relabeled or pooled.

Release packaging requires four assets:

- The wheel.
- The source archive, including redacted numerical evidence and its required
  declarations and sidecars.
- `neural_weight_lab-0.7.0-reference-evidence.zip`.
- `SHA256SUMS.txt`, covering all three archives.

The separate evidence archive retains the three original hosted v0.7 ZIPs:
the shared freeze and the SmolLM2 and Qwen2.5 workers. Their original bytes,
workflow artifact manifest, member digests and attribution are preserved. These
raw artifacts include licensed BoolQ excerpts, generated outputs and imported
prior evidence; ARC attribution also applies to the archived prior material.
Model weights and caches are excluded. Actions copies have 30-day retention;
the separate release copy keeps the records beyond that expiration while the
release asset remains available.

Verify downloaded release assets with `sha256sum --check SHA256SUMS.txt`.
The included [workflow artifact manifest](evidence/v0.7.0-workflow-artifacts.json)
additionally binds each original ZIP's
size and SHA-256, and `archive-verification.json` records its member identities.
The [artifact instructions](linked-reference-validation.md#public-raw-artifacts-and-durable-release-copy)
describe the contents and reconstruction commands. The release pipeline does
not publish to PyPI.
