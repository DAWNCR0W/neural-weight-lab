# Sequential editing campaigns

The campaign protocol measures a **frozen sequence of candidate edits**, checks accumulated preservation and retention, and evaluates its final candidate on an untouched audit set. It returns a revision-bound proposal. It never commits an edit to the workspace during measurement.

The reference plan is [examples/edit-campaign-demo.json](../examples/edit-campaign-demo.json). It has two measured steps, separate step gates, a preservation set, and a final audit. These synthetic examples are integration fixtures; several occur in the demo model's training data and do not demonstrate independent language capability.

## Data roles

| Data | Used for gradients / candidate selection | Repeated measurements | Report interpretation |
|---|---|---|---|
| Each step's target examples | Yes, for that step | Baseline and after accepted edits | Editing effectiveness and prior-target retention |
| Global preservation examples | Yes | Before and during every step | Tuning data; accumulated drift is measured against the initial current model |
| Previous accepted targets | By default included in later preservation gradients; configurable | After later candidates | Reused selection data, never presented as a fresh holdout |
| Each step's holdout examples | No gradients or line-search decisions | One selected candidate and its pre-step baseline | A distinct gate for that step; a rejected candidate is not retried against it |
| Final audit examples | No | One final candidate/baseline comparison after the entire sequence | Untouched within this frozen invocation; cross-run reuse must be tracked separately |

Normalized prompt strings must be unique across **all** of these cohorts. Validation uses NFKC, case folding, and collapsed whitespace. Runtime validation additionally checks actual prompt token IDs, including empty-prompt BOS/EOS fallback. Different strings that encode to the same input are rejected. Target token lengths and model context budgets are checked before any scoring.

These checks do not detect semantic paraphrases, pretraining contamination, or data use outside this program. The report includes `audit_examples_sha256`, `audit_prompt_token_sha256`, and the fingerprint scheme so a caller can identify repeated audit use. The module explicitly reports `cross_run_audit_reuse_checked: false`; it cannot independently establish that an audit has never been used before. The workbench may add evidence from its own saved experiment history, which is also an incomplete record of activity outside that workspace.

## Frozen plan schema

`validate_campaign(plan)` accepts a JSON object or UTF-8 JSON string. The schema is `nwl-edit-campaign-v1`. Unknown fields and duplicate JSON keys are rejected. A new canonical object is built, so a caller cannot change a running experiment by mutating its original input. The SHA-256 identity includes the ordered steps, examples and all thresholds.

| Top-level field | Default / meaning |
|---|---|
| `name` | `Sequential edit campaign` |
| `preserve_examples` | Required, 1–16 examples |
| `audit_examples` | Required, 1–32 examples |
| `steps` | Required, 1–8 ordered steps |
| `protect_previous_targets` | `true`: add earlier acquired targets to later preservation gradients |
| `max_cumulative_preserve_drop` | `0.001`, maximum per-example or group score loss from the initial current model |
| `max_previous_target_drop` | `0.001`, maximum per-example score loss from each target's acquisition score |
| `max_audit_drop` | `0.001`, final audit's maximum per-example or group loss; explicit `null` selects report-only audit |

Each example has `prompt`, `target`, and optional `group` (default `default`). Each step has a unique optional `id`, `tensor`, 1–4 `target_examples`, and 1–8 `holdout_examples`. Its optional optimizer fields are:

```json
{
  "step_size": 0.01,
  "max_parameters": 256,
  "max_backtracks": 8,
  "min_target_gain": 0.0,
  "max_preserve_drop": 0.001,
  "max_holdout_drop": 0.001
}
```

Each step can select at most 4,096 coordinates and use at most 12 backtracks. The sum of all requested coordinate budgets is capped at 16,384. The canonical plan is limited to 256 KiB; raw strings have the same independent input limit. Generated identity/count/check metadata is recomputed when a canonical object is validated again. A serialized string that includes extra generated metadata still has to satisfy the raw-input limit. A serialized report is capped at 8 MiB so it remains within the workbench journal reader's budget.

The maximum later preservation cohort is 16 original examples plus 28 targets from seven previous steps, below the runtime's 64-example limit. Every numeric threshold must be finite and nonnegative; a step radius must be greater than zero and at most one. Score-loss thresholds and minimum gains are capped at 100. These are protocol bounds, not recommended tolerance values.

## Algorithm and acceptance

1. Canonicalize and hash the complete plan, verify text/token separation, resolve stored executable parameters, and capture the initial current workspace revision and patch identity.
2. Measure initial target scores and initial global preservation scores. No final-audit score is read here.
3. For each declared step, run the existing guarded optimizer against the currently simulated model. It chooses a candidate using target/preservation data and tests its one selected candidate on that step's distinct holdout.
4. If that local candidate passes, temporarily apply it and measure cumulative preservation against the initial current model. Also compare earlier targets with the scores they achieved immediately after their own accepted edits. A failure rejects this step; the sequence proceeds to its next predeclared step without retrying the failed candidate.
5. Retain a passing step only inside nested temporary contexts. Record its target-score row and acquisition scores. Track later best scores separately from acquisition scores.
6. After all steps, evaluate the final candidate on the audit. Restore all temporary changes, then evaluate the initial-current audit baseline. This is **one final comparison**, involving one scoring pass per state; it is not one forward pass for the entire dataset.
7. An enforced failed audit returns `accepted: false` and an empty `changes` list. No step, radius, or sequence is selected after seeing that result. Explicit report-only audit returns its actual regression measurements with `audit_gate_enforced: false`; finite audit evidence is still required.

The optimizer's local gates compare a candidate to the immediately preceding state. The campaign's cumulative gate compares every preservation example and group to the initial current state, which catches small individually tolerated losses that add up. Retention compares a previously acquired target with its **acquisition** score. A later edit that merely returns it to its initial unedited score can therefore fail the retention gate.

The target matrix is `target_score_matrix`: columns identify target examples and their declared steps; rows contain the initial scores and the scores after each accepted step. Rejected steps remain visible in `steps` and do not create fictitious matrix states.

For accepted step `j`, let `A[t,j]` be its mean target score after the accepted state `t`. Retention uses `A[t,j] - A[j,j]`. The final `backward_transfer_mean` macro-averages this difference over earlier accepted steps, excluding the most recently acquired step; it is `null` when there is no earlier acquired step. Individual losses and change from the best observed accepted score are reported as well. These values are **mean target-token log-probability**, not free-generation accuracy.

Accepted/rejected step counts describe simulation decisions. A campaign may accept intermediate steps and reject the overall final proposal. `changes` is only populated when the overall proposal is accepted, and `applied` remains `false` until a separate application transaction succeeds.

Each step's required target gain is measured against its immediately preceding state. Earlier edits may already have changed future targets, and nonzero retention tolerances permit later losses. Acceptance therefore does not imply that every final target score exceeds its initial score. Read `target_report` and the complete matrix alongside the gate decision.

## State restoration and applying a result

Accepted steps remain active through an `ExitStack` of sparse interventions. Rejection closes only the candidate's context; completion, cancellation, and exceptions unwind all retained contexts in reverse order. Repeated coordinates therefore restore exactly, and the returned net proposal collapses repeated writes to one initial-current `old_value` and final `new_value` per coordinate.

The workspace overlay, revision, history, and original SafeTensors files are not mutated by the campaign. Parameter gradient flags are restored. Distinct executable parameters sharing a storage allocation are rejected rather than assigning ambiguous proposal coordinates. On an exception, the runtime cache is invalidated so its next operation resynchronizes from the authoritative workspace.

The caller must serialize access to the workspace/model. The HTTP research job queue supplies that serialization. A standalone Python example is:

```python
import json
from pathlib import Path

from neural_weight_lab.campaigns import run_campaign
from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.tensors import TensorWorkspace

plan = json.loads(Path("examples/edit-campaign-demo.json").read_text(encoding="utf-8"))
with TensorWorkspace(Path("models/tiny-demo")) as workspace:
    report = run_campaign(ResearchRuntime(workspace), plan)
    print(report["accepted"], report["retention_summary"])
    # Explicit application uses the measured initial-current revision and values:
    # if report["accepted"]:
    #     workspace.apply_changes(report["changes"], report["revision"])
```

## Research context and limits

The API annotates `saved_audit_reuse` from the current workspace's bounded journal. It distinguishes previously evaluated audits, declared-but-unscored audits, and unknown prior evaluation status. Token comparisons require compatible backend, recorded model/tokenizer metadata and fingerprint scheme; normalized prompt-text overlap is reported separately across models. Deleted, failed, cancelled and external runs remain unknown. Zero observed matches does not prove that the audit is fresh. Report-only audits (`max_audit_drop: null`) are visibly labeled as measurements, not passed approval gates.

Gupta, Rao and Anumanchipalli's [sequential editing study](https://arxiv.org/html/2401.07453v3) evaluates prior-fact forgetting separately from downstream degradation. That distinction motivates the separate target-retention and general-preservation measurements here. This implementation does not reproduce ROME or MEMIT results.

Yang et al.'s [WILD evaluation study](https://aclanthology.org/2025.acl-long.745/) identifies optimistic evaluation from teacher-forced answers. Consequently, campaign log-probability gates are explicitly described as surrogate-score tests. Actual free-generation and multiple-choice task evaluation are separate protocols and should accompany claims about task improvement.

This bounded implementation does not provide an adaptive search over campaigns, independent-audit guarantees across arbitrary repeated calls, semantic data decontamination, scalable editing of thousands of facts, or preservation of every capability. Changing the plan after reading its final audit is a new selection cycle and needs fresh evaluation data. The default synthetic fixture and small controlled-score regressions are not evidence of general intelligence improvement.

## Verification

`tests/test_campaigns.py` uses actual local tensors and a real trained demo, plus explicitly controlled differentiable score surfaces for gate logic. It covers applying a returned proposal as one transaction, existing overlays, multiple tensors and repeated coordinates, acquisition-score retention, accumulated local losses, audit rejection without retries, audit read ordering, cancellation and error cleanup, non-finite audit evidence, token aliases, canonical input identity, and bounded plan validation.
