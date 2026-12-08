# Frozen campaign replication

The replication runner measures a **prespecified collection of editing conditions** on one common multiple-choice holdout. Every campaign and every accepted candidate starts from the same initial-current model, including an existing workspace overlay. It preserves rejected conditions and restores the loaded tensors, existing gradients, gradient flags, overlay, revision and transaction history. It does not select or apply a winning edit.

The [demo plan](../examples/replication-demo.json) exercises the software on the synthetic character model. Its authored questions are mechanics demonstrations, not an independently validated ability benchmark. The [ARC reference protocol](replication-reference-validation.md) describes the separate pretrained-model experiment.

## Run a frozen plan

```bash
nwl validate-replication examples/replication-demo.json
nwl replicate --model /path/to/model --plan examples/replication-demo.json --output /path/to/report.json
```

An optional `--patch /path/to/patch.json` defines the initial-current overlay. Every replication starts from that same state. The runner's report contains no applicable sparse proposal; deployment of any condition requires a separate explicitly planned experiment and should not be justified by selecting the best result on this holdout.

Python callers can use the same contract:

```python
from neural_weight_lab.replication import (
    ReplicationCancelled,
    ReplicationError,
    run_replication,
    validate_replication,
)

frozen = validate_replication(plan)
try:
    report = run_replication(runtime, frozen, cancel_check=check_cancel)
except (ReplicationCancelled, ReplicationError) as exc:
    partial_report = exc.partial_result
    assert partial_report["aggregate"] is None
    raise
```

The caller must serialize all access to the runtime and workspace. `ReplicationCancelled` is a `JobCancelled`; `ReplicationError` is a `RuntimeError`. Exceptions carry a bounded, finite JSON `partial_result`. An invalid plan rejected before execution raises a validation error without claiming that an experiment started. Cancellation is cooperative and finishes after temporary interventions unwind.

## Plan schema

The schema is `nwl-replication-plan-v1`:

| Field | Meaning and limits |
|---|---|
| `name` | 1–160 characters |
| `cells` | 1–12 fixed conditions, each with a unique ASCII `id`, uint32 `selection_seed` and full [campaign plan](campaigns.md) |
| `evaluation_dataset` | One [multiple-choice dataset](multiple-choice.md), containing only `holdout` rows; 1–256 unique questions and at most 2,048 choices |
| `normalization` | `sum` by default; `char` or `token` may be prespecified instead |
| `bootstrap_samples` | 100–5,000, default 1,000 |
| `bootstrap_seed` | uint32, default 1729 |

`selection_seed` documents the caller's example-selection procedure. The runtime freezes the supplied examples; it does not resample them or randomize an optimizer merely because a seed label differs. Different names, step IDs and seed labels do not turn otherwise identical campaigns into distinct conditions: duplicate effective campaigns are rejected.

The runner rebuilds derived hashes, counts and leakage metadata. It accepts at most 2 MiB of canonical plan data, 32,768 total requested campaign coordinates, and 8 MiB of report data. Selected-tensor snapshots plus any existing dense gradient snapshots are bounded to 64 MiB; two snapshot-sized buffers are additionally reserved in the configured known-buffer memory estimate. These are planning limits, not a bound on total process or accelerator peak memory. Existing sparse gradient buffers are unsupported and rejected before campaign execution.

Each campaign retains its existing step, coordinate and context limits. Exact normalized prompt overlap between any campaign cohort and the evaluation holdout is rejected, followed by a check on actual encoded contexts before scoring. Token aliases, empty candidates and context overflow fail instead of triggering replacement sampling or truncation. Text/token separation cannot detect semantic paraphrases, pretraining contamination or prior exposure outside available records.

## Execution and rejection policy

1. Freeze all campaign inputs, thresholds, tensor choices, evaluation examples and aggregation settings. Verify source metadata, resource bounds, executable tensors and token separation.
2. Generate **every** campaign proposal before reading any common multiple-choice score. After each campaign, check the initial tensor values, gradient buffers, flags, model identity, workspace revision, overlay and history.
3. Score the initial-current model once on the common holdout.
4. Measure each accepted candidate once in a temporary sparse context, then restore its tensors before the next condition. A campaign rejected by its declared gates keeps the baseline policy: its measured effect is zero and it remains in the aggregate.
5. Aggregate only when every planned cell has completed, then verify restoration and finite report size before returning success.

A failed or cancelled study retains completed cells, any returned campaign reports and the execution phase. It has **no aggregate**. Pending or incomplete cells are not silently omitted, and a failure is not relabeled as a rejected, zero-effect edit. If a campaign fails without returning a report, its audit exposure is marked unknown: some audit inputs may already have been read.

The report includes `campaign_result` for each returned campaign, retaining its source/runtime identity, plan, leakage checks, audit fingerprints and descriptive score reports while excluding sparse changes. `audit_reuse_within_study` counts overlaps only with earlier returned campaigns whose `audit_evaluated` is explicitly true. Shared data between fixed conditions is disclosed; that disclosure does not establish statistical independence. Declared-only audits and future cells are not counted as already observed.

## The independent evaluation unit

Let `C` be the number of fixed cells and `N` the number of evaluation questions. For question `i`, the effect of cell `c` is its binary accuracy minus the common baseline accuracy:

$$
d_{ci}=a_{ci}-a_{0i},\qquad
\bar d_i=\frac{1}{C}\sum_{c=1}^C d_{ci},\qquad
\widehat\Delta=\frac{1}{N}\sum_{i=1}^N\bar d_i.
$$

The primary estimate is the equal-weight mean accuracy change across the **entire fixed policy set**. Rejected campaigns contribute `d = 0`. This is a study-level average; it is neither a weight-averaged model nor an ensemble prediction.

The 95% percentile bootstrap samples the `N` question indices with replacement, using the same sampled index for every cell. It then averages the per-question cell means. Six conditions evaluated on 64 shared questions therefore have **64 question sampling units**, not 384 independent observations. Repeating an identical condition cannot manufacture additional independent questions or narrow this interval merely through duplication.

This interval is conditional on the supplied fixed cells and assumes representative independent question units. It does **not** estimate uncertainty over a population of seeds, tensor choices, trained models, tasks or future editing procedures. A large number of cells cannot repair a tiny or unrepresentative question sample. Correlated question families can also invalidate the independence assumption. One question yields no interval; equal observed deltas can yield a degenerate interval, accompanied by a warning that zero observed variation does not prove zero population uncertainty.

Only the prespecified aggregate accuracy receives a confidence interval. Per-cell effects, groups, alternative normalizations, gold margins and the cell effect distribution are descriptive. The mean, minimum, maximum and sample standard deviation across cells describe these fixed conditions; they are not a seed-population interval. The runner produces no best-cell claim, per-cell p-values or simultaneous significance claim.

## Why freeze and report reuse?

[Dwork et al., *Generalization in Adaptive Data Analysis and Holdout Reuse* (NeurIPS 2015)](https://proceedings.neurips.cc/paper_files/paper/2015/hash/bad5f33780c42f2588878a9d07405083-Abstract.html) analyze how adaptive reuse of holdouts can overfit the holdout itself. This implementation fixes choices within one invocation and reports known reuse; it does **not** implement their differentially private reusable-holdout algorithm or obtain its guarantees. Later experiments chosen after inspecting these results remain adaptive.

[Agarwal et al., *Deep Reinforcement Learning at the Edge of the Statistical Precipice* (NeurIPS 2021)](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html) motivate reporting uncertainty and variation instead of relying solely on point estimates from few runs. Their [rliable implementation](https://github.com/google-research/rliable) addresses task/run score matrices in reinforcement learning. The NWL procedure above is a separately specified shared-question bootstrap for fixed editing conditions; it does not claim to reproduce their exact bootstrap or experimental results.

The [replication tests](../tests/test_replication.py) check actual demo interventions, restoration on success and cancellation, all-candidates-before-test ordering, rejection inclusion, token leakage, bounded failures and an independent numerical bootstrap calculation. They verify this software contract, not general intelligence improvement or preservation of every ability.
