# Linked-case evaluation across fixed prompts

A linked suite measures the same declared case through several fixed tasks or
phrasings. It compares the original checkpoint with the same initial workspace
edit, keeps every generated answer, and resamples related observations together
when estimating uncertainty.

Use this when a question, fact, or subject appears in more than one selected
task. For example, one task can contain the original wording and another a
prespecified alternative wording. The linkage is an explicit experimental
declaration. The workbench does not infer paraphrases, establish semantic
equivalence, or certify that different case IDs are statistically independent.

This is the explicit `nwl-evaluation-suite-v2` contract. Existing
[`nwl-evaluation-suite-v1` suites](evaluation-suites.md) retain their original
parsing, fingerprints, weighting, and independent-within-task bootstrap. Adding
the existing descriptive `group` field never changes a sampling unit.

## Declare the relationship before measuring

Each v2 suite contains the existing task definitions and a required `sampling`
object. The [complete runnable example](../examples/linked-evaluation-demo.json)
has two cases and two task forms. Its linkage is:

```json
{
  "unit": "linked_case",
  "cases": [
    {
      "id": "case-one",
      "members": {
        "equation": "equation-one",
        "wording": "wording-one"
      }
    },
    {
      "id": "case-two",
      "members": {
        "equation": "equation-two",
        "wording": "wording-two"
      }
    }
  ]
}
```

Place this object at `suite.sampling` and explicitly set the suite schema to
`nwl-evaluation-suite-v2`. Each member key identifies a task; its value identifies
one row in that task's selected split. Example IDs are local to their task.
Every selected row must have an explicitly authored `id`; links cannot refer to
IDs generated from row positions. This applies to object, array, single-record,
JSON, and JSONL dataset inputs. Supply stable example IDs when authoring or
rearranging a dataset.

The first implementation requires a **complete balanced design**:

- Every case has exactly one selected example from every task.
- Every selected example belongs to exactly one case.
- Missing tasks, extra tasks, duplicate references, unassigned examples, and
  references to a missing example or an unselected split are rejected.
- Case IDs are unique ASCII identifiers of 1–64 letters, digits, underscores,
  hyphens, or periods. No matching is inferred from names, text, groups, or order.
- The existing bounds remain: 1–8 tasks, at most 256 selected examples, at most
  1,024 declared rows, and a 2 MiB canonical suite budget.

All mapping checks finish before model initialization or scientific scoring.
Original normalized-text overlap checks still cover every declared row.
Runtime preparation still checks all original/rendered token contexts, native
formats, and input budgets before the first score. Assigning duplicate prompts
to a linked case does not disable these checks.

Version 2 canonicalizes task order, dataset row order, and case order by their
IDs. Reordering records with unchanged IDs and membership preserves its frozen
identity and seeded primary interval. Altering membership changes both the
linkage hash and the suite hash. Validation regenerates derived hashes and
counts, including when a caller submits a previously validated object.
Unselected rows retain existing dataset defaults, but cannot be case members.
Reordering rows without stable IDs can change their generated identities and
the full suite fingerprint, even when those rows are unselected.

## Run and inspect a comparison

In the web application, open **Compare effects → Task suite → Related inputs**
and enable paired cases. Assign the same explicit Case ID to the selected row
for that case in each task. Added rows remain unassigned until their linkage is
declared. Removal controls explicitly remove the corresponding input and its
case links. The JSON setup download preserves the full declaration. Invalid or
ambiguous imported mappings remain visible with actionable validation errors;
the editor does not replace them with inferred relationships. Expand **Linked
case outcomes** in the completed report to inspect the case-level measurements.

The existing suite commands and API accept both schemas:

```bash
nwl validate-suite examples/linked-evaluation-demo.json
nwl evaluate-suite --model /path/to/model \
  --suite examples/linked-evaluation-demo.json \
  --output /path/to/new-linked-report.json
```

The example includes synthetic demo training prompts and two manually authored
question forms. It exercises software behavior; it is not a pretrained ability
benchmark or an independently validated paraphrase dataset. Two cases are too
few to support a broad generalization claim.

The v2 report schema is `nwl-evaluation-suite-report-v2`. The result retains the
full frozen suite and also exposes `sampling` and `sampling_sha256` directly.
The protocol and aggregate distinguish `case_count` from `answer_observations`.
The latter counts **paired answer observations**, or selected answers per
condition: `case_count × task_count`. Source and current conditions each generate
that many answers. Repeated baseline evaluations do not increase the number of
sampling units.

## Primary estimate and joint uncertainty

Let `T` be the fixed task count, `C` the number of linked cases, and `d_tc` the
current-minus-source normalized exact-match change for task `t`, case `c`.

$$
d_{tc}=a^{\mathrm{current}}_{tc}-a^{\mathrm{source}}_{tc},\qquad
D_c=\frac{1}{T}\sum_{t=1}^{T}d_{tc},\qquad
\widehat{\Delta}=\frac{1}{C}\sum_{c=1}^{C}D_c.
$$

Each case receives equal weight, and each fixed task within a case receives
equal weight. Because the design is balanced, this point estimate also equals
the equal-task mean of the task-specific changes.

The 95% percentile bootstrap samples **whole cases with replacement**. Whenever
a case is selected, every one of its task members and both source/current
observations stay together. Sampling the case means is exactly equivalent to
sampling the full case vectors for this linear primary statistic. The tasks
and phrasings themselves are not resampled.

This distinction is testable. Duplicating a perfectly correlated task must not
narrow the interval merely by increasing the answer count. If two tasks have
opposite changes within every case, every case mean and every bootstrap mean
is zero, even though individual answers can improve or regress.

The interval assumes representative, independent **cases**. It permits
dependence between the task members of a case, but it does not correct for
dependence across declared cases. Several edited facts about the same entity,
shared passages, or repeated subjects may require a broader grouping design.
The current balanced-case contract is not unrestricted nested clustering.

With one case, no interval is reported: the status is `insufficient_cases`,
regardless of how many answers that case contains. Fewer than 20 cases trigger
a small-sample warning. A degenerate observed bootstrap also receives a warning;
a zero-width interval does not establish zero population uncertainty.

Per-task/group intervals, target log probability, token F1, exact match, and
case outcome counts remain descriptive. There is one declared suite primary
interval; no simultaneous-error correction or post-selection guarantee is
claimed. An improvement in target likelihood can coexist with unchanged or
worse generated-answer accuracy.

## Case outcomes have deliberately limited meanings

`aggregate.case_results` is sorted by case ID and retains member IDs, per-member
source/current matches, the case mean change, and the following observations.
`aggregate.case_outcomes` contains their counts across cases.

| Observation | Meaning |
|---|---|
| All correct | Every tested member matches one of its own frozen reference answers |
| Any incorrect | At least one tested member fails its own frozen answer rule |
| Any regression | At least one member changes from correct to incorrect |
| Any improvement | At least one member changes from incorrect to correct |
| Correctness consistent | All members have the same binary correctness status; this includes all-wrong cases |
| Normalized completion changes | Number of members whose source/current complete strings differ after the existing normalization |
| Worst case delta | Smallest equal-task change among the observed cases |

Completion changes compare each member with itself across conditions. They do
not compare one wording's answer with another wording's answer. Normalization
is Unicode NFKC, casefolding, and whitespace collapse; punctuation remains.
These measures do not establish semantic agreement, factual knowledge transfer,
or valid paraphrase relationships. With one task, correctness consistency is
always true and provides no cross-phrasing evidence.

Answers are scored against their declared complete references. The workbench
does not add aliases after seeing an answer, extract a favorable substring,
introduce an implicit language-model judge, or choose an observed winning edit.

## Partial results and restoration

The existing bounded snapshots, RNG restoration, workspace/history preservation,
progress notifications, and report budgets are unchanged. The new linkage and
its hash remain attached to failed/cancelled results, including the compact
fallback when detailed evidence exceeds its budget.

Every planned task must finish before the linked aggregate is computed. A
failure after one task preserves its available answers and statistics, but
leaves `aggregate: null`. It does not reinterpret the surviving task as a new
completed design or reduce the declared case population.

Use the existing `SuiteError.partial_result` and `SuiteCancelled.partial_result`
interfaces to retain this evidence. An unchanged result, a regression, a
formatting failure, or a cancelled run remains part of the experiment record.
Reusing a held-out phrasing after inspecting its result is an adaptive reuse;
linking it to a case does not restore its unobserved status.
