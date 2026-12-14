# Exact weight analysis

Open **Weight Atlas** in the workbench and choose **Exact analysis**. Pick a
preset or provide your own prompts and target continuations. Groups such as
`Korean politeness` and `Addition` let you search for changes across related
inputs. Start with a small run to measure throughput on your machine. You can
resume the same scan, narrow a run to selected coordinates, or continue through
the remaining model.

Each result records the change in mean target-token log probability after
setting a single scalar to zero. Scoring uses fixed preceding target tokens
and the full vocabulary. A negative value means that the target continuation
received a lower score after the change. The scan keeps the checkpoint
fingerprint, active edits, tokenization and execution settings together with
the results. A shared parameter contributes one coordinate.

## Evidence in a scan

| Source | How the score is computed |
| --- | --- |
| Analytic output | Starts from cached model logits and evaluates the finite softmax change for eligible linear output weights. A shared input and output row qualifies only when its token is absent from the context. |
| Analytic final layers | Recomputes the finite change through the final Qwen2 MLP, RMSNorm and output normalization in FP64 using frozen prefix activations. |
| Cached replay | Changes a single runtime weight and executes the affected layers with unmodified earlier activations. |
| Batched replay | Evaluates independent changes in separate batch rows on supported modules. Each row has its own modified projection. |
| Full replay | Changes one runtime weight, runs the full model and restores the weight. |
| Unchanged | The requested zero equals the runtime value or the code can establish the same result without another forward pass. |
| Pending | No value has been published for this weight and example. |

Formula results and batched replay can differ from an isolated full replay due
to the order and precision of floating-point operations. Use `--verify-every`
when creating the scan to pair selected observations with full replay. The
search can use those paired full-replay values alone. Select `--strategy full`
for an isolated full forward for every changed scalar. Use an explicit
neutral threshold to avoid attaching meaning to differences near the numerical
precision of the run.

Each result applies to the specified checkpoint, prompt, target and
intervention. Test the same weight on different prompts before assigning it a
behavioral role. Repeat the analysis with fresh examples for stronger evidence
that a behavior generalizes.

The workbench defaults to **Use full checks first**. A paired direct value
takes precedence in ranking and control filters. Profiles keep both values.
Use `--source preferred` for this policy on the command line. The CLI default
`any` reads the original evidence. Use `--source opposite` to find cases where
the full replay and first calculation have opposite signs outside the chosen
`--epsilon`. With this filter a control still requires all paired controls,
and a target requires the specified number of disagreements. With multiple
behaviors and no explicit targets, disagreements are pooled across matching
examples. Inspect small differences at the execution precision you plan to use.

## Run a scan from the CLI

Save a plan as `plan.json`. Preserve leading spaces in target continuations
when the tokenizer needs them.

```json
{
  "name": "Politeness and addition",
  "examples": [
    {"prompt": "\uc0c1\uc0ac\uc5d0\uac8c \uacf5\uc190\ud558\uac8c \uc778\uc0ac\ud558\uc138\uc694. \uc548\ub155", "target": "\ud558\uc138\uc694", "group": "Korean politeness"},
    {"prompt": "The sum of 17 and 8 is", "target": " 25", "group": "Addition"}
  ]
}
```

This run saves up to 2,000 new weight–example cases. The limits are explicit
launch settings. Size the budget for your model, precision, prompts and
hardware, with room for activations and the allocator.

```sh
nwl exact models/Qwen2.5-1.5B --workspace .nwl \
  --plan plan.json --max-cases 2000 --verify-every 1000 \
  --max-runtime-parameters 1600000000 --memory-budget-mb 15000
```

Read the scan ID and coverage, and resume with the same checkpoint, patch,
device type, software and execution policy. An interrupted run keeps the cases
that finished writing. Omit `--max-cases` to process the full selected scope.

```sh
nwl exact models/Qwen2.5-1.5B --workspace .nwl --list
nwl exact models/Qwen2.5-1.5B --workspace .nwl --scan "$SCAN_ID"
nwl exact models/Qwen2.5-1.5B --workspace .nwl --resume "$SCAN_ID" \
  --max-cases 2000 --max-runtime-parameters 1600000000 --memory-budget-mb 15000
```

Use `--presets` to list the built-in names, then pass the desired name to
`--preset`. Use `--from-atlas ATLAS_ID` to reuse an existing Weight Atlas's
examples from the same workspace. The new scan starts building its own
evidence.

- Run `--analytic-only` to fill the ranges supported by a formula.
- Add `--examples 0 1` to limit execution to those example indices.
- Set `--tensor NAME --start 0 --stop 100` to select a half-open interval of flat row-major tensor offsets.
- Use `--start` and `--stop` without a tensor to select offsets across all tensors in manifest order.
- Add repeatable `--priority 'TENSOR[INDICES]'` arguments to measure selected weights first. Add `--only-priority` to finish after those coordinates. Resume without those flags to fill other gaps.

## Search results and inspect a coordinate

```sh
nwl exact models/Qwen2.5-1.5B --workspace .nwl --scan "$SCAN_ID" \
  --search --target 'Korean politeness' --direction negative \
  --preserve Addition 0.01 --min-examples 1 --epsilon 0.00001

nwl exact models/Qwen2.5-1.5B --workspace .nwl --scan "$SCAN_ID" \
  --coordinate 'model.layers.27.mlp.down_proj.weight[752,6305]'
```

You can also supply natural language in Korean or English after `--search`.
For a reusable query, use `--roles` with a JSON file containing fields such as
`targets`, `preserve`, `direction`, `epsilon`, `source`, and
`min_examples`. The coordinate profile shows each example's value, source and
paired full-replay result where available. Use `--examples` to focus the query
or profile on a subset.

The search requires evidence for every selected example of a control behavior
and at least `--min-examples` in each target group. Search results report how
many coordinates have enough evidence. Pending values never count as measured
zeros. `--source analytic` selects formulas, `--source measured` selects
replays, and `--source checked` uses paired full replays. `--source zero`
selects zero-valued evidence.

### Cross-check selected weights with a full model run

To add a paired full-replay result to a saved coordinate, resume the scan
with that coordinate and `--verify-priority`. Select the examples you want to
cross-check. This run fills in any missing observations for the selected cases
before cross-checking them. It preserves the existing results and skips cases
that already have a paired comparison, used full replay, or were unchanged.

```sh
nwl exact models/Qwen2.5-1.5B --workspace .nwl --resume "$SCAN_ID" \
  --examples 0 1 --priority 'model.layers.27.mlp.down_proj.weight[752,6305]' \
  --only-priority --verify-priority --max-runtime-parameters 1600000000
```

The command requires `--only-priority` and a list of coordinates. Leave
`--max-cases` unset so every selected case is processed. Repeat the preceding
coordinate profile query to see the calculations side by side.

## Split work across GPUs or computers

Give each worker a separate workspace and the same checkpoint, plan, active
patch, execution precision, batch size and verification settings. Use
`--worker-count` and distinct zero-based `--worker-index` values to split the
selected flat range. For CUDA, pin each worker process to a device. Choose
`--batch-size` by measuring utilization and memory on a small run first.

```sh
CUDA_VISIBLE_DEVICES=0 nwl exact models/Qwen2.5-1.5B \
  --workspace worker-0 --plan plan.json --device cuda --batch-size 16 \
  --worker-count 2 --worker-index 0 --max-runtime-parameters 1600000000

CUDA_VISIBLE_DEVICES=1 nwl exact models/Qwen2.5-1.5B \
  --workspace worker-1 --plan plan.json --device cuda --batch-size 16 \
  --worker-count 2 --worker-index 1 --max-runtime-parameters 1600000000
```

Run these commands in separate terminals. Resume a worker with its original
shard index, range and example selection. Keep the numerical runtime
consistent across workers. Differences in hardware, library kernels or the
number of lanes in a particular batch can change rounding even with identical
scan settings. Assign disjoint intervals so a coordinate has one producer.
The merger rejects conflicting values in overlapping ranges.

For transfer, `--export-shard` saves a consistent copy of the manifest and
SQLite database in a new workspace. Pass the copied workspace to
`--merge-from`. When workers use directories accessible from the same machine,
you can merge from those workspaces directly.

```sh
nwl exact models/Qwen2.5-1.5B --workspace worker-1 --scan "$SCAN_ID" \
  --export-shard copy-of-worker-1

nwl exact models/Qwen2.5-1.5B --workspace worker-0 --scan "$SCAN_ID" \
  --merge-from copy-of-worker-1
```

Merges validate the source identity and scan plan. Repeating a merge preserves
committed data. If you merge from multiple workers, check combined coverage
with `--scan`. Launch the workbench with the merged workspace to explore the
same results.

## Plan the compute and storage

Work scales with the number of coordinates times the number of examples. A
1.54-billion-weight checkpoint with 12 examples has about 18.5 billion cases,
including those eligible for formulas. A formula can skip large stretches of
the model but may still need to normalize over the vocabulary separately for
each candidate. Cached and batched replay reduce repeated work. A GPU worker
still needs room for the model and its activations.

The database stores FP64 values. Raw scores for the above example alone take
about 148 GB before metadata, indexing and cross-checks. Start with a budget
that matches your experiment. Use measured throughput and per-layer coverage
to plan larger runs. Early formulas and later full replays have different
costs, so a short run's completion rate can change substantially as coverage
increases.
