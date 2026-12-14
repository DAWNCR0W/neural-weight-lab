# Precision Weight Atlas

The Weight Atlas stores a signed removal effect for every eligible weight and
completed example. You can search across all those scores, then rerun the
model with a selected weight reduced by several amounts. Each observation
applies to the supplied checkpoint, prompt, target continuation and execution
settings.

To exclude all estimates, use [Exact analysis](exact-atlas.md). It can reuse
these examples and selected coordinates, and stores its own independent
measurements and finite formula results.

## Start a scan

Install the research extra, then run `nwl serve --demo` or open a local
SafeTensors model with its configuration and tokenizer. Choose **Weight atlas
→ New scan**. Pick a preset or supply a JSON prompt set under **Score storage
and import**. Each example has a prompt, a target continuation and a behavior
label. Preserve leading spaces in target continuations. The **Behavior
consistency (32 examples)** preset has four distinct inputs for each of eight
labels, including Korean politeness, English grammar and addition.

Choose a scan method and execution precision before selecting **Start scan**.

| Method | What each score represents | When to choose it |
| --- | --- | --- |
| **Gradient estimate** | The local slope multiplied by the change required to set the weight to zero | A faster whole-checkpoint scan |
| **Analytic output layer + gradient** | The effect of changing one final logit for eligible output weights, with a gradient estimate for other coordinates | Reference-precision scans of supported models with a final linear projection |
| **Curvature estimate · experimental** | A second-order approximation using a sampled Hessian diagonal | Testing whether curvature improves predictions on your inputs |

The analytic calculation uses the saved forward pass's hidden state and
logits. When the output matrix shares storage with the input embeddings, a
row qualifies only if its token is absent from the prompt and the preceding
target tokens used as model input. Coverage can change with each example.
Check the profile for the source of an individual score. Reference-precision
forward rounding can leave a small difference from direct measurement.

Curvature requires FP32 or FP64 execution on CPU or CUDA and operators with
second derivatives. It evaluates parameter blocks and uses the math
attention backend. Extra probes increase compute and can reduce sampling
noise in the diagonal. A large change can still cross a region where the
local approximation becomes misleading, so compare against measured curves.

**FP32 reference** selects higher-precision execution. **Checkpoint native**
uses the checkpoint's uniform floating-point dtype to approximate how effects
look in that runtime. Choose FP32 under **Score storage** to retain the emitted
float32 values. Choosing FP32 storage alone has no effect on model execution.
Use the same execution settings when comparing estimates and measurements,
or select another precision to study the difference explicitly.

## Search and check a weight

1. Use the ordinary **Search** for a quick ranking from the saved per-example
   indexes. Use **Browse all weights** or an exact coordinate to read a saved
   score directly.
2. Open **Search all scores by behavior** to require an effect across several
   examples and constrain its size on a separate behavior. For example, select
   **Korean politeness**, preserve **English grammar** with a maximum absolute
   effect of `0.01`, and require at least three examples. Preservation uses the
   largest absolute stored effect among the group's examples. Every planned
   example of a control group must be complete. Direction agreement measures
   how often the sign is consistent on the observed examples. These are
   diagnostics over the scanned prompts. Add distinct formulations and controls
   when the behavior matters outside the examples used to find the weight.
   Use **Verify top matches** to remove up to eight leading weights one at
   a time on the selected target and control examples. Check the measured
   changes against the thresholds you used in the search. **Test on new
   prompts** opens a separate Influence map draft. It keeps discovery
   examples separate from new holdout and control prompts. Review up to
   four rows per group and split, filling in empty rows where no matching
   preset remains. The workbench excludes matching prompt text and checks
   token collisions before measuring. Influence map uses the server execution
   precision, which may differ from the scan. Compare changes within the
   same precision when assessing how well they carry over.
3. Open a coordinate and choose **Measure this weight**. Expand **Measurement
   settings** to pick the completed inputs and set the reductions. The default
   measures 1%, 10%, 25%, 50%, 75% and 100%. The report shows the actual value
   tested, score change, prompt and target, and sign changes between measured
   points. Finite precision can cause two reductions to test the same value.
4. Inspect saved measurements for disagreements with a stored score, a sign
   change along the measured curve, a large step, a positive or negative
   removal effect, or an interaction. For joint removal, the interaction is
   the joint score change minus the sum of the individual changes on the same
   example. Use it to investigate a particular pair in context.
5. Run a stratified validation sample to check estimates across layers,
   tensor families and score magnitudes. The seed makes the diagnostic
   selection repeatable on the same scan and inputs. The reported error and
   sign agreement describe this sample. Use a separate representative sampling
   design to estimate a rate for the full model.

The validation pass evaluates the model in the selected execution dtype
and computes log probabilities from the resulting logits in float64 on CPU,
in blocks of at most eight token positions. This resolves some small changes
lost to score rounding. It cannot recover changes already lost in the model
forward pass. Set a neutral threshold to avoid treating negligible differences
as directional evidence. The threshold applies to both predicted and measured
scores. Agreement excludes neutral or unavailable comparisons. Mean absolute
error includes neutral values with available estimates.

The score is mean log probability per target token, using the fixed preceding
target tokens as context. A positive removal effect means the target received
a higher score on that example. A zero stored score can reflect a small local
effect, numerical rounding or a disconnected path. Several tasks and prompts
can produce different effects for the same weight. The coordinate profile gives
you the per-example results and their evidence instead of a single role label.

## Run from the command line

This example uses the local Qwen2.5-1.5B checkpoint directory. The memory
budget is a preflight setting for known buffers. Size it for your machine and
leave room for activations, loading intermediates and the framework allocator.

```sh
nwl atlas models/Qwen2.5-1.5B --plan examples/atlas.json \
  --method hybrid --precision reference --storage-dtype fp32 \
  --device cpu --max-runtime-parameters 1600000000 --memory-budget-mb 15000
```

Copy the returned scan ID into `SCAN`. Save this query as `roles.json` and
run it with `--roles`. For groups with more examples, increase `min_examples`.
The CLI accepts several target and control groups and ranks hits by their
weakest target effect. A positive direction ranks weights whose removal raises
the target's mean score.

```json
{
  "targets": ["Korean politeness"],
  "preserve": {"Addition": 0.01, "Python": 0.01},
  "direction": "positive",
  "min_examples": 2,
  "min_effect": 0.001,
  "min_stability": 0.75,
  "limit": 20
}
```

```sh
nwl atlas models/Qwen2.5-1.5B --scan "$SCAN" --roles roles.json
```

Save a coordinate from the results in `validate.json`, or use this example
to inspect the response of an attention bias across addition and capital-city
prompts. Example indices start at zero, and fractions end at 1 (full removal).
Use `"precision": "native"` in the same request for a cross-precision run.

```json
{
  "coordinates": [{"tensor": "model.layers.0.self_attn.v_proj.bias", "indices": [98]}],
  "example_indices": [0, 1],
  "fractions": [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.91, 1]
}
```

```sh
nwl atlas models/Qwen2.5-1.5B --scan "$SCAN" --validate validate.json \
  --device cpu --max-runtime-parameters 1600000000 --memory-budget-mb 15000
nwl atlas models/Qwen2.5-1.5B --scan "$SCAN" --validations flip --min-delta 0.01
nwl atlas models/Qwen2.5-1.5B --scan "$SCAN" --validation "$RUN_ID"
```

For stratified validation, replace the coordinate list with
`"sample_size": 24, "seed": 42`. For interaction measurements, supply two
coordinates and set `"pairs": true`. To treat tiny measured effects as neutral
when counting direction changes, set `"epsilon": 0.0001` or a threshold suited
to your data. For jumps near removal, try
`--validations jump --min-fraction 0.9 --min-delta 0.01`. The minimum reduction
applies to the upper end of the jump between measured points. Use the same
`--workspace` and any verified `--patch` for a scan and all its queries.

## Resources and coverage

- A plan accepts up to 128 prompts. Keep each prompt plus continuation within
  256 tokens and the model's context limit. Pick several distinct prompts for
  each target and control group.
- The raw score size is the eligible coordinate count multiplied by the
  example count and the score width. BF16 uses two bytes, FP32 uses four.
  A 1.54B-coordinate model uses about 3.09 GB or 6.17 GB per example in decimal
  units, plus indexes and metadata. Full-score search reads the chosen arrays
  in chunks and can be limited by disk throughput. Browse and exact lookup
  read small ranges.
- Each scan worker loads the complete supported model on one device. Scans
  retain eligible floating-point parameters and disclose excluded tensors.
  Use disjoint example indices when sharing work across multiple devices,
  then resume unfinished examples using the original settings.
  See [CLI and export](atlas-cli.md).
- Direct validation accepts up to 128 coordinates, 16 reduction points,
  256 coordinate-example combinations and 2,048 planned forwards per run.
  Pair checks accept two to eight coordinates. With eight coordinates, there
  are 28 joint removals per example in addition to the individual measurements.
- The workspace stores the plan, scores and direct measurement reports
  locally. It contains raw prompts and model-derived data. Keep it private
  and retain the complete scan directory when moving it.
