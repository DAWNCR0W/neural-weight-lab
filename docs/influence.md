# Influence map

Find weights that may affect a target continuation, then measure what happens
when their values change. Every report belongs to the active checkpoint and
revision, including any workspace edits present when the job starts.

## Run an analysis

Install the research extra with `python -m pip install -e '.[research]'` and
start the local app.

```bash
nwl serve --demo
```

Open **Influence map** and use **Find weights**. Give each example a prompt, a
target continuation (include any leading spaces), a group, and a role.

| Role | Choose examples that | What the run does with them |
|---|---|---|
| Discovery | Demonstrate the behavior you want to investigate | Ranks candidate weights and describes the largest measured group effect |
| Holdout | Test the same behavior with new inputs and the same group label | Shows how often zeroing changes target scores in the discovery direction |
| Control | Probe behaviors you want to protect or understand | Shows how much the next-token distribution changes on those inputs |

The job rejects duplicate normalized prompts and token-identical inputs.
Discovery accepts up to 16 examples of at most 256 prompt-plus-target tokens
each. Once the result is available, open a candidate for per-example before
and after scores, token shifts, and optional short greedy continuations.
Reported layer and projection summaries can guide a narrower follow-up.

Use **Inspect weights** when you already know the stored tensor name and
zero-based coordinates. The **Weights** matrix can send its selected cell to
this analysis. Search saved results by checkpoint, tensor, coordinate, label,
prompt, target, direct token connection, or a reported probability shift token. Saved reports indicate whether they belong to the current
session and revision. The search reports when it reaches its scan or result
limits.

## What each measure covers

- **Candidate rank** uses the largest absolute weight times gradient across
  discovery examples. Chunked calculations use projection activations and
  output gradients, avoiding gradients for the model's whole weight tensors.
  Automatic search covers independent native linear projections and the
  transposed GPT-2-style equivalent. Packed operators, shared weights, and
  unrouted expert paths may need an explicit inspection or another tool.
  Read the coverage counts before comparing runs.
- **Measured effect** comes from setting a selected scalar to zero and raising
  or lowering it temporarily. Signed changes use the chosen fraction times
  `max(abs(value), 0.001)` and are rounded to the checkpoint dtype. A rounded
  step can leave the value unchanged. The report includes effective values
  and checks that the workspace revision and tested coordinates are restored.
- **Target score** is mean log probability per target token under teacher
  forcing. A positive change means the supplied continuation became more
  likely by that measure. The **next-token distribution** uses total variation
  on a zero-to-one scale, and the report shows the largest probability shifts
  and any change in the top token. These measures can disagree with each
  other and with greedy generation.
- **Pair interaction** measures the joint effect of zeroing two weights minus
  the sum of their individual target-score effects. Pair selection follows the
  coordinate order and testing samples only the requested number of pairs.
- **Interpretation** uses your group labels and the measured changes for this
  run. When the model exposes its token embeddings or output head, the report
  can identify a token row's direct connection. Holdout agreement is a count
  over the submitted examples. Every interpretation is conditional on the
  checkpoint, inputs, tested changes, and measured outputs.

Use [activation patching and feature analysis](interpretability.md) to test
hypotheses about internal signals. [Semantic validation](semantic-validation.md)
can test a fixed feature hypothesis on separate examples. The influence
report describes parameter perturbations and supports follow-up experiments
with those tools.

## Command line and larger checkpoints

The included demo plans cover automatic search and fixed coordinates.

```bash
nwl demo --output /tmp/nwl-demo
nwl influence /tmp/nwl-demo \
  --plan examples/influence-demo.json --output /tmp/influence-demo.json
nwl influence /tmp/nwl-demo \
  --plan examples/influence-manual-demo.json --output /tmp/influence-manual.json
```

For a local uniform-half-precision checkpoint, retain its stored execution
precision with `--execution-dtype native`. First check loadability and a
small forward pass. Then start with a few short examples, a few candidate
weights, and generation turned off. The parameter and buffer budgets below
are example values for a 1.5B-class checkpoint.

```bash
nwl check-model /path/to/checkpoint --load --device cpu \
  --execution-dtype native --max-runtime-parameters 2000000000 --memory-budget-mb 12000
nwl influence /path/to/checkpoint --device cpu \
  --execution-dtype native --max-runtime-parameters 2000000000 --memory-budget-mb 12000 \
  --plan examples/influence-causal-lm.json --output /tmp/influence-local.json
```

The same runtime flags work with `nwl serve`. Add `--models-dir /path/to/models`
and `--open-model checkpoint-folder` to start on a specific checkpoint.
Execution remains lazy until a measurement or execution check needs it. The checkpoint must fit on the
execution device. The budget covers known weight and analysis buffers. Allow
extra memory for activation traces, kernels, loading, and retained probability
distributions. Try a tensor name or qualified prefix in `scope` to limit the
projections screened. For an input too long or expensive to screen, supply
`coordinates` to measure those weights with forward passes. For load and
precision rules, see [model compatibility](model-compatibility.md).

The CLI saves a new JSON report with its plan and frozen prompt manifest. It
also accepts a verified sparse `--patch` for measuring an edited state in
memory. Output paths must be new files.

### Sweep every eligible coordinate in a range

```bash
python examples/sweep_influence.py /tmp/nwl-demo \
  --plan examples/influence-demo.json --start 0 --count 11669 \
  --output /tmp/influence-sweep.jsonl
```

Use bounded shards on larger checkpoints. Offsets start at zero in stored
tensor-name order, then row-major coordinate order. `--tensor` limits the
scan to one exact stored tensor and makes the offset relative to that tensor.
The sweep streams baseline records and measures zeroing, increasing, and
decreasing each weight. Each weight record points to its batch baseline. The final
`complete` record gives the next offset. For an interrupted file, resume from
the end of the last complete contiguous weight sequence in a new file, using
the same checkpoint, scope, plan, and precision. For multi-billion-parameter
checkpoints the sweep's forward count and disk use scale with the number of
coordinates. Use candidate search for a quicker shortlist.

## Local API

1. Read `GET /api/state` for the active `session_id`, `model.revision`, and
   local token. Submit the plan in `POST /api/jobs` with `X-NWL-Token`, using
   `{"kind":"influence","session_id":"…","revision":0,"payload":{…}}`.
   A response with status 409 indicates a stale session or revision.
2. Poll `GET /api/jobs/{id}` for preflight, screening, probing, or completion.
   Cancel with `POST /api/jobs/{id}/cancel`. The job restores temporary weights
   after the current kernel returns.
3. Read the completed `nwl-influence-map-v1` result and its `experiment_id`
   when journaling is confirmed. Use
   `GET /api/influence/history?query=addition&current_only=true` to find saved
   coordinates and `GET /api/experiments/{record_id}` for the full record.
   Add `download=true` to request a downloadable report.

The plan requires an `examples` array with `prompt`, `target`, `group`, and
`split` fields. Use `scope` and `top_k` for automatic search, or
`coordinates` with `tensor` and `indices` for manual selection. A plan may
contain up to 64 examples, 16 weights, 8 pairs, and 16 greedy continuation
tokens. Combined probe cost is capped at 8,192 forwards. Select
`"prompt_format":{"mode":"chat"}` to freeze prompts with the model's local
native chat template. Raw formatting is the default.

For reproducible comparisons, retain the report, source fingerprint,
workspace snapshot or patch, execution device and precision, and prompt
manifest. Verification records describe the versions and cases that ran.
See [development verification](development-verification.md) for the separate
fixed reference protocols.
