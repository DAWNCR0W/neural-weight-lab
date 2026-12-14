# Weight atlas

Use **Weight atlas** when you want to look up any weight later, including a
coordinate that never appeared in a shortlist. Each completed example stores
one signed score per eligible scalar in the checkpoint. The original weights
stay unchanged. Use [Influence map](influence.md) to measure changes at selected
coordinates or to screen projections with less disk space.

## Try it locally

Install the research extra, run `nwl serve --demo`, then open **Weight atlas**
from Start or the sidebar. To open the atlas directly, append `#atlas` to
the local workbench URL when starting with an open checkpoint.

1. Select **New scan**, choose an example set and review the input text,
   target continuations and behavior labels. Keep leading spaces in answers.
   The demo uses a small character vocabulary. Full models have a four-example
   starter set and a 25-example set covering language, arithmetic, factual
   knowledge, code, reasoning, memory, sentiment, style and instructions.
2. Check storage before selecting **Start scan**. **Pause scan** keeps finished
   examples. **Resume scan** repeats the unfinished example. The local model
   worker serializes experiments and edits. Job status and cancellation remain
   available while the worker holds the model.
3. Search for a label, a prompt fragment, `target:Tokyo`, `layer 0 norm`,
   `Python`, or a tensor name. Search recognizes a curated set of English
   and Korean terms. **Similar examples** suggests prompts using cosine
   similarity of averaged local input token embeddings. It needs a compatible
   local tokenizer and embedding table. Inspect the suggested examples before
   using their labels. Similarity estimates wording overlap and can miss
   paraphrases or match an unrelated behavior.
4. Choose a cell in **Layers by behavior** to filter results. Arrow keys and
   Enter work inside the matrix. A cell averages absolute estimated changes
   over coordinates and examples for the selected layer and group. **Other**
   includes parameters outside numbered blocks, such as the token table.
5. Open a result for all completed examples, including the direction and
   magnitude of estimated effects. **Browse all weights** includes zeroes and
   supports an offset jump in the filtered tensor order. **Look up an exact
   coordinate** accepts a tensor and zero-based indices. From a selected matrix
   cell in **Weights**, choose **View in atlas**.
6. Use **Add to verification** on one or two weights. Review the transferred
   examples in **Influence map**, add independent holdouts and controls, and
   run the experiment. Atlas examples are discovery inputs by default.
   The experiment measures zeroing, increasing and decreasing each weight.
   For a pair it also measures joint zeroing and the residual beyond the sum
   of the two individual effects.
7. Return to the coordinate to compare measured zeroing with the estimate.
   Only matching checkpoint bytes, edits, runtime metadata, compute dtype,
   prompt tokens and target tokens qualify for an inline comparison. The
   evidence section links up to eight matching recent records within the
   journal's bounded search. Their other examples are available in the report.
   Different seeds, software versions and devices can affect measurements.

## Interpreting a coordinate

Let S be the mean log probability per target token given the prompt and
preceding target tokens. The atlas stores the first-order estimate
`-w * dS/dw` for changing one scalar from w to zero. Positive values predict
a higher target score after removal. Negative values predict a lower score.
Scores are in log-probability units. The estimate can have the wrong magnitude
or sign, especially when a removal is large, nonlinear interactions matter,
or limited execution precision rounds small changes away. A zero score can
occur even when another edit or prompt would have a measurable effect.

The profile summarizes the supplied group with the highest mean absolute
estimate and counts the signs within that group. These counts describe the
submitted probes. They do not estimate accuracy on unseen inputs. An unused
tensor has no gradient path on that example and is explicitly marked.
A connected tensor may still contain individual zero scores.

**Related coordinates** uses known architecture, axes and the strongest
sampled connections on those axes to suggest neighbors. A shared residual
channel, head or neuron identifies a structural relationship. To investigate
causal involvement, use the joint measurement or **Investigate activation
paths** to set up [activation patching and feature experiments](interpretability.md).
Supply a suitable contrasting prompt for patching and separate holdout
examples for feature evaluation. A single weight can support different
behaviors on different inputs.

## Capacity and reproducibility

The scanner handles editable floating-point parameters of executable local
SafeTensors models. It adds gradient contributions through shared input and
output embeddings and counts the shared scalar once. Scan coverage lists
exclusions, including read-only buffers and unsupported overlapping views.
Use **Check execution** first on unfamiliar checkpoints.

Each worker needs the entire model on one device, activation memory and space
for autograd, including the largest parameter gradient. Leaf gradients are
released as they arrive. The writer computes scores in chunks, rounds to
bfloat16 and stores two bytes per coordinate per example plus indexes. Each
plan accepts 1 to 32 unique prompts and up to 256 tokens per prompt and target
combined, subject to the model context limit. Model execution requires a
supported unquantized checkpoint. A server can read matching saved scores
without allocating the inference model.

The ranking index keeps the 32 strongest positive and negative scores per
tensor and example. This is sufficient to answer the top 32 by maximum
absolute effect across matching examples. Browsing, coordinate lookup and
[NumPy export](atlas-cli.md) use the full arrays. Example shards live under
`.nwl/atlases/<scan-id>/` in the configured workspace. This directory includes
the supplied text and locally derived model data. Keep it private. Retain
the complete directory including file timestamps when moving a scan.

The scan ID binds checkpoint and edits, tokenizer and model metadata, plan,
encoded examples, tensor layout, device type, precision and runtime versions.
A resumed job checks the ID before publishing. Independent workers may
process disjoint example indices on a shared filesystem. See the
[CLI guide](atlas-cli.md) for exact commands.

## Local API

Submit a job to `POST /api/jobs` with the workbench token, current session ID,
revision, kind `atlas` and a payload like [this plan](../examples/atlas.json).
To resume, pass only `scan_id` in the payload. Add `example_indices` to select
a subset. Poll and cancel using the standard job routes.

| Read route | Result |
|---|---|
| `/api/atlas` | Presets, disk space and saved scans for the current weights |
| `/api/atlas/{id}` | Completed examples, tensor layout, exclusions and layer matrix |
| `/api/atlas/{id}/search` | Ranked coordinates by query, group, layer and direction |
| `/api/atlas/{id}/browse` | Storage-order page with start, total and hits |
| `/api/atlas/{id}/similar` | Local embedding suggestions for a query |
| `/api/atlas/{id}/profile` | Per-example effects and structural neighbors for tensor and comma-separated indices |
| `/api/atlas/{id}/evidence` | Saved interventions on the same coordinate and compatible weights |
