# Workbench reference

Detailed installation, settings, command-line examples, and validation records for Neural Weight Lab. Start with the [project overview](../README.md) for the main workflow. Run shell commands in this reference from the repository root unless the command explicitly changes folders.

| Start here | What you can do |
|---|---|
| **[Weight studio](why-edit-this-weight.md)** | Pick a next token or a single weight, compare trial values across prompts and preview actual text before applying one reversible edit |
| **Model library** | Open a local checkpoint, review a Hugging Face download, or convert a supported packed checkpoint |
| **Start** | Inspect compatibility and explicitly verify loading and one forward pass |
| **Weights** | Choose a layer, expert and component; preview a change to one value or the displayed window; apply and undo |
| **[Weight atlas](atlas-precision.md)** | Scan every eligible scalar, search across behavior groups, and measure how selected effects change as weights approach zero |
| **[Exact analysis](exact-atlas.md)** | Calculate finite single-weight removal effects, pause and resume a census, and search saved evidence without estimates |
| **[Influence map](influence.md)** | Find weights from examples, trace a selected coordinate, and search saved measurements |
| **Compare effects** | Compare actual generated answers on one dataset or a fixed suite of tasks |
| **Guided edit** | Provide target, preservation and held-out examples; measure a proposal before applying it |
| **[AI assistant](ai-assistant.md)** | Draft editable prompts or explain measured Studio results after reviewing the outbound request |
| **[MCP](mcp.md)** | Inspect models and run permitted experiments from a local MCP client |

Advanced research tools are grouped by purpose. The workspace stores edits separately from the source checkpoint. Export and conversion create a distinct checkpoint. See [methods and research](methods-and-papers.md) for what each result measures.

## Find a tool or weight

Open **Quick search** in the sidebar or press `Ctrl+K` (Mac `Command+K`).
Use the arrow keys and Enter to open a result. Escape closes the search.
With a model open, search for `SVD`, `SAE` or `Exact analysis` to open a
specific tool without running a job. A tensor name opens the grid. A full zero-based address
such as `head.weight[13, 1]` in the demo selects the corresponding cell.
The search reads local tensor names and shapes. Use **Weight atlas** to
search by measured behavior. Browser Back and Forward navigate between
tools within the current model session. Use **Undo** to reverse an edit.

In **Weight studio**, check the summary above **Apply 1 weight**. It counts
other prompts where the leading token changed and shows the largest change
in target probability among those comparison prompts, including prompts
where the leader stayed the same. Select it to see the individual rows.
The first row is the main prompt and is excluded from the summary.

## Choose a language

Use the globe in the top bar to switch between English, Korean, Japanese,
Simplified Chinese and Spanish. **Automatic** uses the first supported browser
language and falls back to English. A manual choice stays in this browser
for the same server origin when storage is available. The language menu is
available before a model is open. Translation catalogs ship with the server.

To share a language-specific starting point, use `/?lang=ko#studio`,
`/?lang=ja#library`, `/?lang=zh-CN#convert` or `/?lang=es#atlas`.
A link overrides the preference for that visit. The language stays in
the address as you move between tools, including after reload. Choosing a
language from the globe menu clears that override and saves your choice.
The [localized Qwen trial](why-edit-this-weight.md#run-the-qwen-example-locally)
uses `/?lang=en#studio-example` in English. Existing `/#studio-ko-example`
links still run the Korean greeting on a compatible Qwen2.5-1.5B.

Unedited presets follow the interface language. Switching languages leaves
your own prompts, measured inputs, token continuations, tensor identifiers,
numeric values, generated text and saved evidence intact. Raw server
diagnostics may be in English. The optional AI assistant requests new
explanations in the selected language. See [the review step](ai-assistant.md)
before sending any data.

## Try editing one prediction

Run `nwl serve --demo` after [installing the development workspace](#try-the-development-workspace).
Choose **Weight studio → Arithmetic**. Slide one value, watch the next character
and compare actual continuations with **Compare text**. The demo uses a
trained character model. To use a local language model, open your checkpoint
and try **Capitals** or **Korean greeting**.

![Weight studio selecting a next token and comparing an output weight on a local Qwen checkpoint](images/weight-studio.png)

Use **Choose another weight → Inside the model** to find internal MLP connections, or **Try in studio**
from a selected cell, Atlas result or current Influence map. Choose **Compare
values** to measure several replacements for the same weight. **Test eight
more contexts** exposes which other predictions move. **Apply 1 weight**
uses the checked, storage-rounded value. **Undo this edit** restores it.

The [experiment guide](why-edit-this-weight.md) covers the selection
method, limitations and research. The pictured intervention is a deliberately
wrong alternative to expose a failure mode. Inspect the generated continuation
and controls even if the desired token becomes the winner.

### Choose an expert without knowing its tensor name

Open **Weights**, select **Layer → Expert → Component**, and start with
**Output weights**. Choose a percentage for the displayed window or a new value
for one selected coordinate, then choose **Preview change → Apply**. The preview
shows the exact scope, count and stored values. **Undo this change** and
**Compare effects** are available immediately after applying.

Native split layouts for Mixtral, Qwen2-MoE, Qwen3-MoE and Qwen3-Next have expert
navigation. Qwen3-Next has storage/catalog coverage, not a new execution claim.
Dense models use the same editor with a tensor selector. Unsupported layouts are
explained without guessing expert boundaries. See the
[complete expert workflow and scope](expert-workbench.md).

## Map every weight

### Calculate only finite interventions

Open **Weight atlas → Exact analysis** to select examples and run a pilot.
Search the saved cases by behavior, layer or coordinate. A pending case has
no score. Choose a result and **Check with full model** to compare it against
an independent forward pass. The default method uses finite formulas where
supported and replays the model for other coordinates. Choose full forwards
to use the same isolated intervention throughout.

The [exact analysis guide](exact-atlas.md) covers focused measurements,
unlimited scans, worker partitions and merging. The scan can cover every
executable scalar, one weight and one fixed target at a time. A census of
1.54 billion weights on 12 examples has more than 18 billion cases and about
148 GB of float64 values before metadata. Whole-model replay can take years.
Start with a small run and check throughput on the layers you intend to measure.

### Explore estimates and compare selected effects

Start the [local demo](#try-the-development-workspace), then open **Weight atlas** and
select **New scan**. Choose prompts, check the disk estimate, and select a method.
Each completed example stores a signed zeroing effect at every eligible coordinate.
The analytic output-layer method computes the effect directly from the final
projection where supported and uses a gradient estimate elsewhere. An experimental
curvature estimate is also available.

Explore the layer map, jump to a coordinate, or **Search all scores by behavior**
to find effects that recur across examples while staying small on a control behavior.
Open a weight to measure several reductions, inspect sign reversals, and compare
with its stored score. Use a stratified sample to check how errors vary across
layers and effect sizes.

For a 1.54B-parameter model, the [12-prompt plan](../examples/atlas.json) uses about
37 GB of BF16 scores or 74 GB of FP32 scores, plus indexes. The
[precision atlas guide](atlas-precision.md) covers setup, search, direct
measurements, and large-model limits. The [CLI and export guide](atlas-cli.md)
covers distributing examples across workers and exporting scores to NumPy.

## Try the development workspace

The published [v0.9.0 release](https://github.com/DAWNCR0W/neural-weight-lab/releases/tag/v0.9.0)
retains its own [measurements](v0.9-runtime-reference.md). See
[development verification](development-verification.md) for package checks
and the separate reference runner.

1. Start the demo below. The miniature matrix on **Start** shows actual weights
   in the current window. Use the theme button to switch between light and dark.
2. Choose **Inspect weights**. Paste a coordinate into **Weight indices** or
   move with the arrow keys. Compare the original and current value, then
   preview an edit. Only **Apply** commits a preview.
3. In **Compare effects**, run the same examples against both versions. Expand
   **Review** to filter for changed answers, regressions, or incomplete evidence.
   Exact text changes and changes in scores have separate meanings.
4. Use **Export and history** to save the edited weights. **Saved results**
   lets you find and download individual experiments even after restarting
   the server. An experiment record and a saved model serve different purposes.

### Find what a weight affects

Open **Influence map → Find weights** and type a prompt and the continuation
to measure. Add unrelated controls and new holdout prompts. **Find and test
weights** screens supported projections, then temporarily zeroes, increases and
decreases selected weights. Select a coordinate to review token shifts,
continuations and pair interactions. You can also send a selected matrix cell
to **Measure influence** and look up past runs in **Search saved**.

To open a local checkpoint under `models/`, use the following command after
installation. This example assumes a uniform BF16 or FP16 checkpoint and a
machine with room for the model, analysis buffers and activations.

```bash
nwl serve --open-model Qwen2.5-1.5B --device cpu --execution-dtype native \
  --max-runtime-parameters 1600000000 --memory-budget-mb 12000
```

The model stays local. A high screening score is a reason to test a coordinate.
A measured effect applies to the inputs and settings used. Read the
[analysis guide](influence.md) for coverage, limits and streaming sweeps.

## Quick start

Use Python 3.11 or 3.12 for the complete workbench. Python 3.10 supports the base package for inspection and editing.

```bash
git clone https://github.com/DAWNCR0W/neural-weight-lab.git
cd neural-weight-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[research]"
nwl serve --demo
```

Open **http://127.0.0.1:8765** in your browser. On the first run, the application trains a small character prediction model locally. You can immediately edit weights and compare actual output changes without downloading a model.

In Windows PowerShell, you can run the following commands without activating the virtual environment.

```powershell
git clone https://github.com/DAWNCR0W/neural-weight-lab.git
cd neural-weight-lab
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[research]"
.\.venv\Scripts\nwl.exe serve --demo
```

To install CPU-only PyTorch, run the command below before installing the research extra. For an NVIDIA GPU, choose a CUDA build compatible with your driver using the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

If you only need weight browsing, editing, exporting, and numerical SVD, install with `python -m pip install -e .`. Without PyTorch, inference, gradient experiments, and the training demo are disabled.

## Open a real model

```bash
nwl serve --models-dir /path/to/local/models --workspace /path/to/nwl-work
```

Windows example:

```powershell
.\.venv\Scripts\nwl.exe serve --models-dir "D:\Models" --workspace "D:\NWL"
```

Open **Model library** to choose a checkpoint from the configured models
directory or enter its relative path in the local picker. To prepare a new
model from Hugging Face, search for the repository or enter its ID and revision,
review the exact commit, eligible files, and size, then start the download
yourself. This acquisition step installs files beneath the configured models
directory. Execution still loads from local files. [Hub downloads and library management](hub.md)

Public repositories usually work without credentials. For a private or gated
model, use an authorized Hugging Face read token. The UI can hold the token
in memory, and the server can read `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`.
The Hub token authorizes access to model files. AI-provider credentials apply
only to the selected assistant service. See [AI-assistant requests and keys](ai-assistant.md).

### Check before loading

Use **Check requirements** on the local checkpoint to inspect metadata before
replacing the active model. With the checkpoint open, **Verify execution**
runs a queued, cancellable load and one-token finite-output check. The
interface reports missing files, dependencies, device and resource limits and
keeps standard SafeTensors inspection available when execution is unsupported.

The same checks are available in the CLI:

```bash
nwl check-model /path/to/local/model
nwl check-model /path/to/local/model --load --output model-check.json
```

The execution-size default is deliberately conservative: 100 million stored scalar values. For a locally prepared 0.5B-class model on a sufficiently provisioned CPU machine, an explicit configuration might be:

```bash
nwl serve --models-dir /path/to/local/models --device cpu --max-runtime-parameters 600000000 --memory-budget-mb 4096
```

These flags also work with `check-model`, `evaluate`, `evaluate-suite` and the model-based research commands. The memory budget covers known planning buffers, not total peak memory: loading, activations and framework overhead need additional capacity. Raising a limit does not establish compatibility or make insufficient hardware sufficient. These portable flags override `NWL_DEVICE`, `NWL_MAX_RUNTIME_PARAMETERS` and `NWL_MEMORY_BUDGET_MB` for the current process.

Compatibility states distinguish **ready to load**, **loaded at the current revision**, and **inspection only**. A passed forward check is separately bound to its exact revision. Eleven native causal families have dedicated small, offline integration fixtures: GPT-2, Llama, Qwen2, Qwen3, Gemma2, OPT, GPT-NeoX, Phi-3, Mixtral, Qwen2-MoE and Qwen3-MoE. MoE fixtures additionally distinguish routed and unrouted expert edits, including a sharded Qwen3-MoE checkpoint. These fixtures test real execution and edit propagation, not pretrained model quality. See the [compatibility matrix and limits](model-compatibility.md) and [public-model validation](multimodel-reference-validation.md).

Linked suites use the same generation runtime and compatibility checks for the
demo and eligible local causal language models. They retain the checkpoint,
tokenizer, context and resource requirements described here.

Inputs default to raw text. Single-dataset and task-suite generation evaluation can explicitly use a local native chat template; the exact rendered strings, token IDs and template identity are recorded. Other editing/intervention protocols still consume the literal supplied text. Prompt and target are tokenized separately for target scores. See [prompt formats](prompt-formats.md) for the supported scope and native-template controls.

| File/model | Browsing and editing | Execution and analysis |
|---|---|---|
| Single `.safetensors` file | Supported | Requires a complete checkpoint, execution configuration, and tokenizer |
| Sharded SafeTensors checkpoint + index | Supported | Requires a supported local Transformers causal LM |
| F16, BF16, F32, F64 | Inspect, edit, and export | Subject to runtime limits |
| Integer and BOOL tensors | Inspect | No editing or differentiation |
| Unquantized MLX SafeTensors | Browse and edit standard dtypes | Requires a layout and assets supported by the local Transformers runtime |
| Eligible GGUF | Convert to a separate floating-point checkpoint or a tensor-only workspace | Requires an architecture-mapped output with matching configuration and tokenizer |
| Supported AWQ, GPTQ, MLX, bitsandbytes and scaled FP8/INT8 layouts | Convert eligible tensors to a separate floating-point SafeTensors checkpoint | Uses the converted checkpoint and the standard local model requirements |
| Pickle `.bin` / `.pt` / custom remote model code | Outside supported inputs | Outside supported execution paths |

See the [conversion guide](conversions.md) for supported layouts, scope, and
asset requirements. Conversion creates editable approximations of quantized
values. The result's memory needs and predictions may differ from the original
quantized run.

For execution and analysis, open the checkpoint directory containing the
complete SafeTensors weights, `config.json`, and matching tokenizer files.
The directory includes the index and all required shards for a sharded model.
Standard SafeTensors browsing remains available for unsupported architectures.
Interventions on multiple stored names sharing one parameter require the
runtime's supported alias handling for that operation.

## Research protocols and evidence

The [v0.11 validation record](validation-v0.11.md) covers the five recorded
walkthroughs, CPU and Apple GPU precision, and the cost of synchronizing
one edit. [Open a saved trial](why-edit-this-weight.md#open-a-recorded-trial)
or [verify the examples offline](why-edit-this-weight.md#re-run-the-five-recorded-examples).
The [v0.10 release](releases/v0.10.0.md) introduced the five language editions.

The published v0.9 release added a layer/expert/component picker, a revision-bound numerical preview,
atomic application and a direct Undo/Compare flow. Native saved-checkpoint tests
cover exact layouts, the actual browser edits a small untrained MoE checkpoint,
and the public-model reference repeats its fixed inputs on fresh full source
identities. See the [v0.9 validation record](validation-v0.9.md) and
[v0.9 reference](v0.9-runtime-reference.md). Historical evidence
remains independently verifiable under its original source versions.

The numerical preview percentages apply to the displayed weights. The
generated-answer comparison retains all edits and records observed stopping
and token limits. The release checks cover specific models, examples, and
metrics. Use them to reproduce the recorded measurements.

v0.8 fixes a reproduced tokenizer-file override that could execute untracked
external bytes, preserves numerical-editor drafts and focus, and exposes exact
original/edited answers with token counts and stopping reasons. An answer that
matches at a token limit remains visibly length limited; existing answer scores
and statistical definitions are unchanged. The [v0.8 validation record](validation-v0.8.md)
and [current-source public-model reference](v0.8-runtime-reference.md)
separate software checks from capability research. The release also gates on
real Chromium common-flow and responsive verification.

The frozen v0.8 implementation passes **1,058 local Python tests without skips**
and **57 real-backend DOM groups**. The hosted browser passes **7 functional
groups and 16 route/viewport checks**. Pinned GPT-2, SmolLM2 and Qwen2.5 each pass
the eight native integration and seven comparison/source/restoration checks.
Their fixed test edits do not improve or change the returned diagnostic answers;
the complete unchanged and negative observations are retained in the reference.

The advanced tool groups retain multiple-choice evaluation, cumulative edit campaigns, fixed-condition replication, sensitivity and activation interventions, SAE training/import/evaluation, semantic hypotheses and independent framework comparisons. Jobs run sequentially, can be cancelled cooperatively, and retain measured evidence with explicit persistence status.

The complete v0.7 local optional environment passes **978 Python tests with no
skips** in 81.92 seconds, including **6 dedicated API/CLI tests**. The interface
passes **50 named DOM check groups** against the actual Python/PyTorch backend,
including a real linked comparison and saved evidence. These checks verify
software behavior; visual-browser, mobile and assistive-technology verification
remain separate. The completed [fixed-instruction reference
study](linked-reference-validation.md#completed-linked-reference-attempt01)
measures 20 linked BoolQ cases under two fixed wordings. SmolLM2 changes from
**15/40 to 14/40** correct complete answers (-2.5 percentage points; 95% case
interval [-7.5, 0]); Qwen2.5 remains **25/40** with all 40 completions identical
and a degenerate [0, 0] interval. Both models pass the declared restoration
checks. Neither demonstrates an accuracy gain. The wordings are authored
instruction variants with unchanged questions and passages; semantic paraphrase
validity remains unverified.

The preserved **v0.6 hosted recovery-attempt03** verifies pinned GPT-2, SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct through actual generation, sensitivity, sparse edits, undo and restoration under its recorded v0.6 source identities. Its fixed ARC/BoolQ generated-answer study demonstrates no accuracy gain: SmolLM2's strict complete-answer match falls from **1/32 to 0/32** because an answer gains extra explanation, while Qwen2.5 remains **11/32** with identical completions under the policy and both controls. These prior measurements retain their source identities and use different tasks and inputs; their scores are not pooled with or directly compared to the v0.7 linked study.

The original detailed v0.6 generation record remains unavailable, and local recovery-attempt02 remains incomplete after a Qwen process termination. Their disclosures and available evidence are preserved separately from completed attempt03. Recovery attempts are not pooled as independent samples.

- [v0.9 release notes](releases/v0.9.0.md), [validation scope](validation-v0.9.md), [expert workflow](expert-workbench.md), and [fixed engineering reference](v0.9-runtime-reference.md).
- [v0.8 release notes](releases/v0.8.0.md), [validation scope](validation-v0.8.md), [fixed engineering reference](v0.8-runtime-reference.md), and [research decisions](v0.8-research-sources.md).
- [v0.7 release notes](releases/v0.7.0.md), [validation scope](validation-v0.7.md), [linked-case evaluation](linked-evaluation.md), and [v0.7 research decisions](v0.7-research-sources.md).
- [v0.6 release notes](releases/v0.6.0.md), [validation scope](validation-v0.6.md), [guided UI workflows](ui-workflows.md), and [generated-answer reference protocol](generation-suite-reference-validation.md).
- [Task suites](evaluation-suites.md), [prompt formats](prompt-formats.md), and [v0.6 research decisions](v0.6-research-sources.md).
- [v0.6 recovery disclosure and evidence reconstruction](v0.6-recovery.md): unavailable original details, retained incomplete attempt02, completed hosted attempt03 and exact numerical/raw artifact identities.
- [Evaluation](evaluation.md), [multiple-choice evaluation](multiple-choice.md), [constrained editing](editing.md), [campaigns](campaigns.md), and [fixed-condition replication](replication.md).
- [Interpretability](interpretability.md), [external SAEs](sae-adapters.md), [semantic hypotheses](semantic-validation.md), and [framework alignment](framework-alignment.md).
- [Research roadmap](research-roadmap.md), [research notes](research-notes.md), and [v0.5 source review](v0.5-research-sources.md).

The published v0.9.0 package includes a wheel, source archive, `SHA256SUMS.txt` and `neural_weight_lab-0.9.0-reference-evidence.zip`. The evidence asset retains three original hosted engineering ZIPs with exact digests and attribution. Model weights and caches are excluded. Earlier releases separately retain their original artifacts, while their immutable numerical bundles and historical source identities remain in the source distribution. See the [v0.9 protocol](v0.9-runtime-reference.md), [linked-reference archive](linked-reference-validation.md#public-raw-artifacts-and-durable-release-copy) and [v0.6 recovery record](v0.6-recovery.md#public-raw-artifacts-and-attribution).

Historical [v0.5 validation](validation-v0.5.md) and [Qwen/ARC conditional-choice study](multimodel-reference-validation.md) retain their original 23/32 unchanged result on different questions and a different scoring protocol. The [v0.4 validation](validation-v0.4.md), [SmolLM2 replication](replication-reference-validation.md), [semantic-hypothesis study](semantic-reference-validation.md), [framework comparison](framework-alignment-reference-validation.md), [v0.3 validation](validation-v0.3.md), and [v0.2 real-model study](real-model-validation.md) also remain bound to their recorded source versions. Negative outcomes stay visible; old measurements are not silently relabeled as current-code evidence.

## What the interface supports

1. **Weight browsing** — Choose actual MoE layers, experts and components for supported layouts, or browse tensors directly. Inspect dtype/shape/size and view two-dimensional slices and heatmaps. Leading axes of higher-dimensional tensors are flattened into rows. Statistics describe the current window.
2. **Numerical editing** — Preview one value or a percentage change to the displayed window, then apply separately. Server-computed previews show actual dtype rounding and are bound to the session, revision and exact request. Undo/Redo restores a complete change group. Advanced immediate add, scale and zero controls remain available.
3. **Sensitivity** — Specify a prompt, target output, weight coordinate, and perturbation. Compare the `gradient × effective_delta` prediction with the measured score change after intervention.
4. **Compare** — Choose one dataset, a fixed task suite, or multiple-choice likelihood. Enter structured rows or import files; optionally set native chat formatting for generation evaluation. Related inputs can use explicit case IDs and a joint case interval. Suites show equal-task normalized exact match, regressions and uncertainty, and retain completed tasks if interrupted. Task/group names are user labels, not automatically identified coding or mathematical abilities.
5. **Candidate search** — Find coordinates with large absolute gradients of the mean evaluation score in the selected tensor. Select a candidate to continue with a real intervention experiment.
6. **Ablation / activations** — Compare the effects of temporarily zeroing a region and collect activation statistics using actual forward hooks. The model is restored after the experiment.
7. **Numerical SVD** — Compute singular values, energy fractions, and reconstruction errors for small matrices. SVD is not a semantic decomposition or an implementation of VPD.
8. **Constrained edit proposals** — Project the target-example gradient into the null space of preservation-example score gradients. Reevaluate target and preservation examples before applying the proposal. Apply it as one atomic change only within the same model session and revision.
9. **Patches and checkpoints** — Sparse JSON patches that verify the source with SHA-256, change history, and export of a new checkpoint to a separate path.
10. **Experiment records** — Save inputs, results, timestamps, sessions, revisions, source fingerprints, and exact weight-change snapshots locally.

The v0.1 intervention workflows remain for compatibility. Use **Guided edit** to include preservation and held-out checks before applying a proposal. The measured proposals from the original `optimize` and the condition-passing proposals from the new `guarded_optimize` are distinct.

### Your first experiment

1. Start with `--demo` or click the demo button.
2. Open **Weights**, select `head.weight`, then choose **Analyze this weight**.
3. Enter prompt `hello` and target string ` world`. **The leading space is part of the data.**
4. Open the candidate-search tool and select a measured coordinate.
5. Run sensitivity analysis with a perturbation of `0.01`.
6. Compare the prediction with the measurement, then apply the weight change. Use Undo to check whether the original output returns.

The demo is a **character MLP with 11,669 parameters**, trained to memorize the supplied short synthetic sentences. Its examples overlap with its training data. Correct predictions do not demonstrate language, coding, or arithmetic ability. For real LLM research, prepare an evaluation set excluded from training/editing and a separate preservation set.

### Run an independent evaluation from a file

`examples/holdout-demo.jsonl` demonstrates the file format and execution; it is not a benchmark established to be independent of pretraining. For real data, include `id`, `prompt`, `target`, and `split` on each row, and group alternative correct answers in an `answers` array. Repeated normalized prompts across rows are rejected.

```bash
nwl validate-dataset examples/holdout-demo.jsonl
nwl evaluate --model models/tiny-demo --dataset examples/holdout-demo.jsonl --split holdout --output evaluation.json
```

To evaluate current edits from the CLI, add `--patch weight-patch.json`. The report includes the dataset, execution protocol, actual scores, and exact weight patch; existing output files are not overwritten. Accuracy/F1 range from 0 to 1 and are distinct from log-probability changes. Bootstrap intervals estimate sample uncertainty; they do not prove data independence or global preservation.

### Compare a fixed suite of generated-answer tasks

In **Compare effects**, choose **Task suite**, add named tasks and their answer
rows, then validate and run. Prompt-format and decoding settings remain in a
collapsed section for each task. The suite prepares every task before measuring
the source checkpoint and current cumulative edits; it never chooses or applies
a winning edit.

```bash
nwl validate-suite examples/evaluation-suite-demo.json
nwl evaluate-suite --model models/tiny-demo --suite examples/evaluation-suite-demo.json --output suite-report.json
```

When several tasks contain forms of the same underlying question or subject,
declare that relationship before measuring:

1. Open **Task suite → Related inputs** and select **Related inputs · paired cases**.
2. Give each selected example a stable ID and assign the same **Case ID** to its
   corresponding row in every task. Every case needs exactly one row per task;
   every selected row needs one case. The editor does not infer these links.
3. Choose **Check tasks and overlap**, then **Compare original and edited**.
   Inspect the case count separately from answer pairs and expand **Linked case
   outcomes** for regressions. Open the answer disclosures for exact strings,
   expected references, generated-token counts and stopping reasons. **Download task setup** is inside the JSON disclosure.

Independent tasks remain the default. The linked mode resamples complete cases
jointly across the fixed tasks. Correctness consistency includes all-wrong
cases and does not establish truth or semantic agreement. See the
[linked-suite contract and runnable example](linked-evaluation.md).

For a local chat model, a single-dataset example is:

```bash
nwl evaluate --model /path/to/local/chat-model --dataset answers.json --prompt-format chat --max-new-tokens 16 --output chat-report.json
```

Set `prompt_format` on each suite task that should use chat formatting. Mixed
raw/chat tasks are supported. Raw mode remains the default; the character demo has no native chat
template. Named templates and an explicitly supported thinking option are
available in advanced settings. A failed or cancelled suite keeps completed
task evidence and reports no aggregate. A failed journal write does not erase
completed evidence returned by the running job or CLI. See the [suite contract](evaluation-suites.md)
and [formatting contract](prompt-formats.md).

You can optionally connect to the actual EleutherAI `lm-evaluation-harness`.

```bash
python -m pip install -e ".[evaluation]"
```

Python's `create_lm_eval_adapter(runtime)` creates an actual `lm_eval.api.model.LM` implementation using the current workspace weights. Supported requests are `loglikelihood`, `loglikelihood_rolling`, and greedy `generate_until`. Editing after adapter creation requires a new adapter. The application does not automatically download external datasets or execute generated code. See the [installation, invocation, and validation scope](evaluation.md).

### Run multiple-choice evaluation and cumulative editing

```bash
nwl validate-choices examples/multiple-choice-demo.json
nwl evaluate-choices --model models/tiny-demo --dataset examples/multiple-choice-demo.json --normalization sum --output choices-report.json
nwl validate-campaign examples/edit-campaign-demo.json
nwl campaign --model models/tiny-demo --plan examples/edit-campaign-demo.json --output campaign-report.json
```

These examples check format and functionality. `campaign` is a **proposal-generation command** that preserves the initial edit state. In the UI's cumulative-editing screen, an accepted proposal can be applied at the current revision as one change and undone. Reusing final-audit data does not create a new independent audit. The UI's reuse annotation covers only the bounded records retained in the same workspace.

To convert an already downloaded official ARC Parquet file, use `nwl prepare-arc /path/to/test-00000-of-00001.parquet --config ARC-Easy --source-split test --limit 64 --seed 1729 --output arc64.json`. Parquet requires `pyarrow`. For external SAEs, use the UI's **External SAE** screen or `nwl import-sae --help`. Source paths imported through the application must be inside the configured models directory.

### Replicate fixed conditions and test a semantic hypothesis

```bash
nwl validate-replication examples/replication-demo.json
nwl replicate --model models/tiny-demo --plan examples/replication-demo.json --output replication-report.json
nwl validate-semantics --model models/tiny-demo --sae .nwl/sae/ARTIFACT_ID --examples examples/semantic-validation-demo.json --feature-index 0 --hypothesis "A declared greeting hypothesis" --max-delta-l2 64 --output semantic-report.json
```

Train or import the SAE first, then substitute its actual directory. The semantic demo's norm bound is an explicit scale-dependent example, not a guarantee of harmlessness. The library default is 4; the supplied small trained SAE requires a larger declared bound. A changed model revision requires a matching artifact. These commands do not overwrite outputs or apply an automatically chosen winning cell.

Independent framework comparison has a separate optional environment because its historical reference needs pinned NumPy/SciPy/PyArrow compatibility. Use Python 3.12 and install CPU PyTorch before the extra:

```bash
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[alignment]"
NWL_MAX_RUNTIME_PARAMETERS=160000000 nwl verify-framework --model /path/to/local/gpt2 --examples /path/to/prompt-target-pairs.json --profiles raw legacy_centered --output alignment-report.json
```

The examples file is a JSON array of `{"prompt": "The sky is", "target": " blue"}` objects. BOS is explicitly enabled. Standard application commands do not download the reference model or SAE. See [framework alignment](framework-alignment.md) for supported configurations, bounds and reproduction instructions. Installing the core or research extra alone does not install TransformerLens.

## Interpreting evaluation scores

The original intervention workflows and editing objective use the **mean log probability of the tokens in the target string**. Values closer to 0 assign higher probability to that string. Multiple examples are aggregated by averaging their per-example means. The v0.2 separate evaluation also reports free-generation accuracy and F1 as distinct metrics.

- `actual_change` is the measured change on a particular example. It is not an accuracy change in percentage points.
- `predicted_change` is a first-order approximation at the current point. Larger edits may produce larger errors.
- `effective_delta` accounts for rounding to the file dtype. A small requested BF16 change may round to zero.
- Maintaining preservation-example scores does not guarantee preservation of every output or other abilities.
- Generated-answer exact match checks the complete completion against the declared answer alternatives. An otherwise correct label followed by extra explanation can fail a strict short-answer task. Fix the output format, alternatives and decoding budget before evaluation; inspect the actual completion before interpreting a mismatch as a loss of factual knowledge.
- Existing interventions tokenize prompts and targets separately. The new multiple-choice evaluation validates jointly tokenized boundaries and conditional loglikelihood sums. These are different scoring protocols. Do not compare absolute scores across different tokenizers/models as a general performance metric.

See [analysis design](architecture.md) for equations, measurement scope, and reproduction procedures, and the [research roadmap](research-roadmap.md) for implementation boundaries across the nine goals.

## Memory and default limits

File browsing uses mmap and partial reads. Inference and backpropagation require
loading the model into memory. **The reference runtime executes in float32 by
default and uses float64 for the entire model if it contains an F64 tensor.**
Edits and standard interventions round to the original file dtype. Weight Atlas
reductions round to the execution dtype, which lets a reference run test smaller
changes in an F16 or BF16 checkpoint. Results can differ across execution
precisions. Memory use depends on model size, compute dtype and context length.

| Item | Current default |
|---|---:|
| Stored elements in the execution checkpoint, including buffers | 100,000,000 |
| Gradient analysis of a selected tensor | 4,194,304 elements |
| SVD matrix | 262,144 elements |
| Research sequence | At most 512 tokens, within the model context |
| Weight Atlas | Up to 128 prompts per scan, each with at most 256 prompt and target tokens combined |
| Window viewed or changed in one operation | 65,536 cells |
| Sparse overlay / Undo storage | At most 250,000 cells each |
| Change groups in Undo history | At most 1,000 |
| Maximum elements when reading an entire tensor as an array | 100,000,000 elements |
| One constrained edit proposal | At most 4,096 coordinates |
| One generation | At most 128 tokens; input plus output must fit the research sequence limit |
| Dataset / evaluation of one split | At most 1,024 / 256 examples |
| Paired bootstrap | At most 5,000 resamples |
| SAE training/evaluation | 64 examples each, 256 features, 1,000 steps, and module width at most 4,096 |
| External SAE conversion | At most 65,536 features, 32,000,000 encoder coordinates, and a 256 MiB file |
| Multiple-choice candidates | 2–8 per question; 2 MiB dataset |
| Cumulative editing plan | At most 8 steps, 16,384 total requested coordinates, and a 256 KiB plan |
| Replication study | At most 12 cells, 32,768 requested coordinates, 2 MiB plan, 8 MiB report, and 64 MiB selected-tensor/gradient snapshots |
| Semantic hypothesis | 8–64 balanced discovery/holdout examples; library norm bound 4 by default, UI demo bound 64; explicit controls and actual norms |
| Framework alignment | CPU F32 GPT-2, at most 160M executable parameters, 1–8 examples, 64 tokens each and 256 in total; requires a sufficient generic runtime cap |
| Research queue / retained job states | At most 8 active jobs including the running job / the latest 64 jobs |

The execution model limit is configurable through `NWL_MAX_RUNTIME_PARAMETERS`. Raising it does not automatically increase other tensor or sequence limits. Undo storage counts each recorded change even when the same cell is edited repeatedly. On reaching the history limit, export a new checkpoint and reopen it to continue. GPU performance has not been measured in this repository.

```bash
NWL_DEVICE=cuda NWL_MAX_RUNTIME_PARAMETERS=500000000 nwl serve --models-dir ./models
```

PowerShell:

```powershell
$env:NWL_DEVICE = "cuda"
$env:NWL_MAX_RUNTIME_PARAMETERS = "500000000"
.\.venv\Scripts\nwl.exe serve --models-dir "D:\Models"
```

`NWL_DEVICE` supports `auto` (CUDA when available, otherwise CPU), `cpu`, `cuda`, `cuda:N`, and `mps`. Start with a small checkpoint and check actual memory use.

Setting `NWL_MEMORY_BUDGET_MB` enables preflight checks against planned allocations for known parameter/analysis buffers. This estimate excludes some activations, allocator overhead, and loading intermediates, so it is not a peak RAM/VRAM bound. Resource calculations and GPU validation scope are described in the [editing documentation](editing.md).

## Storage and reproducibility

```text
.nwl/
  exact/         Resumable finite intervention ranges and paired full forwards
  atlases/       Completed example scores and saved direct measurements
  exports/       Newly exported checkpoints
  experiments/   Experiment inputs, results, revisions, and fingerprints
  snapshots/     Verifiable weight patches for each experiment
  sae/           SAE weights and manifests bound to model, layer, and revision
```

- Opening, editing, and experimenting do not modify the source weights.
- The edit overlay and Undo history live in memory. **Save a patch or a new checkpoint before closing the application or opening another model.**
- Experiment records and weight snapshots persist on disk. Experiment JSON from the UI includes the snapshot identifier. Retrieve the patch at `/api/snapshots/{weight_snapshot_sha256}`.
- If source files change externally, the application requires reopening them before continuing.
- Routine reads check file stat changes. On Windows, `ctime` may be creation time, so patch creation/verification and checkpoint export rehash file contents once a session has computed its source fingerprint. This adds reading time for large models. Do not modify source files concurrently in another program.
- Checkpoints can only be exported to a different path; existing destinations are never overwritten.
- Directory exports also copy supported config/tokenizer files. Exporting a single `.safetensors` file saves weights only; sharded checkpoints must be exported as directories.
- Generated working model/experiment files and credentials are not included in Git. Documentation contains reproducible synthetic examples and validation results for selected public models.
- Research job states exist only for the server session. Successful records, patches, and SAE artifacts persist on disk; failed/cancelled replication and task-suite reports are also journaled when persistence succeeds. A journal failure leaves measured evidence in the current job with an explicit unconfirmed status. Compact journals use the same 16 MiB total-record limit as the reader. Cancellation completes after temporary interventions have been restored.

## Development and verification

```bash
python -m pip install -e ".[research,dev]"
ruff check .
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
npm ci --prefix tests/ui
npm test --prefix tests/ui
python -m build
python scripts/prepare_release.py --allow-development
```

Tests use real SafeTensors files, the offline demo, and locally generated checkpoints from eleven native causal architectures. They compare independent model scores and gradients with finite differences, and check restoration after intervention errors, BF16 rounding, chunked synchronization, sharded export, unchanged source files, path traversal, and stale revisions. These small fixtures validate runtime integration; separate public-checkpoint measurements document actual pretrained-model execution.

After startup, open the [API documentation](http://127.0.0.1:8765/docs).
API write requests must include the local token returned by `/api/state` in
the `X-NWL-Token` header. This token is specific to the workbench session.
The [API example](../examples/api_session.py) uses only the standard library.

See the [UI integration instructions](../tests/ui/README.md) for the real-backend
DOM and rendered-browser suites. Historical [v0.8](validation-v0.8.md),
[v0.7](validation-v0.7.md), [v0.6](validation-v0.6.md), [v0.5](validation-v0.5.md),
[v0.4](validation-v0.4.md), [v0.3](validation-v0.3.md), and [v0.2](validation.md)
records retain their source identities. Optional harness and framework jobs
execute with their separate dependencies. A core-only run records their tests
as skipped when those dependencies are absent.

## Operational boundaries

The default server binds to `127.0.0.1` for use by the person running it.
Keep the workbench on a trusted local machine. Model execution uses
`trust_remote_code=False` and `local_files_only=True`. The Model library
contacts Hugging Face during explicitly initiated search, review, or download
operations. The assistant contacts the provider shown in the request preview
when you choose **Send**. See [the assistant's data and credential controls](ai-assistant.md)
and [the MCP connection and edit settings](mcp.md).

## Project structure

| File | Responsibility |
|---|---|
| `neural_weight_lab/tensors.py` | Format validation, mmap, overlay, patches, Undo/Redo, export |
| `neural_weight_lab/runtime.py` | Model execution, autograd, interventions, SVD, constrained proposals |
| `neural_weight_lab/hub_api.py` | Model search, download plans, managed library and restore |
| `neural_weight_lab/import_api.py`, `conversion_io.py` | Checkpoint conversion jobs and bounded SafeTensors I/O |
| `neural_weight_lab/studio_readout.py`, `studio_inner.py`, `studio_replay.py` | Prompt readouts, internal candidates, and reversible scalar checks |
| `neural_weight_lab/assistant_api.py`, `mcp_server.py` | Optional assistant requests and local MCP tool access |
| `neural_weight_lab/evaluation.py`, `lm_eval_adapter.py` | Splits, metrics, source comparisons, and harness integration |
| `neural_weight_lab/multiple_choice.py`, `benchmarks.py` | Conditional candidate evaluation and pinned ARC conversion |
| `neural_weight_lab/campaigns.py` | Frozen sequential editing, preservation, retention matrices, and final audits |
| `neural_weight_lab/replication.py` | Fixed-cell study execution, shared-question aggregation and incomplete evidence |
| `neural_weight_lab/evaluation_suites.py` | Frozen generated-answer tasks, equal-task uncertainty and partial evidence |
| `neural_weight_lab/prompting.py` | Explicit native raw/chat inputs, deterministic tokenization and frozen provenance |
| `neural_weight_lab/interpretability.py` | Patching, contrastive profiles, and SAEs |
| `neural_weight_lab/semantic_validation.py` | Frozen feature hypotheses, held-out detection and controlled interventions |
| `neural_weight_lab/framework_alignment.py` | Independent pinned TransformerLens comparison with local HF GPT-2 |
| `neural_weight_lab/sae_adapters.py`, `cli_research.py` | Explicit external SAE conversion and file-based research commands |
| `neural_weight_lab/certificates.py` | Exact rational bounds for fixed affine circuits |
| `neural_weight_lab/jobs.py`, `research_api.py` | Cancellable sequential jobs and validated research APIs |
| `neural_weight_lab/app.py` | API, serialized model state, experiment journal |
| `neural_weight_lab/static/` | Local UI with no build step |
| `tests/` | Storage, numerical, runtime, and HTTP validation |
| `docs/` | Implementation scope, equations, and next research steps |

Public research repository. All rights reserved; dependency licenses remain separate.

## Repository language and history

The workbench and the main README are available in five languages. Source comments, pull requests and release notes are maintained in English. See [repository instructions](../AGENTS.md) and the [history and verification record](history-and-language.md) for the rewritten historical commits, actual reference reruns and contributor guidance.
