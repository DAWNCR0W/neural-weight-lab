# Neural Weight Lab

**A local research tool for reading and editing weights, then measuring their effects on a real model.**

SafeTensors editing, actual performance comparisons, activation patching, sparse autoencoders (SAEs), constrained edit proposals, and experiment records are connected in one interface. The application consists of a Python server and a static web UI, with no separate frontend build or cloud account required.

> **Scope of v0.3.0**: A research workbench connecting weight editing, public-data evaluation, measurement of cumulative-edit interference, and explicit external SAE conversion. It does not decode the meaning of every weight or guarantee preservation of other abilities across all inputs. Analysis values shown in the interface come from actual computations; the application does not invent unverified semantic labels or performance improvements.

## New research workflows in v0.3

| Research question | New functionality | Interpretation scope |
|---|---|---|
| Do answers to real multiple-choice questions improve? | Conditional candidate loglikelihood, summed/character/token-normalized scores, accuracy, gold margin, answer changes, and paired bootstrap | Results for the model revision and fixed dataset, preprocessing, and normalization |
| Do later edits forget earlier successes? | Frozen campaigns of at most 8 steps, previous-target score matrices, cumulative preservation checks, and a final audit of the last candidate | Interference on the supplied finite sample; no search retries after seeing the final audit |
| Can a public SAE be inspected directly? | Explicit SAELens standard/ReLU F32 conversion, provenance/weight hashes, formula parity, reconstruction/output changes, and residual-preserving interventions | Restricted formats and shape checks for the user-declared module; training overlap and equivalence to the original framework are separate questions |

The ARC importer records the official revision and selection seed. It distinguishes scientifically different choices such as `Rr`/`rr` and `mW`/`MW`, and rejects candidates with identical actual token sequences. Ordinary application commands do not automatically download models or benchmarks.

[Multiple-choice evaluation and ARC import](docs/multiple-choice.md) · [Cumulative editing](docs/campaigns.md) · [External SAEs](docs/sae-adapters.md) · [v0.3 validation](docs/validation-v0.3.md) · [Release notes](docs/releases/v0.3.0.md)

Reproduction scripts verify SHA-256 hashes of pinned public files and accompany actual measurement records. The [ARC subset and SmolLM2 editing campaign](docs/arc-reference-validation.md) and [GPT-2 with a public SAE](docs/external-sae-reference-validation.md) document successes, rejections, side effects, and scope. These are not full official ARC scores or formal SAEBench results.

## Existing research workflows

Open **Research protocols** in the left navigation. Long-running jobs are queued sequentially, bound to the current model session and revision, and can be cancelled.

| Research question | Working functionality | Scope to check |
|---|---|---|
| Do edits increase the number of correct answers? | Validate JSON/JSONL splits → compare source/current greedy accuracy, F1, and log probabilities → paired bootstrap intervals | Results depend on the supplied data and scoring rules |
| Can averages hide side effects? | Worst per-example/per-group changes and comparison of the entire cumulative overlay with the source | No guarantee for abilities not evaluated |
| Which internal locations affect the result? | Patch prompt-only activations from a clean input into a contrasting input | Causal effects for the specified corruption, locations, and score |
| Do feature candidates recur on other inputs? | Select candidates by discovery-label association → measure holdout association and actual removal effects | Meanings remain hypotheses to validate |
| Can sparse activation features be learned? | Actually train a ReLU SAE, save SafeTensors, measure reconstruction/behavior on separate data, and intervene on features | Small reference SAE; external conversion has a separate explicit standard/ReLU contract |
| Can selected directions in large tensors be examined? | Directional derivatives, curvature, and measurements for at most 4,096 coordinates without a full gradient | Memory for executing the full model is still required |
| Can proposals with large side effects be rejected? | Dtype-aware trust radius, backtracking, per-example preservation limits, and one separate validation check | Apply only proposals that pass; empirical conditions on finite samples |
| Can an exact statement be proved for a small circuit? | Rational interval bounds for the built-in demo's fixed activation and final linear layer | Exact-real affine circuit only; not a proof for the full floating-point model |

[Changelog](CHANGELOG.md) · [Evaluation protocol](docs/evaluation.md) · [Interpretability experiments](docs/interpretability.md) · [Editing and bound equations](docs/editing.md) · [Research basis](docs/research-notes.md) · [Roadmap](docs/research-roadmap.md)

v0.2 also executed generation, edit comparison, directional analysis, patching, and SAE workflows on CPU with the public pretrained **SmolLM2-135M-Instruct** model. In that run, improved log probability did not improve accuracy, and the small SAE's holdout reconstruction was poor. The pinned revision, measurements, restoration checks, and reproduction code are preserved in the [v0.2 real-model validation record](docs/real-model-validation.md).

## Quick start

Python 3.10 or later. Python 3.11 or 3.12 is recommended.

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

Select a checkpoint from the model list or enter a path relative to the configured models directory. Place previously downloaded files in that directory. The application does not sign in to Hugging Face or download models.

| File/model | Browsing and editing | Execution and analysis |
|---|---|---|
| Single `.safetensors` file | Supported | Requires a complete checkpoint, execution configuration, and tokenizer |
| Sharded SafeTensors checkpoint + index | Supported | Requires a supported local Transformers causal LM |
| F16, BF16, F32, F64 | Inspect, edit, and export | Subject to runtime limits |
| Integer and BOOL tensors | Inspect | No editing or differentiation |
| Unquantized MLX SafeTensors | Browse and edit standard dtypes | MLX execution engine not implemented |
| GGUF, packed 4/8-bit, Float8 | Unsupported | Unsupported |
| Pickle `.bin` / `.pt` / remote model code | Never loaded | Never loaded |

Running a pretrained model requires `config.json`, tokenizer files, and the complete SafeTensors checkpoint. **For execution and analysis, open a checkpoint directory containing all files for one model.** For a sharded model, open the checkpoint directory rather than an individual shard. Even when an architecture is unsupported, standard SafeTensors weight browsing remains available. If multiple names sharing the same parameter are stored separately in the checkpoint, interventions on that parameter require a checkpoint with the duplicate storage resolved.

## What the interface supports

1. **Weight browsing** — Search names, inspect dtype/shape/size, and view two-dimensional slices and heatmaps. Leading axes of higher-dimensional tensors are flattened into rows. Statistics describe the currently visible window.
2. **Numerical editing** — Set a cell value directly, or add, scale, or zero a selected region. Stored values are rounded to the actual dtype. Supports Undo/Redo per change group and revision conflict checks.
3. **Sensitivity** — Specify a prompt, target output, weight coordinate, and perturbation. Compare the `gradient × effective_delta` prediction with the measured score change after intervention.
4. **Evaluation** — Measure target-token log probabilities on a JSON example set. Groups are user-supplied names, not automatically identified coding or mathematical abilities.
5. **Candidate search** — Find coordinates with large absolute gradients of the mean evaluation score in the selected tensor. Select a candidate to continue with a real intervention experiment.
6. **Ablation / activations** — Compare the effects of temporarily zeroing a region and collect activation statistics using actual forward hooks. The model is restored after the experiment.
7. **Numerical SVD** — Compute singular values, energy fractions, and reconstruction errors for small matrices. SVD is not a semantic decomposition or an implementation of VPD.
8. **Constrained edit proposals** — Project the target-example gradient into the null space of preservation-example score gradients. Reevaluate target and preservation examples before applying the proposal. Apply it as one atomic change only within the same model session and revision.
9. **Patches and checkpoints** — Sparse JSON patches that verify the source with SHA-256, change history, and export of a new checkpoint to a separate path.
10. **Experiment records** — Save inputs, results, timestamps, sessions, revisions, source fingerprints, and exact weight-change snapshots locally.

The v0.1 intervention workflows remain for compatibility. Use **Research protocols → Validated editing** to include checks before applying a proposal. The measured proposals from the original `optimize` and the condition-passing proposals from the new `guarded_optimize` are distinct.

### Your first experiment

1. Start with `--demo` or click the demo button.
2. Select `head.weight`.
3. Enter prompt `hello` and target string ` world`. **The leading space is part of the data.**
4. Run candidate search and select a top coordinate.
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

You can optionally connect to the actual EleutherAI `lm-evaluation-harness`.

```bash
python -m pip install -e ".[evaluation]"
```

Python's `create_lm_eval_adapter(runtime)` creates an actual `lm_eval.api.model.LM` implementation using the current workspace weights. Supported requests are `loglikelihood`, `loglikelihood_rolling`, and greedy `generate_until`. Editing after adapter creation requires a new adapter. The application does not automatically download external datasets or execute generated code. See the [installation, invocation, and validation scope](docs/evaluation.md).

### Run multiple-choice evaluation and cumulative editing

```bash
nwl validate-choices examples/multiple-choice-demo.json
nwl evaluate-choices --model models/tiny-demo --dataset examples/multiple-choice-demo.json --normalization sum --output choices-report.json
nwl validate-campaign examples/edit-campaign-demo.json
nwl campaign --model models/tiny-demo --plan examples/edit-campaign-demo.json --output campaign-report.json
```

These examples check format and functionality. `campaign` is a **proposal-generation command** that preserves the initial edit state. In the UI's cumulative-editing screen, an accepted proposal can be applied at the current revision as one change and undone. Reusing final-audit data does not create a new independent audit. The UI's reuse annotation covers only the bounded records retained in the same workspace.

To convert an already downloaded official ARC Parquet file, use `nwl prepare-arc /path/to/test-00000-of-00001.parquet --config ARC-Easy --source-split test --limit 64 --seed 1729 --output arc64.json`. Parquet requires `pyarrow`. For external SAEs, use the UI's **External SAE** screen or `nwl import-sae --help`. Source paths imported through the application must be inside the configured models directory.

## Interpreting evaluation scores

The original intervention workflows and editing objective use the **mean log probability of the tokens in the target string**. Values closer to 0 assign higher probability to that string. Multiple examples are aggregated by averaging their per-example means. The v0.2 separate evaluation also reports free-generation accuracy and F1 as distinct metrics.

- `actual_change` is the measured change on a particular example. It is not an accuracy change in percentage points.
- `predicted_change` is a first-order approximation at the current point. Larger edits may produce larger errors.
- `effective_delta` accounts for rounding to the file dtype. A small requested BF16 change may round to zero.
- Maintaining preservation-example scores does not guarantee preservation of every output or other abilities.
- Existing interventions tokenize prompts and targets separately. The new multiple-choice evaluation validates jointly tokenized boundaries and conditional loglikelihood sums. These are different scoring protocols. Do not compare absolute scores across different tokenizers/models as a general performance metric.

See [analysis design](docs/architecture.md) for equations, measurement scope, and reproduction procedures, and the [research roadmap](docs/research-roadmap.md) for implementation boundaries across the nine goals.

## Memory and default limits

File browsing uses mmap and partial reads. Inference and backpropagation require loading the model into memory. **The reference runtime executes in float32 by default; if the checkpoint contains any F64 tensor, the entire model executes in float64.** F16/BF16 storage values are read as float32, while edit and intervention values are rounded to the original file dtype. Numerical results are therefore not guaranteed to match a conventional F16/BF16 inference engine exactly. Memory use depends on model size, compute dtype, and context length, whether or not a GPU is available.

| Item | v0.3 default |
|---|---:|
| Stored elements in the execution checkpoint, including buffers | 100,000,000 |
| Gradient analysis of a selected tensor | 4,194,304 elements |
| SVD matrix | 262,144 elements |
| Research sequence | At most 512 tokens, within the model context |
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

Setting `NWL_MEMORY_BUDGET_MB` enables preflight checks against planned allocations for known parameter/analysis buffers. This estimate excludes some activations, allocator overhead, and loading intermediates, so it is not a peak RAM/VRAM bound. Resource calculations and GPU validation scope are described in the [editing documentation](docs/editing.md).

## Storage and reproducibility

```text
.nwl/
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
- Research job states exist only for the server session. Successful experiment records, patches, and SAE artifacts persist on disk. Cancellation completes after the current operation finishes and temporary interventions have been restored.

## Development and verification

```bash
python -m pip install -e ".[research,dev]"
ruff check .
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
python -m build
```

Tests use real SafeTensors files, the offline demo, and locally generated GPT-2 checkpoints. They compare gradients with central finite differences and check restoration after intervention errors, BF16 rounding, sharded export, unchanged source files, path traversal, and stale revisions. The GPT-2 fixture is a small model for validating runtime integration, not a quality benchmark.

After startup, API documentation is available at http://127.0.0.1:8765/docs. API write requests must include the token returned by `/api/state` in the `X-NWL-Token` header. The [API example](examples/api_session.py) uses only the standard library.

See the [v0.3 validation record](docs/validation-v0.3.md) for current test results and unverified environments. The [v0.2 record](docs/validation.md) and [separate UI integration instructions](tests/ui/README.md) are also available.

## Operational boundaries

The default server command binds only to `127.0.0.1`. User accounts, remote authentication, and multi-user isolation are not implemented. This is a local research application that must not be exposed directly to the internet. Model execution uses `trust_remote_code=False` and `local_files_only=True`.

## Project structure

| File | Responsibility |
|---|---|
| `neural_weight_lab/tensors.py` | Format validation, mmap, overlay, patches, Undo/Redo, export |
| `neural_weight_lab/runtime.py` | Model execution, autograd, interventions, SVD, constrained proposals |
| `neural_weight_lab/evaluation.py`, `lm_eval_adapter.py` | Splits, metrics, source comparisons, and harness integration |
| `neural_weight_lab/multiple_choice.py`, `benchmarks.py` | Conditional candidate evaluation and pinned ARC conversion |
| `neural_weight_lab/campaigns.py` | Frozen sequential editing, preservation, retention matrices, and final audits |
| `neural_weight_lab/interpretability.py` | Patching, contrastive profiles, and SAEs |
| `neural_weight_lab/sae_adapters.py`, `cli_research.py` | Explicit external SAE conversion and file-based research commands |
| `neural_weight_lab/certificates.py` | Exact rational bounds for fixed affine circuits |
| `neural_weight_lab/jobs.py`, `research_api.py` | Cancellable sequential jobs and validated research APIs |
| `neural_weight_lab/app.py` | API, serialized model state, experiment journal |
| `neural_weight_lab/static/` | Local UI with no build step |
| `tests/` | Storage, numerical, runtime, and HTTP validation |
| `docs/` | Implementation scope, equations, and next research steps |

Public research repository. All rights reserved; dependency licenses remain separate.

## Repository language and history

All repository prose, UI labels, comments, authored examples, pull-request text and release notes are maintained in English. See [repository instructions](AGENTS.md) and the [history and verification record](docs/history-and-language.md) for the rewritten historical commits, actual reference reruns and contributor guidance.
