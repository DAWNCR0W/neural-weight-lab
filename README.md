# Neural Weight Lab

**A local research tool for reading and editing weights, then measuring their effects on a real model.**

SafeTensors editing, derivative-based sensitivity analysis, temporary intervention experiments, constrained edit proposals, and experiment records are connected in one interface. The application consists of a Python server and a static web UI, with no separate frontend build or cloud account required.

> **Scope of v0.1**: A working research workbench. It does not decode the meaning of every weight or guarantee edit outcomes and preservation of other abilities across all inputs. Analysis values shown in the interface come from actual computations; the application does not invent unverified semantic labels or performance improvements.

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

### Your first experiment

1. Start with `--demo` or click the demo button.
2. Select `head.weight`.
3. Enter prompt `hello` and target string ` world`. **The leading space is part of the data.**
4. Run candidate search and select a top coordinate.
5. Run sensitivity analysis with a perturbation of `0.01`.
6. Compare the prediction with the measurement, then apply the weight change. Use Undo to check whether the original output returns.

The demo is a **character MLP with 11,669 parameters**, trained to memorize the supplied short synthetic sentences. Its examples overlap with its training data. Correct predictions do not demonstrate language, coding, or arithmetic ability. For real LLM research, prepare an evaluation set excluded from training/editing and a separate preservation set.

## Interpreting evaluation scores

The score is the **mean log probability of the tokens in the target string**. Values closer to 0 assign higher probability to that string. Across multiple examples, the application averages the per-example means.

- `actual_change` is the measured change on a particular example. It is not an accuracy change in percentage points.
- `predicted_change` is a first-order approximation at the current point. Larger edits may produce larger errors.
- `effective_delta` accounts for rounding to the file dtype. A small requested BF16 change may round to zero.
- Maintaining preservation-example scores does not guarantee preservation of every output or other abilities.
- Prompts and targets are tokenized separately. Do not compare absolute scores across different tokenizers/models as a general performance metric.

See [analysis design](docs/architecture.md) for equations, measurement scope, and reproduction procedures, and the [research roadmap](docs/research-roadmap.md) for implementation boundaries across the nine goals.

## Memory and default limits

File browsing uses mmap and partial reads. Inference and backpropagation require loading the model into memory. **The reference runtime executes in float32 by default; if the checkpoint contains any F64 tensor, the entire model executes in float64.** F16/BF16 storage values are read as float32, while edit and intervention values are rounded to the original file dtype. Numerical results are therefore not guaranteed to match a conventional F16/BF16 inference engine exactly. Memory use depends on model size, compute dtype, and context length, whether or not a GPU is available.

| Item | v0.1 default |
|---|---:|
| Checkpoint parameter count for model execution | 100,000,000 |
| Gradient analysis of a selected tensor | 4,194,304 elements |
| SVD matrix | 262,144 elements |
| Research sequence | At most 512 tokens, within the model context |
| Window viewed or changed in one operation | 65,536 cells |
| Sparse overlay / Undo storage | At most 250,000 cells each |
| Change groups in Undo history | At most 1,000 |
| Maximum elements when reading an entire tensor as an array | 100,000,000 elements |
| One constrained edit proposal | At most 4,096 coordinates |
| One generation | At most 128 tokens; input plus output must fit the research sequence limit |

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

## Storage and reproducibility

```text
.nwl/
  exports/       Newly exported checkpoints
  experiments/   Experiment inputs, results, revisions, and fingerprints
  snapshots/     Verifiable weight patches for each experiment
```

- Opening, editing, and experimenting do not modify the source weights.
- The edit overlay and Undo history live in memory. **Save a patch or a new checkpoint before closing the application or opening another model.**
- Experiment records and weight snapshots persist on disk. Experiment JSON from the UI includes the snapshot identifier. Retrieve the patch at `/api/snapshots/{weight_snapshot_sha256}`.
- If source files change externally, the application requires reopening them before continuing.
- Routine reads check file stat changes. On Windows, `ctime` may be creation time, so patch creation/verification and checkpoint export rehash file contents once a session has computed its source fingerprint. This adds reading time for large models. Do not modify source files concurrently in another program.
- Checkpoints can only be exported to a different path; existing destinations are never overwritten.
- Directory exports also copy supported config/tokenizer files. Exporting a single `.safetensors` file saves weights only; sharded checkpoints must be exported as directories.
- Model files, experiment prompts, generated outputs, and tokens are not included in Git.

## Development and verification

```bash
python -m pip install -e ".[research,dev]"
ruff check .
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
python -m pip wheel . --no-deps --wheel-dir dist
```

Tests use real SafeTensors files, the offline demo, and locally generated GPT-2 checkpoints. They compare gradients with central finite differences and check restoration after intervention errors, BF16 rounding, sharded export, unchanged source files, path traversal, and stale revisions. The GPT-2 fixture is a small model for validating runtime integration, not a quality benchmark.

After startup, API documentation is available at http://127.0.0.1:8765/docs. API write requests must include the token returned by `/api/state` in the `X-NWL-Token` header. The [API example](examples/api_session.py) uses only the standard library.

See the [validation record](docs/validation.md) for the initial version's actual test results and unverified environments. See the [separate instructions](tests/ui/README.md) for UI integration checks.

## Operational boundaries

The default server command binds only to `127.0.0.1`. User accounts, remote authentication, and multi-user isolation are not implemented. This is a local research application that must not be exposed directly to the internet. Model execution uses `trust_remote_code=False` and `local_files_only=True`.

## Project structure

| File | Responsibility |
|---|---|
| `neural_weight_lab/tensors.py` | Format validation, mmap, overlay, patches, Undo/Redo, export |
| `neural_weight_lab/runtime.py` | Model execution, autograd, interventions, SVD, constrained proposals |
| `neural_weight_lab/app.py` | API, serialized model state, experiment journal |
| `neural_weight_lab/static/` | Local UI with no build step |
| `tests/` | Storage, numerical, runtime, and HTTP validation |
| `docs/` | Implementation scope, equations, and next research steps |

Private research project. All rights reserved; dependency licenses remain separate.
