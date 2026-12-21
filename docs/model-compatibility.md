# Model compatibility and execution checks

Neural Weight Lab separates three questions: whether the checkpoint can be
inspected, whether its metadata permits a local execution attempt, and whether
its current weights have actually completed a bounded forward pass.

Expert navigation is a separate metadata capability. The
[expert workbench](expert-workbench.md) identifies exact split-projection layouts
for Mixtral, Qwen2-MoE, Qwen3-MoE and Qwen3-Next without loading tensor values or
allocating a model. Qwen3-Next also has a separate local CPU execution and
scalar-edit fixture in the [expanded model matrix](model-families.md).
Use the execution check to verify a particular checkpoint and device.

## Check a model before opening it

The model picker can inspect local checkpoint metadata before replacing the
active model. This preview does not load a model, read tensor values, execute a
tokenizer, download files, or change the active workspace and its edits.

`POST /api/models/check` accepts a path relative to the configured models
directory. `GET /api/compatibility` describes the current workspace, including
its current revision and edits. The current report is also available under
`runtime.compatibility` in `/api/state`.

```json
{"path": "my-local-model"}
```

The report uses `nwl-model-compatibility-v1` and these states:

| Status | Meaning |
|---|---|
| `inspection_only` | At least one known condition prevents execution. Supported weight inspection, floating-point edits, and separate export remain available. |
| `ready_to_load` | Metadata checks passed. No successful model load or forward is implied. |
| `loaded` | The current revision has passed exact executable parameter binding. Check `execution_check` separately for the explicit one-token forward result. |

Each blocker includes a stable `code`, an English `message`, and an actionable
next step. Warnings describe raw-text formatting, reference precision, unknown
context limits, and families without dedicated architecture tests. Missing
configuration, tokenizer data, dependencies, unsupported architectures,
quantization, device availability, and resource settings are reported separately.
Malformed JSON and invalid resource settings produce an inspection-only report
where a workspace can still be opened.

## Run an explicit execution check

The UI's execution check submits a serialized `runtime_check` job. The Python
interface is `ResearchRuntime.verify(cancel_check=None)`; the CLI exposes the
same check:

```bash
nwl check-model /path/to/model
nwl check-model /path/to/model --load --output model-check.json
```

The metadata-only command exits successfully for an eligible checkpoint and
returns a nonzero exit status for an inspection-only report. With `--load`, it
requires the exact parameter mapping and a finite one-token forward. Output
files are created exclusively, so an existing report cannot be overwritten.

A successful check has `execution_check.status = "passed"` and
`execution_check.checked_revision` equal to the current workspace revision.
Editing or undoing weights makes that check stale; the current report returns
`execution_check: null` until another explicit check succeeds. Successful normal
inference does not silently manufacture an explicit check report. A failed or
cancelled new check is not recorded as successful. Cancellation is checked
before loading, after loading, at checkpoint synchronization chunk boundaries and after the
bounded forward; it cannot forcibly interrupt a framework construction call or
a running device kernel.

The probe uses a valid BOS/EOS token when available, or input vocabulary ID zero.
It checks the output shape and finite logits, without generating user-facing
text. It is an execution diagnostic, not a language-quality score, a benchmark,
or proof that every prompt or optional research method works. The probe rejects
existing model/global forward hooks and modules left in training mode, without
removing the caller's hooks or changing those modes. Source files, workspace
edits, revision, history, parameter values and gradient buffers remain unchanged.
The check preserves Python, NumPy and Torch CPU random states around lazy loading
and execution; already initialized CUDA random states are included in the same
restoration scope. The release's restoration tests use actual CPU execution and
do not establish GPU/MPS behavior.

## Supported scope and tested architectures

Execution requires native, text-only causal models supported by the installed
Transformers version, local tokenizer files, and complete floating-point
SafeTensors weights. **Convert models** reconstructs compatible packed weights
in a separate checkpoint. [Conversion formats and requirements](conversions.md)

Install the research and evaluation extras with **Python 3.11 or later**.
This release uses Transformers 5.27.1 and PyTorch 2.6 or later in the 2.x series.
The independent TransformerLens comparison pins a compatible environment.
When upgrading from 0.10, reinstall the extras in a fresh environment to avoid
carrying over the old Hub and tokenizer constraints. Keep earlier scientific
references in their original, separately recorded environments.

The native registry and the application's text-causal eligibility list both
must recognize a family. The legacy OpenLlama adapter uses native Llama blocks. Eligibility is deliberately distinct from successful
load validation. Families with no dedicated test have an explicit warning;
a recognized name does not establish that arbitrary checkpoints, revisions or
optional kernels are supported.

The current offline matrix covers 90 model types. Small
checkpoints verify model loading, scoring, generation, scalar edits and undo.
Some families also exercise Studio output-weight formulas or internal MLP
search. [Expanded architecture coverage](model-families.md)

The original eleven-family matrix also checks gradients and the effect of
editing routed and unrouted expert weights. Each fixture saves a small native
model and tokenizer, then reopens the checkpoint through the workbench.

| Family | Native causal class | Selected tensor in the integration check |
|---|---|---|
| GPT-2 | `GPT2LMHeadModel` | `transformer.ln_f.weight` |
| Llama, including the architecture used by SmolLM2 | `LlamaForCausalLM` | `model.norm.weight` |
| Qwen2, including Qwen2.5 | `Qwen2ForCausalLM` | `model.norm.weight` |
| Qwen3 dense | `Qwen3ForCausalLM` | `model.norm.weight` |
| Gemma 2 | `Gemma2ForCausalLM` | `model.norm.weight` |
| OPT | `OPTForCausalLM` | `model.decoder.final_layer_norm.weight` |
| GPT-NeoX | `GPTNeoXForCausalLM` | `gpt_neox.final_layer_norm.weight` |
| Phi-3 | `Phi3ForCausalLM` | `model.norm.weight` |
| Mixtral | `MixtralForCausalLM` | `model.norm.weight`, routed and unrouted expert `w2.weight` |
| Qwen2 MoE | `Qwen2MoeForCausalLM` | `model.norm.weight`, routed and unrouted expert `down_proj.weight` |
| Qwen3 MoE | `Qwen3MoeForCausalLM` | `model.norm.weight`, routed and unrouted expert `down_proj.weight` |

The original 45 compatibility and runtime-readiness tests cover this
eleven-family matrix, rejection paths, state restoration and configuration
boundaries. Separate streaming tests cover chunk bounds, scalar and empty
tensors, exact dtype conversion, noncontiguous writes, tied storage, source
and revision changes, and interrupted loads. The eleven-family checks compare
the reopened score with an independent upstream model and a measured gradient
with an actual temporary change. They verify sparse edits, undo, exact score
and source-byte restoration, bounded greedy generation, and stale execution
checks. A Qwen2 case exercises sharded SafeTensors and rejects opening one
incomplete shard for execution.

The CPU float32 fixtures validate software integration at small scale. Each
pretrained checkpoint and hardware combination requires its own tests. The
original Qwen fixtures cover dense `qwen3` and bounded conditional expert
checks for `qwen2_moe` and `qwen3_moe`. For each original MoE fixture, an
independently loaded native model identifies the active expert
for one fixed input. Its edited output projection has a measured nonzero effect;
an expert not routed for that same input has zero gradient and zero measured
effect. Both changes synchronize, undo and restore exact model values, scores,
gradient buffers, flags, random states and source bytes. The Qwen3 MoE expert
case uses a sharded checkpoint. An inactive expert for one prompt is not
globally irrelevant; these small configurations do not validate production MoE
checkpoints or expert routing across arbitrary inputs. See the release's
public-model validation records for separate pretrained evidence.

## Explicit tokenizer data and portable exports

With a generic serialized tokenizer, the runtime preserves its declared
preprocessing even when AutoTokenizer would substitute a family-specific one.
Native chat templates return the token sequence explicitly. Rendering checks
that these IDs match raw encoding of the frozen prompt.

The native tokenizer configuration can declare `tokenizer_file`, `vocab_file`,
`merges_file`, or versioned `fast_tokenizer_files`. These declarations affect
which vocabulary is actually executed. They now belong to the checkpoint
identity and to directory exports, including custom filenames.

- Declared data must be regular files directly beside `tokenizer_config.json`.
  Use a basename such as `custom-tokenizer.json`, not an absolute path, a URL,
  a subdirectory or a symlink. Windows drive paths and backslash-separated
  paths are rejected on every platform. Checkpoint inspection remains available
  when such a declaration blocks execution.
- Data extensions are `.json`, `.txt`, `.model`, `.tiktoken`, `.bpe` and
  `.vocab`; serialized and versioned tokenizer files require `.json`. Each
  declared asset has a 128 MiB limit; at most 64 versioned candidates may be
  listed. Configuration retains the 1 MiB bound. No vocabulary bytes are read
  by the metadata check.
- The runtime resolves declared basenames against the checkpoint directory
  explicitly. A file with the same name in the process working directory
  cannot silently change token IDs. Declared files enter metadata signatures
  and SHA-256 provenance; changed assets invalidate execution identity.
- Directory export preserves the exact declaration and data bytes, verifies
  their identities again before publication, and refuses an incomplete or
  changing asset set. A failed export leaves no partially published directory.
  A standalone `.safetensors` export still contains weights only.

This repairs an observed failure in which Transformers followed an absolute
`tokenizer_file` outside the checkpoint, while the workbench's provenance and
export described only the local tokenizer. Actual regression tests use two
different vocabularies and reload the exported checkpoint to verify identical
token IDs and scores. They also cover version-selected native files and
changes during loading or export. This contract concerns explicitly declared
tokenizer data; it does not add custom remote tokenizer execution.

## Precision, formatting and model state

- Reference precision is the default. F16 and BF16 checkpoint values execute
  in float32. If any source tensor is F64, the reference runtime uses float64.
  Edits are rounded to each stored tensor's original dtype in both modes.
- Start with `NWL_EXECUTION_DTYPE=native` to keep a uniform floating-point
  checkpoint in its stored dtype. Native F16 and BF16 use two bytes per stored
  floating-point value, compared with four in reference mode. Integer and
  boolean buffers are permitted alongside the uniform floating-point dtype.
  Mixed floating-point checkpoints require reference mode. The application
  detects architecture-driven dtype overrides during binding and shows the
  reference-mode fallback instead of silently exceeding the planned weight
  memory. Metadata checks, resource estimates and saved provenance record the
  selected execution policy and dtype. Individual operators may use different
  accumulation precision, so repeat comparisons in the same mode and on the
  intended device.
- Structured output is explicitly enabled in the loaded runtime configuration.
  Forward calls disable KV cache and optional attention/hidden-state output.
  This handles supported checkpoints whose saved `return_dict` setting is
  false, including nested upstream model implementations. Source configuration
  files remain untouched; provenance discloses this execution policy.
- Generation honors the model generation configuration's EOS ID or EOS list,
  falling back to model and tokenizer declarations. It uses greedy decoding.
- Inputs default to raw text. Generated-answer evaluation can explicitly use a
  locally stored native chat template, including a named template and supported
  options; other protocols consume literal supplied text. The application never
  chooses formatting implicitly. Prompt and target remain encoded separately
  for target log-probability measurements. See [prompt formats](prompt-formats.md).
- Recognized context keys include `max_position_embeddings`, `n_positions`,
  `max_seq_len`, `seq_length` and `n_ctx`; the smallest declared positive limit
  is combined with the 512-token application cap. An unknown model limit stays
  `null`, rather than being inferred from a tokenizer's large sentinel value.
  The character demo's sliding context window is reported separately.
- Basic gradient analysis restores preexisting `requires_grad` flags after
  successful or failing operations. It does not accumulate into or replace
  existing parameter gradient buffers.
- Checkpoint synchronization streams at most 1,048,576 stored values per
  transfer, applying sparse edits in each owned array. It does not materialize
  a full large embedding in NumPy. Noncontiguous executable tensors use bounded
  logical-index writes, and separately stored tied aliases are compared before
  accepting them. The general 100-million-element `read_tensor` materialization
  limit remains unchanged. A source or revision change during streaming fails
  the load; cancellation can stop at a chunk boundary. The incomplete executable
  instance is discarded while workspace edits remain available.
- Native loader errors, missing learned parameters, inconsistent separately
  stored tied weights and unexpected checkpoint tensors are not bypassed.
  A failed load discards the executable instance and retains workspace edits.
  The narrowly validated legacy GPT-2 causal-mask rule remains in place.

## Resource controls and operation limits

The default execution limit remains **100,000,000 stored scalar values**. It is
not a claim that a device can load every model below that threshold. For an
explicitly selected larger model, configure capacity before loading:

```bash
nwl check-model /path/to/model --load --device cpu \
  --max-runtime-parameters 600000000 --memory-budget-mb 4096
```

`serve` accepts the same resource flags. Corresponding environment variables
remain `NWL_DEVICE`, `NWL_MAX_RUNTIME_PARAMETERS`, and `NWL_MEMORY_BUDGET_MB`.
To check a sharded, uniform F16 or BF16 checkpoint with up to 8 billion stored
values on a device with sufficient memory:

```bash
NWL_EXECUTION_DTYPE=native nwl check-model /path/to/model --load --device cpu \
  --max-runtime-parameters 8000000000 --memory-budget-mb 20480
```

Configure the same environment when starting the web app. A 7-billion-value
BF16 model needs about 13 GiB for checkpoint-backed floating-point values
alone. Loading and analysis need additional headroom. The runtime executes
on a single device and requires unquantized SafeTensors weights. MPS bfloat16
requires macOS 14 or newer. Run the actual forward check and begin with short
inputs on the target hardware.

On Apple silicon, select `--device mps` explicitly. With `auto` the runtime
selects CUDA if available and otherwise CPU. Studio, influence probes, exact
replay and semantic intervention checks move bounded observations to CPU
before computing FP64 diagnostics on Metal. An F64 model still needs another
device. See the [FP32 and BF16 comparison](why-edit-this-weight.md#when-the-top-token-changes-across-devices)
for a real example where the top prediction changes.

The readiness report includes actual configured limits and a known-buffer
estimate. Known synchronization staging includes bounded source conversion,
transfer and strided indexing arrays, with an approximate allowance for sorting
the sparse overlay. The estimate excludes forward activations, autograd saved
tensors, upstream framework construction/loading temporaries, allocator overhead
and some architecture buffers. It is neither a total peak estimate nor a complete lower/upper bound.
Increasing a limit does not validate GPU scale or protect against every OOM.

The report's `operations` matrix distinguishes checkpoint inspection/edit/export,
execution, general research, the demo-only fixed-activation affine certificate,
and the local GPT-2 CPU/float32 framework comparison with TransformerLens
2.16.1. Individual analyses still enforce their own tensor, token, feature,
revision, memory and artifact requirements.

## Primary implementation references

- [Transformers Auto classes](https://huggingface.co/docs/transformers/v5.27.0/model_doc/auto): native configuration dispatch, local loading and remote-code controls.
- [Transformers model loading](https://huggingface.co/docs/transformers/v5.27.0/main_classes/model): SafeTensors, local files and loading diagnostics.
- [Qwen3 native implementation](https://huggingface.co/docs/transformers/v5.27.0/model_doc/qwen3): causal forward arguments and outputs.
- [Gemma 2 implementation](https://huggingface.co/docs/transformers/v5.27.0/model_doc/gemma2): native causal architecture and configuration.
- [Qwen3 MoE native implementation](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py): explicit conditional expert routing and causal outputs.
- [Mixtral native implementation](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/mixtral/modeling_mixtral.py): expert projections and router output contract.
- [Native tokenizer loading](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/tokenization_utils_base.py): configuration and explicit keyword precedence, versioned tokenizer selection, and resolved vocabulary files.

The installed 5.27.1 implementations and the execution tests define the verified scope.
