# Model compatibility and execution checks

Neural Weight Lab separates three questions: whether the checkpoint can be
inspected, whether its metadata permits a local execution attempt, and whether
its current weights have actually completed a bounded forward pass.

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
Transformers version, local tokenizer files, and complete unquantized SafeTensors
weights. The research and evaluation extras require Transformers **4.57.6 or
later within the 4.x series**; the current validation environment uses 4.57.6.
The optional independent TransformerLens comparison continues to pin its own
specific dependency set. Transformers 5, custom remote model code, multimodal
and encoder-decoder execution are outside this release's verified scope.

The native registry and the application's text-causal eligibility list both
must recognize a family. Eligibility is deliberately distinct from successful
load validation. Families with no dedicated test have an explicit warning;
a recognized name does not establish that arbitrary checkpoints, revisions or
optional kernels are supported.

The following tests create real, small instances of native upstream classes,
serialize their SafeTensors and tokenizer, then reopen them through the same
application path used for user checkpoints:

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

The 39 focused compatibility/runtime-readiness tests include the eight-family
matrix and rejection, state restoration and configuration boundaries. Separate
streaming tests cover chunk bounds, scalar/empty tensors, exact dtype conversion,
noncontiguous writes, tied storage, source/revision changes and interrupted loads. Every
family test compares the reopened score with an independently executed
upstream model, measures a real nonzero gradient, compares the gradient with an
actual temporary change, applies a sparse edit, observes its score effect,
undoes it, and checks exact score and source-byte restoration. Tests also run
bounded greedy generation and verify that stale execution checks are hidden.
A Qwen2 case exercises sharded SafeTensors and rejects opening one incomplete
shard for execution.

These CPU float32 fixtures validate software integration. They do not measure
pretrained model ability, production-scale memory, GPU behavior, every parameter
in the family, or every architecture variant. In particular, the Qwen3 test
covers the dense `qwen3` type, not all MoE or hybrid Qwen variants. See the
release's public-model validation records for separate pretrained evidence.

## Precision, formatting and model state

- F16 and BF16 checkpoint values execute in float32. If any source tensor is
  F64, the reference runtime uses float64. This is not native mixed-precision,
  quantized, or production-serving behavior. Edits are rounded to each stored
  tensor's original dtype.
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

- [Transformers Auto classes](https://huggingface.co/docs/transformers/v4.57.1/model_doc/auto): native configuration dispatch, local loading and remote-code controls.
- [Transformers model loading](https://huggingface.co/docs/transformers/v4.57.1/main_classes/model): SafeTensors, local files and loading diagnostics.
- [Qwen3 native implementation](https://huggingface.co/docs/transformers/v4.57.1/model_doc/qwen3): causal forward arguments and outputs.
- [Gemma 2 implementation](https://huggingface.co/docs/transformers/v4.57.1/model_doc/gemma2): native causal architecture and configuration.

The installed 4.57.6 implementations and actual execution tests are the
implementation authority for this release; documentation URLs are supporting
references, not substitutes for those tests.
