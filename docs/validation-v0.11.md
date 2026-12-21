# v0.11 validation record

On the recorded Qwen2.5-1.5B files, a CPU replay reproduced all 40 top
token predictions across the five walkthroughs. The same edit can leave the
original top token in place in BF16. The [measurement file](evidence/v0.11.0-workbench-replay.json)
contains the actual outputs, timing samples, recorded checkpoint hashes
and SHA-256 hashes of the relevant source files.

## Replaying the examples

The local runs on 2026-12-21 used Apple silicon, Python 3.12.16, PyTorch
2.16.0, Transformers 5.27.1, NumPy 2.5.5, SafeTensors 0.8.0 and four CPU
threads. The five examples each have one main prompt, three comparison
prompts and two observations per prompt, before and after the intervention.
The [replay commands](why-edit-this-weight.md#re-run-the-five-recorded-examples)
read the local model offline. They check the three recorded files before
and after each run. The measurements repeated with the same predictions and
probabilities in a second run.

| Device and compute precision | Top tokens matching the CPU records | Main prompts that kept `7` after editing |
| --- | ---: | --- |
| CPU, reference FP32 | 40 / 40 | None |
| Apple GPU, reference FP32 | 40 / 40 | None |
| CPU, native BF16 | 36 / 40 | English, Korean, Japanese, Spanish |
| Apple GPU, native BF16 | 37 / 40 | English, Korean, Japanese |

The largest absolute probability difference in the strict CPU run was
`1.3051e-6`, below the `1e-5` limit. The Apple GPU FP32 run matched the
winning tokens but differed in target probability by up to `9.0295e-5`.
Only the CPU reference run is scored against the published tolerance.
[Device comparisons](why-edit-this-weight.md#when-the-top-token-changes-across-devices)
report differences without treating an alternative precision as the reference.

Using the local HTTP API with the real checkpoint on CPU, the first
suggestion for each of the five walkthroughs produced the recorded coordinate
and stored value. The Korean trial also compared eight values through the
streaming and batch paths. The two paths returned identical per-prompt
measurements. Applying one preview changed one value. A request
using the earlier revision was rejected. Undo restored the starting target
probability and left the workspace with zero edits.

## Synchronizing one changed value

The timing isolates `ResearchRuntime._ensure_model()` after a workspace
transaction. It excludes the transaction itself, initial loading, model
inference and rendering. The CPU run used the [English example](evidence/qwen-week.json)
at `model.embed_tokens.weight[23,222]` with the same loaded model in both
conditions. Clearing the runtime's remembered mutation counters before the
timer forced the full synchronization path. The second condition kept those
counters. The test counted the values yielded by `iter_tensor_chunks` and
checked the executable scalar after each action.

| Median time in milliseconds | Apply | Undo | Redo | Undo again |
| --- | ---: | ---: | ---: | ---: |
| Full synchronization | 417.03 | 421.31 | 413.25 | 413.25 |
| Incremental synchronization | 2.12 | 1.95 | 1.93 | 1.88 |

Each condition ran one warm-up cycle and six measured cycles, alternating
which condition went first. A full refresh streamed 1,543,714,304 stored
values per action. The incremental path wrote the affected coordinate
directly. The three recorded source hashes matched after the last undo.
These timings describe a single host, model and coordinate. Larger edits,
shared storage and invalidated caches can select the full path.

## Other checks and limits

- The [decoder matrix](model-families.md) uses 90 small offline CPU
  configurations. A separate legacy OpenLlama fixture compared with the
  former Transformers 4.57.6 implementation differed by less than `5e-7`
  in logits. This adapter requires standard rotary positions.
- The local Qwen2.5-0.5B-Instruct Q4_K_M GGUF file was converted to an F16
  copy with gguf 0.19.0. Its SHA-256 was
  `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`
  before and after conversion. The new SafeTensors file had the same SHA-256
  digest as the earlier local conversion. All 630,167,424 values across 291
  tensors matched in a chunked comparison.
  Six prompts, a 37-token chat template and two replacement values agreed
  between the two copies on the same CPU runtime. This comparison does not
  measure native GGUF inference.
- On Apple GPU the offline demo, the converted checkpoint and Qwen2.5-1.5B
  ran short continuations, value comparisons, apply, undo, redo and undo.
  The tests checked the original token IDs, restored logits and source files.
  CUDA hardware was unavailable for these runs.
- All 1,932 local Python tests passed with the evaluation and TransformerLens
  alignment extras and NumPy 1.26.4. In a separate Python 3.13 environment
  without PyTorch or Transformers, 140 tensor and preview tests passed
  against the installed wheel. The test client emitted one Starlette
  deprecation warning for its optional HTTP client.
- From the rebuilt wheel, an offline demo export changed just one scalar.
  Reopening the copy reproduced the proposed probability of `6` while undo
  restored the original session. The real-server DOM suite and hosted
  Chromium checks cover the UI separately. [CI](../.github/workflows/ci.yml)
  also builds on Linux and Windows.
- The release ZIP preserves the original five JSON files. The
  [v0.9 research archive](validation-v0.9.md) retains its original source
  versions. These measurements do not establish model quality, the meaning
  of a weight or preservation of behavior outside the tested prompts.
