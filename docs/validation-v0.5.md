# Validation record: v0.5.0

Validation performed on 2026-12-08. This record separates software correctness,
native architecture fixtures, actual pretrained-checkpoint execution, finite
editing measurements and browser verification. None is a substitute for all the
others.

## Software verification

The local Python suite after the bounded-synchronization fix completed with
**488 passed, no skips**. It ran with actual TransformerLens and
the actual evaluation harness available, using the isolated alignment dependency
environment: Python 3.12.16, CPU PyTorch 2.15.0, Transformers 4.57.6 and NumPy
1.26.4. The only warning was the existing Starlette/httpx TestClient deprecation.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled python -m pytest
```

The release adds dedicated native-family/readiness tests, API/CLI tests, bounded
tensor-synchronization tests and tests of the new public reference driver. The
suite checks actual native architectures, score parity, sparse edits, undo,
dtype behavior, source/revision changes, cancellation, partial-copy recovery,
gradient flags, preexisting gradient buffers and explicitly preserved RNG state.
Existing campaign, replication, SAE, semantic and independent-framework tests
remain included.

The bounded-copy regression fixtures intentionally force small chunk boundaries
and lower a test materialization cap. They avoid allocating a production-sized
embedding in routine CI. The separate public Qwen run exercises the actual
136,134,656-element embedding that exposed the original defect.

Ruff and `git diff --check` passed after the implementation changes. The package
verification script checks wheel and source contents against the checkout and
requires the new documentation, examples and public evidence. Repository language
verification applies to tracked UTF-8 files; numerical notation and specifically
documented Unicode normalization fixtures retain their existing exceptions.

The first pull-request CI run exposed an outdated release-test fixture: the
packaging verifier required the new v0.5 reproduction files, but the synthetic
checkout used by its positive test still listed only the earlier release files.
The actual built wheel/source verification had passed. The fixture now includes
the v0.5 files; the release requirements were not weakened, and no measured
runtime or scientific source was changed to resolve that test failure. The
original failed CI run remains visible in the pull request.
The full local suite was then rerun with the corrected fixture: **488 passed,
no skips**, with the same one deprecation warning.

Windows CI also exposed checkout line-ending conversion of the immutable
scientific predeclaration: its CRLF bytes differed from the declared LF hash.
The repository now declares LF checkout for text files in `.gitattributes` so
source/evidence identities survive Windows Git defaults. The byte-level hash
assertion remains strict; the scientific predeclaration and all measured source
files retain their original bytes. This is a checkout reproducibility fix,
not a change to the frozen protocol or a normalization of measured evidence.
A separate checkout with `core.autocrlf=true` and `core.eol=crlf` preserved the
exact indexed bytes of all 126 tracked files under this policy.

## Model support has distinct evidence levels

| Evidence level | What was checked | Limit |
|---|---|---|
| Metadata preflight | Local model/configuration/tokenizer presence, native architecture eligibility, resource settings and operation restrictions | Does not allocate a model or establish successful execution |
| Explicit runtime verification | Exact checkpoint-to-model binding and one finite causal forward at a recorded revision | Does not measure ability, every prompt or every analysis |
| Eight architecture fixtures | GPT-2, Llama, Qwen2, Qwen3 dense, Gemma2, OPT, GPT-NeoX and Phi-3 using real upstream implementations | Small CPU float32 engineering models, not pretrained quality benchmarks |
| Three public pretrained checkpoints | Pinned GPT-2, SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct; actual generation, scoring, sensitivity, edit propagation and restoration | Authored integration examples with unknown pretraining overlap |
| Frozen Qwen editing protocol | Accepted policy or unchanged baseline, one matched sign control, declared ARC selection and paired uncertainty | One model, one task subset and one related control; not general improvement |

Exact public results, source hashes, dataset identities, resource observations and
limits are in [multi-model reference validation](multimodel-reference-validation.md).

The frozen Qwen/ARC policy and matched opposite-sign control both retain the
baseline's 23/32 primary summed-score answers. No question changes answer. The
result is neutral, and the paired accuracy interval [0, 0] reflects those
unchanged sampled pairs rather than a population-level absence-of-effect proof.
The policy gold-margin mean change is +0.00012232 with a 95% interval spanning
zero; the worst question and some preservation examples regress. All recorded
source, code and runtime-restoration checks pass. The public aggregate retains
the condition results, rejected first campaign step, exact selection identities
and bounds on interpretation.

## An observed failure changed the implementation

The first public Qwen attempt failed before its first model forward or scientific
score: a 151,936 by 896 embedding exceeded the full-tensor materialization cap.
The original failure report and the completed first GPT-2/SmolLM2 reports remain
in the published attempt-01 record.

The correction preserves the full-read cap and synchronizes owned chunks of at
most 1,048,576 elements into the already allocated execution model. Both earlier
successful integration cases were repeated after that implementation change;
their measured scores and decoded outputs matched their first attempt exactly.
The repeated observations add no independent scientific samples. The original
scientific choices, including the Qwen final-test selection, were not retuned.

This path is bounded workspace-to-runtime synchronization. Hugging Face still
constructs and loads the complete model; total loader peak memory, GPU offloading
and distributed execution are separate concerns. The final Qwen integration run
observed a process peak RSS of 3,643,162,624 bytes on CPU. This is an observation
under that recorded environment, not a memory bound for other models or hardware.

## Web workflow verification

The shipped JavaScript is driven against an actual temporary FastAPI/PyTorch
server. The final run passed **38 named check groups with zero JavaScript errors**.
The suite covers task navigation, structured generation/multiple-choice
and guarded-edit inputs, exact tensor edits, proposal application, revisions,
downloads, metadata previews, execution checks, queued cancellation and retained
complete/partial evidence. It does not mock model measurements or successful
scientific results. See the exact final check inventory in
[UI verification](../tests/ui/README.md) and [UI workflows](ui-workflows.md).

The cloud-browser attempt could not connect to the local preview. Access to the
resulting browser error page was also denied by the browser URL policy. No
alternate browser route was used to bypass that denial. Consequently, there is
**no successful screenshot audit, CSS layout verification, mobile visual check or
full accessibility compliance claim** for this release. DOM checks verify the
tested controls, state and keyboard behavior; they do not render CSS.

## Independent review findings addressed

- An actual malformed native Llama configuration raised `TypeError` during
  construction and previously escaped the CLI's narrower exception boundary.
  Ordinary verification exceptions now produce a bounded failed JSON diagnostic
  and nonzero status. User interrupts remain interrupts.
- Completed execution-check evidence previously waited for a model-state refresh.
  A subsequent job could hold the model lock and cause repeated 409 responses.
  Evidence is retained first, with metadata/artifact refresh deferred until idle.
- Gradient methods previously left altered `requires_grad` flags behind. The
  selected-gradient scope now restores caller flags in `finally` without
  replacing existing gradient buffers.
- Native models with saved `return_dict=False` and models with several generation
  EOS IDs require explicit runtime handling. Source configuration files remain
  unchanged, and the execution policy is disclosed in provenance.

## Scope that remains unverified

The environment exposed no usable CUDA or MPS device. There is no new claim about
GPU/MPS kernels, large-model VRAM, real GPU OOM recovery, or production latency.
The runtime uses reference float32 execution for F16/BF16 storage, rather than a
quantized or production mixed-precision inference engine.

Recognition of additional native model types is eligibility, not a validation
matrix for every checkpoint. Transformers 5, custom remote model code, packed
quantized execution, encoder-decoder and multimodal execution remain outside the
verified contract. Every research protocol still has its own tensor, artifact,
memory and input restrictions.

Historical v0.2-v0.4 evidence remains bound to its original source hashes. Current
software regression tests exercise those protocol implementations, but historical
public measurements are not silently relabeled as new current-code experiments.
No result establishes every weight's invariant meaning, perfect prediction of
arbitrary edits, or improvement without loss of any other ability.
