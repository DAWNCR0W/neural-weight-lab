# Independent evaluation and before/after comparison

In addition to target-token log probabilities, evaluation measures **agreement between actually generated answers and references**. It runs the original checkpoint and current edited state with identical data, generation lengths and stop strings, then returns per-example/per-group changes and the worst observed changes. Any claim of improvement must identify the data and metrics on which it occurred.

For several fixed generated-answer tasks, see [evaluation suites](evaluation-suites.md).
Single-dataset and suite comparisons can explicitly use [native prompt formats](prompt-formats.md);
raw text remains the default. A format change is a change to the experiment and
must stay fixed across source/current comparisons.

## Data format and splits

Supported inputs are JSON arrays, objects of the form `{"name": "Evaluation name", "examples": [...]}`, and JSONL. Each example in a file has this form:

```json
{"id":"holdout-001","prompt":"The label is green. Label:","target":" green","answers":[" green","green"],"group":"extraction","split":"holdout"}
```

| Field | Meaning |
|---|---|
| `id` | Unique example identifier. If omitted, generate an identifier from row order |
| `prompt` | Actual input supplied to the model |
| `target` | Target string whose log probability is calculated, including whitespace |
| `answers` | Reference answers for generation comparison. Defaults to `[target]`; must include `target` |
| `group` | User-defined evaluation group, not an automatically identified capability |
| `split` | One of `edit`, `validation`, or `holdout`; must be explicit |

`edit` can be used to find an editing direction, and `validation` to choose the change size or algorithm. `holdout` is intended for one evaluation after selection is complete. If holdout results inform further adjustment, those data must no longer be treated as an independent evaluation set. The program cannot infer a researcher's previous use of data from its name alone.

The loader rejects the following conflicts:

- Identical `id` values.
- Repeated normalized `prompt` + `target` pairs, including within the same split.
- Repeated normalized `prompt` values, even across different splits or answers. Alternative answers belong in one example's `answers`, so the same question is not counted repeatedly as if it were an independent sample.
- Ambiguous duplicate JSON keys, unknown fields, non-finite values and missing splits.

Duplicate checks use Unicode NFKC normalization, case folding and collapsing consecutive whitespace. Punctuation is retained. This is a check for **detectable duplicates within the supplied file**. It does not check paraphrases, duplication across separate files or undisclosed pretraining data. The normalization policy and dataset SHA-256 are recorded in the result.

### Included examples

- [`holdout-demo.jsonl`](../examples/holdout-demo.jsonl): a small demo for checking application controls and comparison functionality. It overlaps the synthetic training corpus and cannot validate generalization performance. The application separately identifies example IDs with literal overlap in the known training corpus.
- [`holdout-format.jsonl`](../examples/holdout-format.jsonl): synthetic examples illustrating the file format for an external model. It is neither an official benchmark nor an evaluation set verified to be free of contamination.

Limits are 2 MiB per file, 1,024 total examples and 256 examples in the split evaluated in one run. The raw UTF-8 input and the normalized payload with defaults filled each have a separate 2 MiB limit. Automatically generated hashes, split counts and duplicate-check metadata are excluded from the normalized payload size, so revalidating a returned object produces the same result. If that object is serialized to a string and read again, the raw-input size limit applies again. Divide larger benchmarks into explicit shards while separately managing the statistical units used to combine their results. Arbitrarily naming a small file `holdout` does not improve evaluation quality.

## Metrics and generation rules

| Metric | Calculation |
|---|---|
| `exact_match` | 1 if the generated string exactly matches any reference string; otherwise 0 |
| `normalized_exact_match` | Match after NFKC normalization, case folding and whitespace collapsing |
| `token_f1` | Multiset F1 of whitespace-separated tokens from normalized strings, preserving token multiplicity; maximum over references |
| `mean_target_logprob` | Mean per-token log probability of the specified `target` |

The three answer metrics range from 0–1. A difference of 0.1 corresponds to 10 percentage points. This conversion must not be applied to log-probability differences. Every mean is the **arithmetic mean of per-example metrics**; longer answers do not receive more weight.

Answer matching and token overlap are common evaluation approaches also used in the [SQuAD evaluation code](https://github.com/rajpurkar/SQuAD-explorer/blob/master/evaluate-v2.0.py). This implementation retains English articles and punctuation to accommodate multilingual input. Therefore, **it does not claim to use the same metrics as official SQuAD scores.** Whitespace-based F1 is neither Korean morphological analysis nor model-token-based F1.

Generation is greedy, with a default maximum of 32 tokens and newline as the default stop string. The stop string is removed from the returned answer, and the report records whether generation ended at EOS or the length limit. Outputs are not cut to the reference length to inflate answer accuracy. Examples that exceed model limits are rejected rather than silently truncated. Different generation lengths, stop strings, normalization policies or library versions define different protocols. Greedy means no sampling; it does not guarantee bitwise reproducibility across devices or library versions.

### Read answer matching and termination together

The generated answer is the entire returned string under the declared decoding
budget. A string can exactly match a reference on the final allowed token even
though no EOS or declared stop has been observed. The model's later output is
then unknown. Conversely, a declared newline stop may terminate an answer that
is factually wrong. Neither stopping nor a higher target likelihood establishes
answer correctness.

Version 0.8 adds descriptive `generation_diagnostics` without changing the
existing answer metrics, normalization, dataset fingerprints or task weighting:

| Recorded observation | Meaning |
|---|---|
| `eos` | One of the effective native EOS token IDs was generated |
| `stop_sequence` | A declared stop string was observed and removed from the returned string |
| `length` | The token budget ended before either recorded stop condition |
| `unknown` | A legacy record has missing or unrecognized termination metadata |

Each baseline/current condition counts these reasons and separates matching
answers with an observed stop from matching strings at the token limit or with
unknown termination. The paired diagnostic records the full stop-reason
transition table, observed-stop-to-limit changes, limit-to-observed-stop changes,
exact and normalized returned-string changes, and examples whose target
likelihood rises while normalized answer matching regresses. Pairing uses
explicit example IDs, not row position. These are descriptive counts; no extra
model calls, new acceptance gate or additional independent samples are introduced.

In **Compare effects**, **How generation ended** shows these counts and
**Review measured answers** opens exact original/current strings, their stop
reasons, generated-token counts, measured prompt and accepted reference strings.
The same review appears inside each task of a suite. Missing sides of an
incomplete comparison remain **Not measured**, and old records with missing
termination metadata remain **Unknown**. Spaces and line breaks remain visible;
prompt/reference records are escaped as text rather than interpreted as HTML.

Completed suites also count all answer observations beside their unchanged
equal-task score. A linked suite still reports its case count separately, and
these observation counts do not replace its case-level uncertainty. An
incomplete suite has no overall generation diagnostic. Available task-level
records remain visible; compact failure records retain diagnostic summaries
when individual strings exceed the evidence budget.

The report's `versions` records Python, NumPy and PyTorch versions. Only the Hugging Face backend also records the installed Transformers and Tokenizers distribution versions; a missing distribution metadata record is shown as `null`. The demo backend does not query these two optional packages' versions.

## Baseline restoration and failure handling

The comparison is between **the original values stored in the currently opened checkpoint's files** and **all current cumulative edits**. It must not be interpreted as a comparison of only the most recent edit.

While measuring the original checkpoint, only coordinates covered by the sparse patch are restored to their original values in the executable model. All restoration values are saved before modification, and aliases pointing to shared storage are checked for consistent original values. Float buffers are handled in the same way. On success, exceptions or cancellation, `finally` restores the executable model to the current edited state. The original files, editing overlay, revision and Undo history do not change.

Results contain the original fingerprint, current patch SHA-256, dataset SHA-256, revision and runtime settings. The web application's experiment journal also saves a snapshot of the actual weight patch. Direct Python API callers must serialize concurrent operations on the same model.

Execution time, generated-token count, target-token count and forward-call count are recorded separately. `model_storage_bytes` measures the actual storage of loaded tensors, not peak total RAM/VRAM use. It excludes activations, allocator reservations and other processes.

## Scope of uncertainty

Before/after values are paired by example, and those **pairs are resampled together with replacement** to calculate a 95% percentile interval for the mean difference. The seed is used only for this bootstrap. This applies the paired bootstrap approach of [Koehn (2004)](https://aclanthology.org/W04-3250/) to simple means of per-example metrics.

A group with only one example receives `insufficient_examples` instead of an interval. Samples smaller than 20 examples and degenerate intervals in which all differences are equal receive separate explanations. Resampling examples independently may underestimate uncertainty when examples are strongly related, such as those derived from the same conversation or document. The single-dataset path resamples individual examples; [linked suites](linked-evaluation.md) instead resample complete explicitly declared cases. Neither implements multiple-comparison correction or formal global-preservation tests. A 95% interval does not guarantee safety or intelligence improvement for every unseen input.

Alongside the overall mean, the report provides group means, per-example results, worst changes for each metric and counts of improved/deteriorated examples. It does not hide individual deterioration behind an increased mean.

## Python API

```python
from pathlib import Path
from neural_weight_lab.evaluation import parse_dataset, compare_evaluation
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

data = parse_dataset(Path("examples/holdout-demo.jsonl").read_text(encoding="utf-8"))
model_dir = create_demo(Path("models/tiny-demo"))
with TensorWorkspace(model_dir) as weights:
    runtime = ResearchRuntime(weights)
    # After weights.edit(...), compare the original with all current cumulative edits.
    report = compare_evaluation(
        runtime, data, split="holdout", max_new_tokens=32,
        stop=["\n"], bootstrap_samples=1000, seed=1729,
    )
    print(report["difference"]["aggregate"])
```

`evaluate_dataset(...)` evaluates only the current state. Both functions accept a `check_cancel` callback, called between examples and generated tokens. If it raises an exception, the operation stops and restores any temporary changes made for baseline measurement.

## Connecting lm-evaluation-harness

An optional adapter creates an actual subclass of `lm_eval.api.model.LM`, following the [official Model Guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md) and [LM interface](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/api/model.py).

```bash
python -m pip install -e ".[research,evaluation]"
```

```python
from lm_eval.api.instance import Instance
from neural_weight_lab.lm_eval_adapter import create_lm_eval_adapter

adapter = create_lm_eval_adapter(runtime)
request = Instance(
    request_type="loglikelihood", doc={},
    arguments=("hello", " world"), idx=0,
)
log_probability_sum, is_greedy = adapter.loglikelihood([request])[0]
```

`runtime` is an existing `ResearchRuntime` attached to an open `TensorWorkspace`. This adapter can be passed as `lm` to the harness's Python evaluation API. The caller selects task data, preprocessing and scoring code, and must pin their sources and versions separately. Creating the adapter does not itself download a model or dataset.

Supported requests are `loglikelihood`, `loglikelihood_rolling` and greedy `generate_until`. Unlike the application's regular score, harness loglikelihood returns the **sum** of token log probabilities. Rolling likelihood scores every document token once and fills the final partial window with preceding context. Limits are 16,384 tokens per document and 256 requests per call. Regular loglikelihood does not silently truncate long requests.

For causal models, context and continuation are tokenized jointly, with trailing prompt whitespace moved into the continuation. Requests whose prefix changes because of a token merge across the boundary are rejected so the caller can fix the boundary. Do not interpret this as the same score as the application's separate prompt/target tokenization. Chat templates, probabilistic sampling and unsupported generation options are not silently ignored.

The adapter is bound to the revision and patch identity at creation. Create a new adapter after editing. Use separate cache paths for each model version and patch so different weights do not share the same harness cache.

The validation environment used `lm-eval 0.4.13`, `datasets 3.6.0`, `transformers 4.57.6` and `huggingface-hub 0.36.2` to check actual `LM` construction and execution of `evaluator.evaluate(...)` on a local in-memory dataset. Optional dependencies also constrain datasets/hub ranges compatible with Transformers 4.x. This validation did not download and run an online benchmark.

## Evaluations not yet included

A sandbox for executing generated code to measure coding accuracy and full runs of official external benchmarks are separate work. This version does not execute generated code on the host, and does not present example-file scores as HumanEval, MMLU or GSM8K results. It does not claim unverified capability improvements before measurement on independent data.
