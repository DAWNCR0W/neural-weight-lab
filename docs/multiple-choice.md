# Multiple-choice evaluation and pinned ARC import

v0.3 adds a bounded comparison of **complete candidate conditional likelihoods** on the immutable source checkpoint and the active workspace edits. This measures whether the model ranks the declared correct candidate highest. The existing generation evaluation remains the appropriate protocol for checking what the model produces without supplied candidates.

## Dataset contract

`validate_multiple_choice(data)` accepts an object, an array of records, or UTF-8 JSON/JSONL text. A record has:

```json
{
  "id": "authored-example",
  "prompt": "hello",
  "choices": [" world", " blue"],
  "answer": 0,
  "group": "greeting",
  "split": "holdout"
}
```

`answer` is a zero-based integer index in the **original choice order**. Every record must explicitly choose `edit`, `validation`, or `holdout`; splits are never assigned from row order. Optional dataset fields are `name`, `description`, and `source`. The canonical schema is `nwl-multiple-choice-dataset-v1`.

The validator checks unique IDs, nonblank and exactly distinct choice strings, and repeated normalized prompts across every split. **Prompt** normalization uses Unicode NFKC, casefold and collapsed whitespace. **Choices preserve case and Unicode symbols exactly**: scientific units, exponents and genotype labels can change meaning under case folding or compatibility normalization. Candidate strings that produce identical actual token sequences are still rejected before scoring. Source metadata is validated structurally and included in the content fingerprint. Caller-supplied hashes and counts cannot override recomputed dataset metadata.

Before model execution, every supplied split is also audited with the actual tokenizer. Identical encoded prompts are rejected even when their visible strings differ. Identical candidate token sequences in one question are rejected. The audit includes the empty-context fallback used by the evaluator. It checks exact model inputs, not paraphrase equivalence or unknown pretraining data. Known literal overlap with the built-in demo training corpus is separately disclosed.

Limits are 1,024 total records, 256 selected records, 2–8 choices per record, and at most 2,048 candidate forward passes per checkpoint. The original/current comparison can therefore perform at most 4,096 scoring forwards. Raw text and the canonical semantic payload each have a 2 MiB limit; derived hashes and audit metadata do not inflate the canonical reparse budget. Text and model context limits are enforced before temporary baseline changes. Contexts and candidates are never silently truncated.

## Scoring and normalization

`compare_multiple_choice(runtime, dataset, split="holdout", normalization="sum", bootstrap_samples=1000, seed=1729, check_cancel=None)` reports all three scoring rules while declaring one primary rule:

| Rule | Candidate score |
|---|---|
| `sum` | Sum of conditional log-probabilities of all candidate tokens |
| `char` | That sum divided by the Unicode code-point length of the exact submitted candidate string, including leading whitespace |
| `token` | That sum divided by the actual number of conditional continuation tokens |

The context and continuation are tokenized jointly through `RuntimeHarnessEngine`. Trailing context whitespace moves into the continuation. If joint tokenization changes the context prefix, the request fails with a boundary error instead of silently scoring different inputs. A leading space before a natural-language candidate usually provides the intended word boundary. For an empty context, the evaluator uses the harness EOT convention. It does not apply a chat template automatically.

These rules can select different answers. `accuracy_sum`, `accuracy_char`, and `accuracy_token` are all retained alongside primary `accuracy`. The character denominator includes the supplied continuation delimiter; this is **not automatically the external harness's `acc_norm` convention**. A comparison with another evaluation must match its prompt, delimiter, character/token denominator, model/tokenizer revision and task configuration explicitly.

Exact score ties select the lowest original candidate index deterministically. Every tied index and the tie count remain in the report. A gold margin is the declared answer's score minus the best competing candidate's score. It can be negative, zero, or positive; no clipping turns a failure into success.

For both checkpoints the report contains each candidate's three score vectors, predicted indices, ties, token/character lengths, per-example metrics, groups and worst primary margin. The paired difference contains answer flips, wrong-to-right wins, right-to-wrong losses, margin changes and bootstrap intervals. The bootstrap samples examples in pairs with a fixed seed. Very small or degenerate samples are qualified, and there is no multiplicity correction across the displayed metrics or groups.

The report records the dataset and protocol digests, model/source provenance, active patch digest, runtime revision, tokenizer input fingerprint, software versions, exact source declarations, elapsed time and token/forward counts. The original baseline changes only temporary loaded tensor coordinates under a restoration context. Success, invalid scores and cancellation leave the active workspace patch, revision, undo history and source checkpoint bytes unchanged. Callers must hold the usual model serialization lock.

## Importing ARC without network execution

`benchmarks.py` does not download files or execute dataset scripts. `import_arc_rows` consumes locally supplied rows using either official original-JSON structure (`question.stem`, `question.choices`) or Hugging Face Parquet structure (`question`, `choices.text`, `choices.label`).

```python
from neural_weight_lab.benchmarks import ARC_REVISION, import_arc_rows

dataset = import_arc_rows(
    extracted_rows,
    config="ARC-Easy",
    source_split="test",
    split="holdout",
    limit=64,
    seed=1729,
    source_revision=ARC_REVISION,
    source_file_sha256=actual_downloaded_file_sha256,
    source_file="ARC-Easy/test-00000-of-00001.parquet",
)
```

The supported source is [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc) at immutable revision **`210d026faf9955653af8916fad021475a3f00453`**. Its official [dataset card at that revision](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md) states **CC-BY-SA-4.0**. The source revision, configuration, source split, caller-supplied file digest, preserved original IDs, license and transformation description are carried into the canonical dataset. The importer validates metadata but cannot authenticate the original file from extracted rows; a reproducible downloading script must compute and record the actual file hash. Pretraining overlap remains unknown.

Choice labels are resolved by exact lookup in the supplied label list. For example, an answer key `"1"` selects the option labeled `"1"`, even if that option appears second. Source option order and text are preserved. Formatting is exactly `Question: {question}\nAnswer:` plus one ASCII space before each choice. No content stripping, correctness-based selection or model-based filtering occurs.

The selector ranks source IDs by the hexadecimal SHA-256 of UTF-8 `"{seed}:{source_id}"`, with source ID as a deterministic tie-break. Reordering extracted rows therefore does not change the selected IDs. The requested subset size must fit the supplied population. Bad labels and duplicate source IDs cause failure; they are not silently replaced with other examples. Import budgets are 10,000 source rows and 32 MiB of source question/choice text.

ARC questions are not bundled in this repository. `examples/multiple-choice-demo.json` is authored demonstration material with disclosed demo-training overlap. When exporting or redistributing imported ARC questions or transformed datasets, retain their source attribution, transformation notice and CC-BY-SA-4.0 terms. The project-code license does not replace the dataset's terms. An ARC subset under the NWL protocol must be described with its size, selected IDs and normalization; it is not a full standard ARC leaderboard result.

## Research basis and validation boundaries

- [ARC: Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge](https://arxiv.org/abs/1803.05457) supplies a real multiple-choice science-question evaluation source. The official [EleutherAI ARC task configuration](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/arc/arc_easy.yaml) motivates the explicit question/answer completion format, while NWL records its own exact normalization contract.
- [The Mirage of Model Editing: Revisiting Evaluation in the Wild](https://aclanthology.org/2025.acl-long.745/) identifies how teacher-forced evaluation can overstate practical editing success. Candidate ranking is therefore labelled separately from free generation, and its answer choices are never presented as evidence of unprompted generation success.
- [Model Editing at Scale leads to Gradual and Catastrophic Forgetting](https://arxiv.org/abs/2401.07453) motivates measuring both retention of earlier edits and changes on downstream tasks. Multiple-choice differences provide one finite downstream measurement, rather than an all-capabilities preservation certificate.
- [Are We Evaluating the Edit Locality of LLM Model Editing Properly?](https://arxiv.org/abs/2601.17343) motivates separate behavior-distribution checks when fixed-answer metrics are insensitive. This module reports candidate margins and flips; it does not claim to implement that paper's full next-token KL/top-k protocol.

Tests use actual deterministic local model files, independent direct PyTorch likelihood calculations, and a local GPT-2 fixture where sum/character/token normalizations select different answers. They cover Unicode/token aliases, fallback and token-boundary collisions, exact ties, source label mappings, hash selection, malformed provenance, finite evidence and state restoration. Synthetic tests do not establish ARC performance; any public-model measurement needs its own pinned data/model report.
