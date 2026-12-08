# Explicit prompt formats and frozen evaluation inputs

An instruction model's chat template is part of its input protocol. Changing
role markers, the system message or a thinking option can change the measured
answer even when every weight stays the same. Neural Weight Lab therefore makes
formatting an explicit choice for generated-answer evaluation and records the
actual strings and token IDs used. It never selects chat mode from a model name.

The default remains **raw**. Dataset prompts are passed through unchanged,
including whitespace and case. **Chat** uses the template stored with the opened
local Transformers tokenizer. It constructs an optional system message followed
by one user message and requests the model's native assistant-generation prefix.
Both source and edited weights receive the same frozen rendered strings.

## Format contract

```json
{
  "mode": "chat",
  "system": "Return only the requested answer.",
  "template_name": null,
  "enable_thinking": null
}
```

| Field | Meaning and validation |
|---|---|
| `mode` | `raw` or `chat`; defaults to `raw` |
| `system` | Optional system-message content, at most 2,048 characters; empty means no system message |
| `template_name` | An existing name in the tokenizer's local native template mapping, or `null`; at most 128 characters |
| `enable_thinking` | `true`, `false` or `null`; `null` leaves the native template's default intact |

Unknown fields and ambiguous value types fail validation. Raw mode rejects a
nonempty system message, a template name and an explicit thinking option. An
empty system string and the two `null` values are the canonical raw defaults.
The character demo supports raw mode only.

For a tokenizer with one unnamed template, leave `template_name` null. For a
native mapping, null selects its `default` entry; if that entry does not exist,
choose a stored name explicitly. An unrecognized name is rejected. It is never
interpreted as Jinja source or a filesystem path.

An explicit thinking boolean is accepted only if the selected native template
references the `enable_thinking` variable. The check uses the native Jinja parser,
so a comment or string merely mentioning the option does not advertise support.
This verifies that the template exposes the option; it does not establish that a
model actually reasons correctly or that changing it improves quality. Templates
that use other option names are not given invented equivalents. Native template
errors, including an unsupported system role, are returned to the caller.

## Use from the application, CLI or Python

The web evaluation form includes a collapsed prompt-format section. Raw mode
needs no additional settings. Choose chat only when the checkpoint's intended
protocol calls for it. A suite declares the format independently in each task;
see [evaluation suites](evaluation-suites.md). These controls apply to generated
answer comparisons. Other research protocols retain their own explicit raw
inputs and are not silently reformatted.

```bash
nwl evaluate --model models/local-instruct --dataset examples/my-holdout.jsonl \
  --prompt-format chat --system-prompt "Return only the requested answer." \
  --max-new-tokens 32 --output results/chat-comparison.json
```

Use `--chat-template NAME` only for a named local template. When the native
template supports it, `--enable-thinking` or `--no-enable-thinking` explicitly
passes the boolean. Omitting either flag retains the native default.

For direct Python use, prepare the dataset once, then pass the returned effective
dataset to the existing evaluator. Serialize all operations on a runtime.

```python
from pathlib import Path

from neural_weight_lab.evaluation import compare_evaluation, parse_dataset
from neural_weight_lab.prompting import prepare_prompt_dataset
from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.tensors import TensorWorkspace

dataset = parse_dataset(Path("examples/my-holdout.jsonl").read_text(encoding="utf-8"))
with TensorWorkspace(Path("models/local-instruct")) as weights:
    runtime = ResearchRuntime(weights)
    effective, manifest = prepare_prompt_dataset(
        runtime, dataset, {"mode": "chat", "enable_thinking": False}
    )
    report = compare_evaluation(runtime, effective, max_new_tokens=32)
    report.update(
        source_dataset_sha256=dataset["dataset_sha256"],
        prompt_manifest=manifest,
    )
```

This example requires a template exposing `enable_thinking`; otherwise omit that
field or set it to null. `render_prompt(runtime, prompt, spec)` prepares one
prompt and returns its frozen input plus provenance, without evaluating an answer.
`parse_prompt_format(spec)` validates the format without loading a model.

Formatting is an explicit execution preparation operation. It may initialize the
local model/tokenizer to validate actual vocabulary and context limits, but makes
zero model forward calls. Metadata-only model checks and ordinary UI opening do
not invoke it. Formatting preserves Python, NumPy, Torch CPU and already
initialized CUDA RNG states, existing
gradient flags and gradients, source files, editing history and workspace
revision. Initializing or synchronizing the execution view remains visible as a
loaded runtime.

## Token identity and frozen provenance

The renderer first obtains the native template's string and independently asks
the same native tokenizer to apply the template with tokenization enabled. The
rendered string is encoded with `add_special_tokens=False`, matching the runtime's
existing input convention. These token lists must be identical. A mismatch is an
error; the evaluator never inserts another automatic BOS/EOS wrapper around a
chat template that already owns its special markers.

Frozen evaluation requires deterministic tokenization. Known native stochastic
settings are rejected before prompt preparation in both raw and chat mode:
nonzero fast BPE `dropout`, enabled SentencePiece `enable_sampling` in the native
tokenizer settings, or sampling enabled on its active SentencePiece processor.
Disable the setting in a separate local tokenizer copy and reopen that checkpoint
to evaluate its newly identified protocol. The program does not silently rewrite
the tokenizer. These are bounded checks of known native attributes, rather than
a guarantee for arbitrary custom tokenizers. They do not serialize a full
vocabulary merely to inspect the few sampling options.

Every declared dataset row is prepared before scoring, including rows on splits
other than the selected evaluation split. Targets, answer alternatives, IDs,
groups and split assignments stay unchanged. Original token-identical prompts,
rendered token-identical prompts and normalized rendered duplicates are rejected.
Suites also check across their tasks. These checks detect literal/token aliases;
they do not establish semantic independence or absence from pretraining corpora.
Raw empty prompts record the runtime's existing BOS fallback. The same fallback
defines original raw-input identity when comparing a chat task's source prompts.

Each `nwl-prompt-manifest-v1` record includes:

- The canonical `prompt_format`, selected `template_sha256` and resolved native
  template name.
- The original `source_dataset_sha256` and `effective_dataset_sha256` after
  formatting. The comparison's ordinary `dataset_sha256` identifies that effective
  dataset.
- Local architecture, tokenizer, generation configuration and named-template
  metadata hashes from runtime provenance, together with the workspace revision.
- Per-row original-text, normalized-text and original-token hashes; the exact
  rendered prompt; its text and normalized-text hashes; the actual `input_ids` and
  count; and target token identity/count.
- A SHA-256 of the canonical manifest before its own hash field is added, plus
  explicit tokenization settings, scope and any dynamic-template warning.

Prompt token fingerprints use SHA-256 over canonical UTF-8 JSON with sorted keys
and compact separators:

```json
{"input_ids":[1,9,11,3,2,10,11],"scheme":"nwl-prompt-token-ids-v1"}
```

Some native templates legitimately use a clock helper such as `strftime_now`.
They are allowed when the actual rendered-string/native-token check agrees. The
manifest records detected dynamic helpers and warns that a future invocation may
produce another prompt. The current comparison freezes the actual output once;
it neither invents a date nor re-renders between baseline and current scores.
This preserves the exact inputs for the recorded run, rather than promising that
rerunning every possible template is time-independent.

Prompt strings remain subject to the existing 8,192-character and dataset-size
limits. Native templates are limited to 1 MiB, and a frozen dataset manifest to
8 MiB. Empty chat tokenization, out-of-vocabulary token IDs and over-budget
prompt/target combinations fail before scoring. Selected evaluation rows must
also fit the requested generation budget. No prompt is silently truncated.

## Named-template source integrity and export

Transformers stores a default template in `chat_template.jinja` and may store
other named templates in `additional_chat_templates/*.jinja`. Runtime provenance
includes those additional files. Changing, adding or removing a named template
invalidates the existing execution view and requires reopening the checkpoint.

The additional directory accepts at most 64 direct regular `.jinja` files, each
at most 1 MiB and at most 8 MiB combined. Symlinks, nested directories, unexpected
extensions and a file in place of the directory are rejected. Invalid metadata
leaves tensor inspection available, while execution and directory export report
the blocker. The program never searches outside this local native directory for
a template name.

A directory export preserves these files byte for byte in their native layout,
alongside the existing permitted tokenizer/configuration files. Source identities
are checked before and after copying; named-template contents are checked again
before publishing the staged export. A failed or changed-source export is not
published. A single `.safetensors` export continues to contain weights alone.

## Native generation stopping

Generated-answer evaluation and the runtime prediction operation use the same
EOS selection. For native Transformers models, the first nonempty EOS setting
comes from `generation_config`, model configuration, then tokenizer. All IDs in a
native list terminate generation, including an additional EOS that differs from
the tokenizer's single EOS token. The comparison protocol records the effective
sorted `eos_token_ids` and the selection rule. Text stop strings and the explicit
maximum generation length remain separate recorded limits.

## Evidence and scope

The software tests use actual tiny local GPT-2 models and native fast tokenizers
to check token parity, special markers, named-template save/export/reload,
thinking-option forwarding, dynamic-template freezing, cancellation, input limits,
all-split aliases, native fast BPE dropout and multiple native EOS IDs. An optional
SentencePiece test uses an actual native slow GPTSw3 tokenizer to verify both
configured and active-processor sampling guards. A deterministic native model also
checks that a generation-config-only EOS stops both source and current evaluation
and that edited execution tensors are restored. These checks establish the stated
software behavior on those fixtures. They do not establish quality for every
chat template, every model family, arbitrary multimodal tools or GPU execution.

Primary implementation references:

- [Transformers chat templating documentation](https://huggingface.co/docs/transformers/v4.57.1/en/chat_templating):
  role serialization, generation prefixes and special-token handling.
- [Transformers template authoring documentation](https://huggingface.co/docs/transformers/v4.57.1/en/chat_templating_writing):
  native Jinja templates, template variables and time helpers.
- [Official Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B):
  the model-specific `enable_thinking` option. Support is checked against each
  actually loaded local template, not inferred from this family name.
- [Tokenizers BPE model options](https://huggingface.co/docs/tokenizers/python/master/api/reference.html#tokenizers.models.BPE)
  and [Transformers GPTSw3 tokenizer options](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/gpt-sw3):
  native dropout and SentencePiece sampling configuration.

Raw and chat scores are different input protocols. A higher score after changing
format alone is not evidence that a weight edit improved an ability. Preserve the
format, task definitions, generation settings, source identity and individual
outcomes when comparing experiments.
