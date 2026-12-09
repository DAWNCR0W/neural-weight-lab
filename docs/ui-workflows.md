# Task-oriented web workflows

The v0.6 interface keeps weight editing and research in one local workspace. Its
primary routes are **Start**, **Weights**, **Compare effects**, and **Guided edit**.
Specialized protocols remain available in **Advanced tools**. **Saved results**
and **Export and history** retain the evidence and reversible changes.

## Main flows

| Step | User task | Implemented behavior | Verification scope |
|---|---|---|---|
| 1 | Open a model | Preview checkpoint requirements without replacing the active model; open explicitly; confirm before discarding edits that have not been exported in this session | Real backend metadata, missing-file, model-switch cancellation, and inspection-only flows |
| 2 | Check execution | Queue an exact-load and bounded finite-forward check; distinguish metadata readiness, loaded weights, and a completed check | Actual demo execution job and revision-bound report |
| 3 | Inspect or edit | Select tensor windows and values; use arrow keys with one matrix tab stop; edit, undo, redo, and preserve original files | Actual values, dtype-rounded changes, keyboard events, and source hashes |
| 4 | Compare effects | Choose a single generated-answer dataset, a fixed task suite, or multiple choice; edit labeled rows or import JSON; compare original and edited weights | Actual raw/native-chat generation, task suites, conditional scores, split validation, paired results, and overlap warnings |
| 5 | Propose an edit | Enter target, preservation, and held-out examples; measure a candidate; review results; apply separately | Actual guarded proposal and one revision-checked application |
| 6 | Keep or revisit evidence | Inspect job states, cancelled or partial results, full JSON, saved experiments, edit patches, and checkpoint exports | Actual job queue, cancellation, partial-result download, history, and snapshots |

These are functional checks. No successful browser screenshot, CSS layout audit,
mobile rendering test, screen-reader test, or full accessibility certification
was obtained for this release. A cloud-browser attempt to reach the local app
could not connect and was then blocked by the browser URL security policy.
Source and DOM observations are not substitutes for rendered visual evidence.

## Readiness is specific to the operation

The Start page shows metadata from the model compatibility report. Inspecting a
SafeTensors checkpoint does not require that its architecture can execute. When
execution is unavailable, the page retains weight inspection and export and
shows the blocking requirements with corrective actions.

A collapsed **Open by relative path** form checks or opens known checkpoints beyond the bounded discovery list. The backend still confines every path to the configured models directory. A preview response is shown only if its original selection or path is still current.

**Verify execution** is an asynchronous job. A successful result means exact
parameter binding and a bounded one-token forward pass with finite outputs. It
does not establish answer quality, every research operation, or large-model
memory safety. The result shows its checked revision. Changes invalidate its
current-revision interpretation.

Framework alignment and the restricted linear certificate have their own
capability gates. The interface explains a missing requirement before submitting
an unsupported operation. The server remains authoritative for every operation,
including additional input, token, tensor, and memory limits.

Opening Compare or Guided edit does not load module activations just to display
the page. Module metadata is requested when an internal-feature protocol needs
it, or through the explicit advanced refresh control.

## Structured inputs preserve the experiment

Generated-answer, task-suite, multiple-choice, and guarded-edit forms provide labeled rows.
Users can add and remove examples without authoring JSON. Raw JSON/JSONL editing
and file import remain available inside disclosures.

The row editors preserve dataset wrappers, names, descriptions, other supplied
metadata, leading spaces, capitalization, answer indices, and separate accepted
answers. Each accepted answer has its own text field, including embedded line
breaks. Editing the accepted answer used as the scored target updates that target
too; editing another alias leaves the scored target unchanged. They do not
translate benchmark inputs. Invalid structured documents stay
in the JSON editor rather than being silently repaired.

Removing a correct multiple-choice option clears the answer selection instead
of silently relabeling another option as correct. The user must choose an answer
before running that question. Backend schema and split validation still apply.

Demonstration defaults are available on the built-in demo. When opening a real
checkpoint, unchanged demo defaults in the common workflows are cleared. User
edits to those inputs are retained with a reminder to review them for the new
model. Advanced plans are explicitly labeled as templates to review, not as
model-specific scientific recommendations.

## Compare one dataset or a fixed task suite

**Compare effects** has three choices: **Single dataset**, **Task suite**, and
**Multiple choice**. Returning to the page keeps the selected comparison type.
Task suites do not add a separate navigation route or an apply step.

A task card contains its name, prompts, separate accepted answers, and data
splits. **Add task** and **Add example to this task** keep routine entry in rows.
Collapsed task settings contain the stable task ID, evaluated split, generation
limit, and stop behavior. Imported custom stop markers remain intact and visible;
the advanced JSON editor allows arbitrary supported stop lists. A suite can
contain up to eight tasks, 256 selected examples overall, and 1,024 declared
examples. File import accepts a suite JSON document up to 2 MiB. Dataset wrappers
and JSON-string datasets remain in their original representation when a row is
edited; their names, descriptions, groups, reference answers, and text survive.

**Check tasks and overlap** validates structure and declared text separation.
Its success message distinguishes those checks from model-specific formatting,
context, and token checks, which run before scoring. Editing data immediately
removes its old validation message. A validation response arriving after the
input has changed cannot validate the newer form.

The result first shows the **Equal-task mean · normalized exact match**, with
original/current values, their change, and the paired interval when available.
Each declared task has the same weight, including when example counts differ.
The accompanying table preserves each task's status, selected example count,
original/current score, change, and regression count. Per-task disclosures show
actual before/after answer strings and the frozen prompt-format evidence. Raw
measurements retain other metrics and their intervals. A missing uncertainty
estimate is labeled **Not estimated**; single-example and small-sample limits
remain visible. These summaries describe the declared tasks and do not estimate
variation across all possible tasks, models, or abilities.

Evaluation has no **Apply** button and does not select a winning task or edit.
Failed or cancelled suites show **Overall result unavailable**. Completed tasks
and any completed baseline phase stay available, while unfinished comparisons
remain unmeasured. The UI does not recompute an overall score from only the
completed tasks. **Download** saves the exact backend job envelope, including its
status, error, partial evidence, protocol, restoration, and journal identity.
Running jobs show bounded phase and completed-task progress; cancellation waits
for the current computation and restoration.

## Explicit prompt formatting

Raw text remains the default. Generated-answer inputs offer a collapsed
**Prompt format** section for each single dataset or suite task. Choosing
**Native chat template** exposes an optional system message, an optional named
local tokenizer template, and a three-way thinking option: retain its native
default, explicitly disable, or explicitly enable. Switching back to raw removes
the chat-only values. No template is downloaded or guessed, and an explicit
thinking option requires a selected template that supports that variable.

The server renders and freezes the declared inputs before scientific scoring.
The result disclosure records the requested format, resolved template identity,
exact rendered text and token identities. Source and effective dataset hashes
remain distinct when formatting changes an input. A suite can mix raw and chat
tasks, with each task's protocol kept separate. Unsupported formatting fails
before any task begins its scientific measurement.

These controls apply only to their generated-answer evaluation. Multiple-choice,
guided editing, activation interventions, and other research protocols keep
their own raw-input conventions. An actual local template is not evidence of
answer quality or proof that it matches an unknown training protocol.

## Bounded tensor choices for guided edits

A first tensor in a real checkpoint can be a very large embedding. Selecting it
for browsing must not imply that a full gradient over that tensor is affordable.

Guided edit reads `resources.limits.gradient_tensor_elements` from compatibility
metadata. If the current tensor is eligible, it remains selected. Otherwise, the
UI chooses the smallest editable tensor within that limit and explains the
change. Ineligible tensors show their value counts and reasons in the selector.
If no eligible tensor exists, submission is disabled with the limit explanation.

This is a resource suitability choice. It does not identify a useful ability
circuit or recommend a scientifically effective edit. Large tensors remain
browsable, and bounded directional probes retain their separate limits.

## Result and queue behavior

Results show the measured model revision and concise metrics first. Complete
protocol data remains expandable and downloadable. Negative results, undefined
metrics, incomplete studies, and external-training uncertainty remain visible.

For guarded proposals and cumulative campaigns submitted in the current page,
changing the measured form settings disables application of the old proposal.
Restoring those exact measured settings re-enables the proposal when its model
revision is still valid. No automatic rerun occurs. Reusing an already observed
holdout remains a separate research-integrity limitation.

A proposal loaded without a local submission signature is explicitly identified
as a saved proposal. The user must load its actual recorded experiment inputs
and confirm reviewing them before applying. This does not bind the current form
to those old inputs. Editing the form invalidates that review; model revision
checks still apply. Missing recorded inputs leave saved-proposal application
disabled in the UI.

A completed execution-check report is retained before readiness metadata is
refreshed. If the next queued job already holds the model, readiness and SAE
artifact refreshes wait for the queue to become idle. A temporary metadata-lock
conflict does not discard evidence or count as a lost job-status connection.
Queued jobs can be cancelled directly; running cancellation waits for computation
and temporary-state restoration. Incomplete replication evidence remains
separate from a complete aggregate, as does interrupted task-suite evidence.

Errors are shown inline as well as in dismissible notifications. Open disclosures
and focus in identified input fields survive ordinary redraws. The matrix has a
single tab stop with arrow, Home, and End navigation. These provisions still
require rendered browser and assistive-technology evaluation on target devices.

## Reproduce the functional checks

```bash
python -m pip install -e ".[research,dev]"
npm ci --prefix tests/ui
npm test --prefix tests/ui
```

The v0.6 suite passes **46 named check groups**, including all 38 existing
checks. New groups cover primary-answer synchronization and focus, explicit raw
identity, suite file/row round trips, actual equal-task comparison, failed native
formatting, cancellation after a completed task, real local native-chat
formatting, and mixed raw/chat task independence.

`NWL_TEST_PYTHON` selects a specific Python executable. The suite uses the actual
FastAPI/PyTorch server and temporary model files. Scientific API responses are
not mocked. Download delivery and the native confirmation dialog are adapted for
the DOM environment; one real metadata response is delayed to exercise a
changed-selection race. The response content is not modified. The actual polling refresh callback is traced so a documented metadata-lock
conflict is accepted only on that callback and must later resolve through a
successful polling refresh. Direct read-only test observations of state or SAE
metadata retry only the documented lock-conflict response for at most five
seconds, require success in the same model session, and retain the usual
revision/content assertions. Other unexpected HTTP failures remain test failures.
Model operations, job results, and expected HTTP failures
come from the real backend. The large-tensor selection check uses metadata only
and does not claim to execute a 136-million-element embedding.

The native-format checks create an authored, untrained tiny GPT-2 checkpoint and
local tokenizer with named templates. They verify actual field submission,
system-message rendering, thinking-option handling, frozen identities, and
source-file preservation. The random model is a software fixture, not evidence
of useful model ability. The cancellation check observes real bounded progress
after the first task completes, then cancels a larger second task through the
ordinary UI; no measured API response is substituted.
