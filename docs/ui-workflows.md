# Task-oriented web workflows

The development interface keeps weight editing and research in one local workspace. Its
primary routes are **Start**, **Weights**, **[Weight atlas](atlas.md)**, **Influence map**, **Compare effects**, and **Guided edit**.
Specialized protocols remain available in **Advanced tools**. **Saved results**
and **Export and history** retain the evidence and reversible changes.

The main manual path is **Layer → Expert → Component → Preview change → Apply**.
It shows the exact cell/window scope, then offers **Undo this change** and
**Compare effects**. Dense models use the same preview controls with a tensor
selector. See [expert editing](expert-workbench.md) for the supported layouts,
numeric limits and distinction between checkpoint identities and abilities.

## Working with a local session

Choose **Inspect weights** on Start. The small matrix uses the current window
and scales intensity by its largest absolute value. It does not indicate which
weights matter for a task. The theme preference stays in this browser. Weight
changes stay on the local server until the model is replaced or the server stops.

**Change model** takes you directly to checkpoint selection. Checking the
requirements leaves your session intact. The browser sends the observed model
session and revision when opening a model, editing, importing, or exporting.
If a different tab changes the workspace first, the server rejects the stale
request. Reload the workspace and review the active model before trying again.
A reload can discard unsent form drafts. Older API clients can omit the context.
This remains a single-user workspace.

**Influence map** can start with the selected cell or with examples. Choose
**Find weights** to screen projections or **Inspect weights** to test cells.
Choose **Open in Weights** to navigate to a measured coordinate. Open a prompt
to compare the original and temporary output, then select **Increase** or
**Decrease** to see whether the effect reverses. **Search saved** finds
recorded coordinates across sessions. Use [the guide](influence.md) to
interpret group summaries, discovery scores and pair interactions.

**Compare effects** keeps original and edited outputs next to each other.
Filter the review by changed output, improvement, regression or missing
measurements. For generated answers, you can also find rows that reached
the token limit. A filter only changes what is displayed. Download the
original result for the complete evidence.

**Guided edit** shows the measured change and the required threshold for each
check. If you change a draft after measuring, you can restore the submitted
settings for that proposal while its session and revision are current.
When a job status update fails, retry it from the job panel before resubmitting.
Queued cancellation and restoration of temporary edits take different amounts
of time.

**Saved results** searches record metadata, including checkpoint, type, session,
revision and record ID. The list loads bounded summaries. Expanding a JSON
preview fetches the individual report. Use **Download full record** for the
complete file, including values beyond a truncated preview.

**Export and history** shows the last exported revision in this browser tab.
Choosing a patch displays the file and entry count. Cancel keeps the workspace
unchanged. **Check and apply** validates the source fingerprint and every
entry on the server. A patch download does not confirm a checkpoint export.

## Main flows

| Step | User task | Implemented behavior | Verification scope |
|---|---|---|---|
| 1 | Open a model | Preview checkpoint requirements without replacing the active model; open explicitly; confirm before discarding edits that have not been exported in this session | Real backend metadata, missing-file, model-switch cancellation, and inspection-only flows |
| 2 | Check execution | Queue an exact-load and bounded finite-forward check; distinguish metadata readiness, loaded weights, and a completed check | Actual demo execution job and revision-bound report |
| 3 | Inspect or edit | Choose an expert/component or tensor; preview one value or the displayed window; apply separately, undo and preserve original files | Exact native layout, actual storage-rounded values, stale-preview rejection, one atomic Undo group and unchanged source hashes |
| 4 | Compare effects | Choose a single generated-answer dataset, a fixed task suite, or multiple choice; explicitly link related task inputs when needed; edit labeled rows or import JSON; compare original and edited weights | Actual raw/native-chat generation, independent/linked task suites, conditional scores, split validation, paired results, and overlap warnings |
| 5 | Propose an edit | Enter target, preservation, and held-out examples; measure a candidate; review results; apply separately | Actual guarded proposal and one revision-checked application |
| 6 | Keep or revisit evidence | Inspect job states, cancelled or partial results, full JSON, saved experiments, edit patches, and checkpoint exports | Actual job queue, cancellation, partial-result download, history, and snapshots |

The functional suite exercises the common and expert workflows against the real
backend. A separate Chromium runner checks actual rendering and keyboard
interaction at fixed desktop, tablet and mobile viewport sizes. Its report and
screenshots provide separate evidence when that runner passes; DOM results
alone do not establish CSS layout, physical-device or screen-reader behavior.
See the reproduction commands below. Neither runner certifies accessibility.
Version-specific observed counts and source identities are recorded in
[v0.9 validation](validation-v0.9.md).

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
Each declared task has the same weight. Independent v1 suites permit different
example counts; linked v2 suites require one member per case in every task.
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

### Link related inputs without adding a new workflow

Independent tasks remain the default. Use linked cases when several fixed tasks
contain corresponding inputs for the same underlying question or subject:

1. Open **Compare effects → Task suite → Related inputs** and choose
   **Related inputs · paired cases**. The section is collapsed by default.
2. Give every selected row an explicit **Stable example ID**. Stable task IDs
   remain in each task's settings. Importing rows without IDs leaves them
   unchanged and asks the user to author the IDs before linking them.
3. Enter the same **Case ID** for one corresponding selected row in every task.
   Every selected row must belong to exactly one case. No links are inferred
   from text, group labels or positions.
4. Choose **Check tasks and overlap**, then **Compare original and edited**.
   Validation identifies unassigned, duplicated, missing or unselected members.
5. Inspect **declared cases** separately from **answer pairs**. Expand **Linked
   case outcomes** to inspect all-correct cases, regressions and answer changes.
   Use **Download task setup** inside the JSON disclosure to save the declaration.

Prompt and accepted-answer edits preserve membership. Explicit stable-ID
changes update their references. Added rows/tasks remain unassigned; removal
controls explicitly remove the corresponding input and its case links.
Changing a split keeps existing links until they are corrected. Returning to
independent mode cannot silently discard a nonempty map: the explicit
**Remove all case links and use independent tasks** control handles that action.
Invalid maps and duplicate JSON keys remain available for correction instead of
being silently rebuilt. Reordered imports retain the same ID-based membership.

The **Paired case interval** resamples complete declared cases jointly across
the fixed tasks. The report explains that independence between cases is an
assumption; a one-case interval is **Not estimated**, and small-sample and
degenerate warnings remain visible. All-correct means every tested member
matches its frozen answer rule. Correctness consistency includes all-wrong
cases and does not establish truth or semantic agreement. Answer changes compare
each member's original and current completion, with the recorded normalization.

Linkage declares related content; it does not validate semantic paraphrases or
prove independence. The reference protocol uses authored instruction variants
with unchanged source questions/passages; its completed public study retains
negative or unchanged answer outcomes.
The same model readiness and generation restrictions apply as for an independent
suite. See [linked-case evaluation](linked-evaluation.md) for the complete
contract and [model compatibility](model-compatibility.md) for execution limits.

## Review the answers and how generation stopped

Single-dataset and task-suite comparisons show **How generation ended** beside
existing scores. Counts distinguish a model EOS token, a declared stop marker,
a token limit, and missing historical termination evidence. The summary also
separates matching strings that stopped from matching strings at the token cap.
A higher target likelihood alongside a lower match score stays visible.

Open **Review measured answers** to read exact original/current returned strings,
generated-token counts and recorded stopping reasons. Each example retains its
measured prompt and accepted answers in a nested disclosure. Missing or partial
measurements remain explicit. Spaces, line breaks and reference answers are not
rewritten, and these views do not change the existing scoring rule.

An EOS or declared stop is an observation, not proof that an answer is complete
or correct. A token-capped answer may have continued. Related task answers still
count as separate answer observations in these diagnostics; the linked-case
sampling unit used for uncertainty remains unchanged.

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

## Keep unsubmitted weight edits through redraws

An unsubmitted coordinate value, row/column address, or window transformation
remains intact when the display mode or navigation redraws the same editing
context. Empty in-progress fields remain empty. These drafts do not change the
checkpoint until the user submits the form.

Coordinate drafts are bound to the selected coordinate, tensor, session and
revision. Window and transform drafts are bound to their visible window as
well. Selecting a different target, opening another model or completing an edit,
undo or redo resets the affected draft to the current stored value or form
default. A draft cannot silently move to a different weight or checkpoint.

Window and tensor navigation commits the displayed coordinates only after a
successful read. A failed request leaves the existing values and mutation target
aligned while the invalid draft remains available for correction. If an edit
succeeds but refreshing its current values fails, the numerical editor is
removed until a tensor is read successfully; old values are not shown as current.

Focus restoration distinguishes identically named controls in different forms
and preserves ordinary prompt/path fields, cursor selection and identified
buttons. Native submission reads the visible form and displays the actual
storage-rounded result after successful application.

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
single tab stop. Arrows move across window boundaries. Home and End go to row edges, Ctrl or Command with Home or End goes to tensor edges, and Page Up or Page Down moves by a window. These provisions still
require rendered browser and assistive-technology evaluation on target devices.

## Reproduce the functional checks

```bash
python -m pip install -e ".[research,dev]"
npm ci --prefix tests/ui
npm test --prefix tests/ui
```

The current suite passes **57 named check groups**, including all 50 v0.7 groups.
Seven new groups cover unsubmitted drafts, target/session resets, focus and cursor
restoration, atomic navigation after failed reads, and visible single-dataset/suite
answer diagnostics.

The four v0.7 groups cover explicit case setup and rejected ambiguous
links; stable IDs and membership across edits/additions/removals/imports;
setup download, actual validation and focus preservation; and an actual linked
comparison with case-level results, history, exact downloads and restoration.
Assertions also cover ID-less inputs and duplicate JSON keys. The completed run
reported no JavaScript errors or unresolved metadata conflicts.

The retained v0.6 groups cover primary-answer synchronization and focus,
explicit raw identity, suite file/row round trips, actual equal-task comparison,
failed native formatting, cancellation after a completed task, real local
native-chat formatting, and mixed raw/chat task independence, alongside the
earlier weight/edit/research workflows.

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

### Separate rendered Chromium check

```bash
python -m pip install playwright
python -m playwright install chromium
python tests/ui/browser_smoke.py --output-dir test-results/browser
```

An already installed Chrome can be selected with `--browser-executable` or
`NWL_BROWSER_EXECUTABLE`; the runner otherwise checks common local executable
locations. `NWL_TEST_PYTHON` selects the real backend Python. It launches its own
temporary offline demo and does not use a user's running workspace or substitute
API responses. A missing browser or failed assertion is a test failure, not a
skip or a successful visual check.

The runner checks all seven navigation routes and the expert preview at 1440, 768,
390 and 320 CSS pixels, including document overflow, native form submission,
actual rounded edits/undo, coordinate keyboard navigation, draft preservation,
measured answer details and mobile-menu Escape behavior. It writes `report.json`,
`server.log` and seventeen desktop/mobile screenshots for review. Screenshot creation
is not itself a visual-quality judgment; inspect the retained images separately.
These are headless Chromium viewport checks, not physical-device, Safari,
Firefox, touch-assistive or screen-reader verification.

The initial local v0.8 browser attempt found only a Chromium wrapper without its
binary. Installing the browser from Playwright's official CDN returned HTTP 403.
That attempt is not counted as rendered verification; completed hosted reports
must be identified separately in the release validation record.
