# Task-oriented web workflows

The v0.5 interface keeps weight editing and research in one local workspace. Its
primary routes are **Start**, **Weights**, **Compare effects**, and **Guided edit**.
Specialized protocols remain available in **Advanced tools**. **Saved results**
and **Export and history** retain the evidence and reversible changes.

## Main flows

| Step | User task | Implemented behavior | Verification scope |
|---|---|---|---|
| 1 | Open a model | Preview checkpoint requirements without replacing the active model; open explicitly; confirm before discarding edits that have not been exported in this session | Real backend metadata, missing-file, model-switch cancellation, and inspection-only flows |
| 2 | Check execution | Queue an exact-load and bounded finite-forward check; distinguish metadata readiness, loaded weights, and a completed check | Actual demo execution job and revision-bound report |
| 3 | Inspect or edit | Select tensor windows and values; use arrow keys with one matrix tab stop; edit, undo, redo, and preserve original files | Actual values, dtype-rounded changes, keyboard events, and source hashes |
| 4 | Compare effects | Enter generated-answer or multiple-choice examples in labeled rows; optionally import JSON/JSONL; compare original and edited weights | Actual generation, conditional scores, split validation, paired results, and overlap warnings |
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

Generated-answer, multiple-choice, and guarded-edit forms provide labeled rows.
Users can add and remove examples without authoring JSON. Raw JSON/JSONL editing
and file import remain available inside disclosures.

The row editors preserve dataset wrappers, names, descriptions, other supplied
metadata, leading spaces, capitalization, answer indices, and separate accepted
answers. Each accepted answer has its own text field, including embedded line
breaks. They do not translate benchmark inputs. Invalid structured documents stay
in the JSON editor rather than being silently repaired.

Removing a correct multiple-choice option clears the answer selection instead
of silently relabeling another option as correct. The user must choose an answer
before running that question. Backend schema and split validation still apply.

Demonstration defaults are available on the built-in demo. When opening a real
checkpoint, unchanged demo defaults in the common workflows are cleared. User
edits to those inputs are retained with a reminder to review them for the new
model. Advanced plans are explicitly labeled as templates to review, not as
model-specific scientific recommendations.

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
separate from a complete aggregate.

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

The v0.5 suite passes **38 named check groups**.

`NWL_TEST_PYTHON` selects a specific Python executable. The suite uses the actual
FastAPI/PyTorch server and temporary model files. Scientific API responses are
not mocked. Download delivery and the native confirmation dialog are adapted for
the DOM environment; one real metadata response is delayed to exercise a
changed-selection race. The response content is not modified. Model operations,
job results, and expected HTTP failures
come from the real backend. The large-tensor selection check uses metadata only
and does not claim to execute a 136-million-element embedding.
