# Why inspect this weight?

Open **Weight studio** with a local model and start with a prompt whose answer
you recognize. Find a candidate, try a replacement value, and see how the same
change affects fresh examples. Record the prompt, model revision, weight
coordinate, and tested value to reproduce the experiment.

## Run one experiment

1. **Pick a prediction.** Try `The capital of France is` and choose ` Paris`
   from the candidates or enter it as target text, including its leading space.
   Weight studio follows the first token of that continuation. Check what the
   loaded model actually predicts and which tokens are competing.
2. **Open a candidate.** Read where the weight acts, the input activation for
   this prompt, and which tokens move when you edit it. A row of the output
   projection corresponds to a vocabulary token.
   In an independent linear output projection, replacing `W[row, column]`
   changes that token's logit by `(new_value − current_value) × hidden[column]`
   for a fixed prefix, using the effective replacement after rounding to the
   checkpoint's precision. If the output shares weights with input embeddings,
   the same edit can also change how an occurrence of that token is read.
3. **Try a value.** Preview a small change or test zero, then compare the
   probability and the strongest competing tokens. Run a full-model check on
   the selected scalar, or enter a known coordinate inside the model to test it
   directly. Generate before-and-after text when you want to see the downstream
   effect. A probability can move while the same token still wins, and the first
   token that changes can lead to a different continuation.
4. **Repeat on fresh examples before applying.** Try a paraphrase such as
   `France's capital city is`, a nearby control such as `Italy's capital city
   is`, and an unrelated context such as `7 + 5 =`. Also check whether ` Paris`
   gains probability on a prompt where it would be a wrong completion, such as
   `The capital city of Spain is`. Compare each with its own baseline. Apply
   only a value whose observed trade-offs you want, and use the workbench's
   undo action to revert it.

An observation can be as precise as “at this value, the weight makes ` Paris`
more likely on two phrasings of the France prompt, and also moves it up on the
Spain control.” This result points to possible token-level spillover. Keep
each example visible, including small effects and examples that move in the
opposite direction. Target, paraphrase, and control checks come from work on
factual editing and its failure modes. [ROME and CounterFact](https://rome.baulab.info/) · [CounterFact+](https://aclanthology.org/2023.findings-acl.733/)

For the download-free character demo, type `hello` followed by one space and
inspect `w`. Try `welcome` followed by one space as a comparison. The disclosed
training text includes `hello world` and `welcome friend`, so this exercise
illustrates the controls on training examples.

## Read the evidence

| Evidence | How to use it |
| --- | --- |
| Component and coordinate | Locate the scalar in the checkpoint. A token name is directly meaningful on a vocabulary axis. A hidden channel or neuron index needs examples and output evidence. |
| Candidate score | Decide which coordinates to test first. A localization score can disagree with the observed effect of an edit at the same location. |
| Before and after on the same input | See what the tested replacement did under fixed settings. The target probability describes one next-token position. The generated continuation shows what happens when the model then follows its own choices. |
| Generated text and controls | See when the output actually changes, where that change first appears, and which examples are affected beyond the original prompt. |

For internal MLP weights, pay attention to both the input patterns that activate
a channel and the tokens the channel's output can promote. Their relationship
can vary across contexts and subsequent layers. Test the specific replacement
you want to apply, since an effective location depends on the intended edit.
[Does Localization Inform Editing?](https://arxiv.org/abs/2301.04213) · [Geva et al. on vocabulary readouts](https://aclanthology.org/2022.emnlp-main.3/) · [Anthropic's signed neuron output analysis](https://alignment.anthropic.com/2026/neuron-basis-theory/)

The example-first workflow follows the Learning Interpretability Tool's
pinned reference comparison and Neuronpedia's input, internal signal, and
output exploration. Probe short text, keep the reference visible, and use
matched examples to test whether an explanation predicts a new observation.
[LIT comparison guide](https://pair-code.github.io/lit/documentation/ui_guide.html#comparing-datapoints) · [Neuronpedia tools](https://docs.neuronpedia.org/) · [The Building Blocks of Interpretability](https://distill.pub/2018/building-blocks/)

## What the controls actually measure

- **Find weights** runs one literal prefix per prompt, without chat templating.
  Supply up to seven comparisons. Choose an alternative token by clicking it
  or type the continuation, preserving leading spaces. A token may be one
  part of a word. ID and rank disambiguate whitespace and byte fragments.
  The workbench keeps up to four traces in memory per server. A model
  switch clears them and an edit invalidates previous revisions.
- **Output weights** tests which single connection could change the winner.
  A validated FP32/FP64 linear head allows a live probability curve. The
  curve uses a fixed activation, the normalizer of the remaining vocabulary,
  and the trial input before storage rounding. For the selected token the
  solver aims just past its strongest rival by 0.05 logit, inverting direction
  if the token already wins. The first proposed change minimizes comparison
  winner flips, then absolute weight change. A distinct **Less spillover**
  choice is shown only when it improves the pair of comparison flip count
  and largest selected-token probability shift, in that order, within four
  times the smallest viable change. Ineligible comparison rows are excluded
  from this screen. The model then checks **all** submitted prompts.
- **Inside the model** tests one chosen dense MLP layer. The shortlist uses
  up to eight high local contributions from distinct input channels. Where
  supported in the last layer, the target versus rival output rows also
  inform selection. The final order uses independent zeroing runs, sorted by
  absolute change to the selected token's log probability on the first input.
  The top five are shown. This limited search can miss other useful weights.
  The local signal at a position and the effect of changing a shared parameter
  throughout the network are different measurements.
- **Compare values** runs a small grid including zero, the original active
  value, a negative value and the trial. For your own grid, open **Enter
  comparison values**, type up to eight space-separated numbers such as
  `-1 -0.5 0 0.25 0.5` and press Enter. Values that round to the same stored
  number share a row. Each prompt runs once at the current weight, then
  once per distinct replacement. Stop between values to keep the finished
  rows. Choose any row to review its evidence without another forward.
  The vertical mark shows the starting target probability. **Max TV** is
  the largest total variation distance on the other prompts, expressed as
  a percentage. It is half the sum of absolute probability changes over
  the vocabulary. A top answer can stay the same while this value grows.
  There is no control statistic when only the main prompt is provided.
- **Compare text** runs up to eight greedy steps on the main prompt. Check
  the first differing token and any repetition even when the first token
  changed as intended. The JSON download includes stop reasons and token IDs.
- **Test eight more contexts** uses fixed examples and sorts by total
  variation between the complete next-token distributions. Each row names
  its own most affected token. Click a row to test that prompt with the same
  weight and value. The examples can overlap earlier prompts and do not
  constitute an independent validation set. A change in percentage points
  is labeled `pp`. A move from 10% to 25% is +15 pp.
- **Keep in this tab** retains the last 24 pinned trials for the open model
  until refresh. Reopening remeasures the value against the current revision.
  **Download results** saves the prompts, weight, target, measurements
  and any sweep, continuation or extra probes as JSON. Keep the file private
  if the prompts are private. Use **Export** to keep a separate model.
  Preview, comparison and generation leave the workspace patch untouched.

Every applied value is checked using actual before/after forwards on the
current model and checkpoint storage dtype. The fast formula is unavailable
for reduced-precision execution or a tied token present in the input. Internal
discovery requires a supported dense projection. The coordinate path accepts
executable, independently editable floating-point parameters. A whole model
must fit on one configured device. Each prompt is limited to 256 tokens or
the runtime context length, whichever is smaller. Large model latency depends
on device, prompt count, context length and execution precision.

## Run the Qwen example locally

With a local checkpoint in `models/Qwen2.5-1.5B`, size the runtime limits to
your machine. A CPU configuration used for testing was

```sh
nwl serve --open-model Qwen2.5-1.5B --device cpu --execution-dtype reference \
  --max-runtime-parameters 1600000000 --memory-budget-mb 15000
```

For a managed download, start the server with the same limits and omit `--open-model Qwen2.5-1.5B`. Open `Qwen/Qwen2.5-1.5B` from Model library, then select Weight studio.

Choose **Days in a week** in Weight studio or open
[the English trial](http://127.0.0.1:8765/?lang=en#studio-example).
The target is deliberately wrong. Compare how much more likely `8` becomes
after `1 week = ` with the change on `3 + 4 = `. Keep the trailing spaces.
The [English run](evidence/qwen-week.json) lists the checkpoint hashes,
four exact inputs, the tested coordinate and the before and after probabilities.

Each translated README runs a separate experiment using its own inputs.
A different input can select a different coordinate and trial value.
The preset reruns the model with your checkpoint and current session edits.
Compare results on the same hardware and precision settings when reproducing a run.

The earlier internal-weight example is still available in Korean through
`/#studio-ko-example`. It tests `model.layers.27.mlp.down_proj.weight[752, 6305]`
on three greetings and a math control. On other models, `#studio-example`
runs the arithmetic example. No automatic example commits an edit.

## Open a recorded trial

Choose **Open trial** and select a Weight Studio JSON file of up to 8 MiB.
Downloads from v0.10 and the five JSON examples in the release archive also
work. Review the prompt text, token ID, model name, tensor coordinate and
value. New files also record the compute dtype and device. If either
differs, Studio shows the difference before replay and alongside the result.
The five archived examples carry the precision policy (`reference`), while
v0.10 Studio downloads carry the dtype and may omit the device. Studio
compares only available settings. Cancel returns to the previous draft
without running the model.

**Test on** runs the selected value on the open checkpoint and current
revision. It keeps spaces in the one-line prompts, checks the text for the
saved token ID and obtains a fresh preview. Old sessions and edit approvals
are never restored. Compare the number of matching top token IDs and the
largest difference in target probability over the before and after predictions.
Repeated sweeps, continuations and additional probes are optional, separate
actions. Applying a change still requires **Apply 1 weight**.

Names and matching predictions cannot establish file identity. The five
published examples provide a separate check of the recorded local files.

## Re-run the five recorded examples

Use Python 3.11 or 3.12 with the research extra installed from this checkout
or the source distribution. Supply an existing local Qwen2.5-1.5B directory.
The following example assumes the machine has room for a reference CPU run
with 1,543,714,304 parameters. The memory budget covers known buffers. Leave
additional space for activations, loading and the operating system.

```sh
NWL_MAX_RUNTIME_PARAMETERS=1600000000 NWL_MEMORY_BUDGET_MB=15000 \
  python scripts/verify_workbench_examples.py --model models/Qwen2.5-1.5B
```

The command uses four CPU threads by default and never downloads a model.
It checks SHA-256 for `config.json`, `model.safetensors` and `tokenizer.json`
before and after replay. It checks both the current and replacement weights,
the top and selected token IDs and texts, and their probabilities on all 20
inputs. The absolute probability tolerance is `1e-5`. A mismatch exits nonzero.
These checks do not cover unlisted files, other models, GPU numerics or
general model quality.

## When the top token changes across devices

For the [recorded English example](evidence/qwen-week.json), the prompt is
`1 week = ` with a trailing space. Change `model.embed_tokens.weight[23,222]`
from `0.052978515625` to `0.51171875`. The following measurements use the same
Qwen2.5-1.5B files with PyTorch 2.16.0 and Transformers 5.27.1.

| Execution | Probability of `8` before | After | Top token before and after |
| --- | ---: | ---: | --- |
| CPU, reference FP32 | 0.8481% | 37.7697% | `7` to `8` |
| CPU, native BF16 | 0.8195% | 31.0876% | `7` to `7` |
| Apple GPU, reference FP32 | 0.8481% | 37.7708% | `7` to `8` |
| Apple GPU, native BF16 | 0.8994% | 35.9590% | `7` to `7` |

The top token on all three comparison inputs stayed the same in each run.
The target probability rose in every run. Close scores can still change
order when the precision or kernels change. Use the recorded CPU settings
to check the published numbers.

To measure these differences, run a separate comparison on a machine with
enough memory. Choose `cpu`, `mps` or `cuda` and `reference` or `native`.

```sh
NWL_MAX_RUNTIME_PARAMETERS=1600000000 NWL_MEMORY_BUDGET_MB=15000 \
  python scripts/verify_workbench_examples.py --model models/Qwen2.5-1.5B \
    --compare-device mps --precision native
```

The comparison reports `compared`, the actual device and dtype, each
changed top token ID and the largest difference in the probability of
the same target token. Prompt numbers start at 1. A changed winner is an
observation. File hashes, target identity, coordinates, stored values,
finite probabilities and restoration still have to match the checks.
Only the default CPU reference command can report `passed`.
