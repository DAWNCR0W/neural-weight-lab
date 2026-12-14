# Contributing to Neural Weight Lab

## Run the demo locally

Use Python 3.11 or 3.12 for a development environment comparable to CI.
Activate a virtual environment, install the research and development extras,
then start the offline demo.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[research,dev]"
nwl serve --demo
```

Open [the local workbench](http://127.0.0.1:8765). In Windows PowerShell,
activate the environment with `& .venv\Scripts\Activate.ps1`, then run the
same install and demo commands. See
[runtime setup](docs/workbench-reference.md#try-the-development-workspace) for CPU and CUDA
installation notes.

## Check a change

```sh
python scripts/check_repository_language.py
ruff check .
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
```

Set the same two environment variables before running pytest in PowerShell
(`$env:HF_HUB_OFFLINE = "1"` and `$env:TRANSFORMERS_OFFLINE = "1"`).
For workbench changes, use Node.js 22 as in CI and run the real-server DOM
integration suite.

```sh
npm ci --prefix tests/ui
npm test --prefix tests/ui
```

The [UI test guide](tests/ui/README.md) covers rendered browser checks.
When changing packaged files or entry points, run `python -m build` and
`python scripts/prepare_release.py --allow-development`. The evaluation
and alignment adapters have separate optional environments in
[CI](.github/workflows/ci.yml).

## Provide a reproducible example

Describe the task you attempted, the inputs you used, and the behavior you
observed. If reporting a weight effect, include the checkpoint revision,
prompt and target, tensor and indices, before and after values, device,
and precision when you can share them. Indicate whether the values come
from an analytical calculation, an estimate, or a model replay.

Use the demo or a small synthetic checkpoint for a reproducible report.
Keep local checkpoints, private prompts, session tokens, and exported
model files out of commits and public issue attachments. For security
reports, follow the [security policy](SECURITY.md).

## Translate the workbench

Use the globe in the top bar to test a language. A link such as
`http://127.0.0.1:8765/?lang=es#studio` selects Spanish for that page.
An explicit link takes precedence over the saved choice, then the browser
language list. Automatic clears the saved choice. English is the fallback.

Keep the English text as the key in `neural_weight_lab/static/i18n-*.js`.
Provide four plain-text translations in the order `ko`, `ja`, `zh-CN`, `es`.
Keep every named placeholder, such as `{count}`, in each translation.
Translate at render time and escape dynamic text before inserting it into
HTML. Leave prompts, literal examples, model output, tensor names, numeric
inputs, protocol values and raw evidence untouched. New catalogs must be
included in `static/index.html` before their consumers.

Keep the language links, local heading anchors and executable examples in
the five root README files in sync. After installing UI test dependencies,
run `npm run test:i18n --prefix tests/ui` and `pytest tests/test_localization.py`.
Use the browser smoke test to exercise a live switch with an edited draft.
