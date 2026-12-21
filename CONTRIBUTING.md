# Contributing to Neural Weight Lab

## Git Flow

`main` is the default branch for stable installations. Start regular work from
`develop` and explicitly choose **develop** as the pull request base. Both
branches require a current PR and the **Workbench verification** check.
GitHub deletes merged topic branches. Use merge commits so the release tag
and individual commits stay reachable from both branches.

| Work | Start from | Branch | PR base |
| --- | --- | --- | --- |
| New functionality | `develop` | `feature/<topic>` | `develop` |
| Fixes, docs, maintenance | `develop` | `fix/`, `docs/`, `chore/` or `dependabot/` | `develop` |
| Release | `develop` | `release/X.Y.Z` | `main` |
| Urgent patch | `main` | `hotfix/X.Y.Z` | `main` |
| Bring a release back | `develop` | `sync/vX.Y.Z` | `develop` |

```sh
git fetch origin
git switch --no-track -c feature/my-change origin/develop
# Edit, test and commit the change.
git push -u origin feature/my-change
gh pr create --base develop
```

For a Dependabot security PR targeting the default branch, retarget it to
`develop` or integrate the fix into a versioned hotfix from `main`. The
branch and package version check runs again when the PR base changes.

### Publish a version

1. Cut the release branch from the tested integration commit. For a hotfix,
   increment the patch number of the current stable release by one.
2. Set the matching stable version in `pyproject.toml`,
   `neural_weight_lab/__init__.py` and both UI package files. Update
   `CHANGELOG.md` and add `docs/releases/vX.Y.Z.md`. In a clean checkout run
   `python -m build` and `python scripts/prepare_release.py`.
3. Merge the verified PR into `main`. The push workflow builds and checks
   the distributions again, creates the tag at the merge commit and
   publishes the wheel, source archive, example evidence and SHA-256 sums.
   Leave tag creation to CI. [Check the tag and downloaded assets](docs/releasing.md#publish-and-check)
   against the original workflow build.
4. Create `sync/vX.Y.Z` from the latest `develop`, merge the published tag,
   and keep or advance the development version (`X.Y.Z.dev0` in Python and
   `X.Y.Z-dev.0` for the UI). Open a PR back to `develop`. Include all
   release and hotfix changes, even if development has already moved on.

Historical `research/` branches and the v0.9 publication branch retain
workflow-specific names. Original development histories for v0.2 through
v0.8 are available under `refs/tags/archive/`. Release tags use `vX.Y.Z`.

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
`http://127.0.0.1:8765/?lang=es#studio` selects Spanish for that visit.
An explicit link takes precedence over the saved choice, then the browser
language list. Automatic clears the saved choice. English is the fallback.

Keep the English text as the key in `neural_weight_lab/static/i18n-*.js`.
Provide four plain-text translations in the order `ko`, `ja`, `zh-CN`, `es`.
Keep every named placeholder, such as `{count}`, in each translation.
Translate at render time and escape dynamic text before inserting it into
HTML. Localize the built-in examples before a run. Preserve exact user inputs,
measured prompts, model output, tensor names, numeric inputs, protocol values
and raw evidence when changing the interface language. New catalogs must be
included in `static/index.html` before their consumers.

Keep the language links, local heading anchors and executable examples in
the five root README files in sync. Use the matching banner, demo GIF and
screenshots from `docs/images`. Capture each trial in the target language
and record its actual inputs and measurements in `docs/evidence`. Different
prompts can change the selected weight, even on the same checkpoint.
After installing UI test dependencies,
run `npm run test:i18n --prefix tests/ui` and `pytest tests/test_localization.py`.
Use the browser smoke test to exercise a live switch with an edited draft.

## Verification on pull requests

The **Workbench verification** check combines the Linux and Windows tests,
the two optional integration jobs and the Chromium run. Check the individual
job logs for failures. A skipped or cancelled dependency also blocks the
combined check. Publishing a release runs separately on eligible main pushes.
