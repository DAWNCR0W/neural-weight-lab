# Releasing a verified version

Only a successful push to `main` can publish a GitHub release. The
[Verification workflow](../.github/workflows/ci.yml) runs Linux and Windows
tests and builds, the evaluation and alignment adapters, the real-server
DOM suite and rendered Chromium checks. The **Workbench verification**
check requires every job to pass. A pull request or manual verification
run cannot publish.

## Prepare the release

1. Follow [Git Flow](../CONTRIBUTING.md). Start `release/X.Y.Z` at the
   verified `develop` commit. Use `hotfix/X.Y.Z` from `main` for a patch.
2. Set the same stable numeric version in `pyproject.toml`,
   `neural_weight_lab/__init__.py`, `tests/ui/package.json` and both
   package version fields in `tests/ui/package-lock.json`. Update the
   changelog and validation record. Add `docs/releases/vX.Y.Z.md`.
3. In a clean checkout with Python 3.11 or 3.12 and the development
   dependencies, run the tests, then build and verify the artifacts.

```sh
python -m build
python scripts/prepare_release.py
```

The preparation step checks the runtime and package versions, wheel
and source contents, reproduction files, release notes, historical
evidence and the absence of bundled weights. It packages the five
[measured Studio examples](why-edit-this-weight.md#re-run-the-five-recorded-examples)
without running a model. Use `--allow-development` only for development
builds. Those builds produce no publication marker.

## Publish and check

Merge the verified pull request into `main`. Leave tag creation to CI.
The release job downloads the Linux build from that same run, verifies
its checksums, creates the tag at the tested commit, and publishes four
assets with the versioned notes.

| Asset | Contents |
| --- | --- |
| `neural_weight_lab-X.Y.Z-py3-none-any.whl` | Installable Python package and workbench UI |
| `neural_weight_lab-X.Y.Z.tar.gz` | Source, documentation, tests and verification scripts |
| `neural_weight_lab-X.Y.Z-reference-evidence.zip` | Five measured example JSON files, an index with hashes, and a guide |
| `SHA256SUMS.txt` | SHA-256 digests of the three files above |

The final step checks the published tag, target commit, asset names,
sizes and [GitHub asset digests](https://docs.github.com/en/rest/releases/assets).
It downloads the four assets, compares their bytes with that CI build
and validates the checksum manifest. A local check needs the GitHub CLI.
Supply the actual release tag and merge SHA, and choose a new or empty
output directory. Omit `--output` for temporary downloads.

```sh
python scripts/verify_published_release.py \
  --repo DAWNCR0W/neural-weight-lab --tag vX.Y.Z \
  --commit FULL_MERGE_SHA --output verified-release
```

Use `--built` with the original CI artifact. A new build can have
different archive timestamps. A retry checks the existing tag against
the workflow commit and compares all four downloads with that run's
Linux artifact. It leaves the existing release and tag untouched.

## Recovery and back-merge

Publication is serialized. An incomplete release, draft, orphaned tag,
or failed authentication requires investigation. The workflow never
overwrites a release or moves a tag. A failed download check may occur
after the publication is visible. Inspect the published state and rerun
only the failed release job with its original build. A different commit,
changed bytes or a missing artifact cannot pass this recovery check.
If the original artifact has expired, the public digests can still be
checked separately, but they cannot prove a match with that build.

Create `sync/vX.Y.Z` from `develop`, merge the published tag and update
the development versions. Merge that verified PR into `develop` and
check that the published commit is reachable. The workflow uses the
built-in short-lived token with write access confined to the release
job. Distribution is through GitHub Releases only.
