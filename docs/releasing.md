# Releasing a verified version

The Verification workflow builds and tests the same commit on Linux and Windows, exercises the real offline harness adapter, and runs the DOM UI integration on Linux. Both matrix builds run `scripts/prepare_release.py` to check runtime/package versions, package contents against the checkout, source reproduction files, versioned release notes and the absence of bundled model weights. The script requires Python 3.11+ and adds SHA-256 checksums to the build artifact.

A successful **push to main** then runs the release job. Pull requests and manual verification runs cannot publish. The job downloads the Linux artifact from the same workflow, verifies its checksums, and creates the version tag at the exact tested `GITHUB_SHA`. It publishes a wheel, source distribution and `SHA256SUMS.txt` using `docs/releases/vVERSION.md` as the notes.

## Next version

1. Update the version in `pyproject.toml` and `neural_weight_lab/__init__.py`, plus the UI test package metadata.
2. Add concrete notes at `docs/releases/vVERSION.md` and update the changelog and validation record.
3. Run the required tests and open a pull request. Merge after its checks pass.
4. Confirm the main workflow and published release, including the tag's commit and all three attached assets.

The publisher uses the workflow's short-lived built-in token with `contents: write` scoped to the release job. Other jobs retain read-only contents permission. No personal token is required, and repository credentials are not persisted by its checkout.

Publishing is serialized. An already published version is left unchanged only when all three expected assets are present. An existing draft or orphaned version tag causes a failure requiring explicit review; it is never overwritten or moved. An authentication or network failure is not treated as permission to create a duplicate release. A failed publish job can be inspected and, once its concrete failure is addressed, retried through GitHub Actions.

This workflow publishes GitHub releases only. It does not publish to PyPI, include model weights, or run generated model code.
