# Verifying a development build

The public [v0.9.0 release](https://github.com/DAWNCR0W/neural-weight-lab/releases/tag/v0.9.0)
binds the published model and browser observations to its original sources.
The [attempt02 source archive](evidence/v0.9.0-attempt02-source-archive.json)
contains the 45 frozen files from commit
`28da4e5f24a8ef1b5c3ca42c99f14decbac82078` and the hashes of its retained
observation files. The unpacked archive is 1,040,906 bytes and its SHA-256 is
`bad8d25528d9674b9e68f1c3017951d46f99d3805b4d8e23c0a66d1e7e57b2a6`.
The [earlier attempt](v0.9-attempt01-runtime-reference.md) has a separate archive.
Run release-specific reproduction commands from the published v0.9.0 checkout.

## Check distribution contents

From a clean build directory, run the following commands.

```bash
python -m build
python scripts/prepare_release.py --allow-development
```

The check compares the wheel and source distribution with the checkout and
validates retained historical evidence against its archived sources. Only a
verified stable build receives release checksums and a release version marker.
CI uses that marker to select eligible builds for publication.

To reconstruct the attempt02 archive, use a Git checkout that contains the
published commit and an empty destination directory.

```bash
python scripts/archive_v09_sources.py /path/to/new-archive
```

Compare the unpacked SHA-256 above after reconstruction. Compressed transport
hashes may vary across compression library versions.

## Repeat the model experiment

Run the fixed protocol on one pinned model using the current development sources.
Use a separate output directory for each of `gpt2`, `smollm2`, and `qwen2.5`.
The cache and output directories must be outside the source checkout.

```bash
python scripts/validate_development_reference.py \
  --model gpt2 \
  --cache /path/to/model-cache \
  --output /path/to/new-gpt2-run \
  --download
```

The runner archives the current source and the fixed protocol before the first
model forward pass. It records the environment, measured outputs, and
restoration results, including failed or incomplete runs. Use the pinned
environment in the [v0.9 protocol](v0.9-runtime-reference.md) for closer
comparability. Results describe the authored scenarios under the recorded
conditions. They provide no independent estimate of model ability.
