# Validation record — 2026-12-07

This record describes checks actually executed for the initial v0.1 source. It is not a model capability benchmark.

## Results

| Check | Observed result |
|---|---|
| Python test suite | **54 passed**, no failures |
| Ruff | All checks passed |
| JavaScript syntax | App and UI harness both passed |
| UI DOM integration with actual FastAPI/PyTorch | **9 check groups passed**, no JavaScript page errors |
| Python wheel build | `neural_weight_lab-0.1.0-py3-none-any.whl` built successfully |

The Python suite contains 24 tensor-engine tests, 20 research-runtime tests and 10 HTTP/integration tests. It uses actual files and executable models. No external model download is needed.

## Environment used

- Linux, Python 3.12.16
- CPU PyTorch 2.15.0+cpu
- Transformers 4.57.6; SafeTensors 0.8.0
- NumPy 2.3.5; FastAPI 0.141.1; Pydantic 2.13.4; Uvicorn 0.52.1
- pytest 9.2.0; Ruff 0.17.6
- happy-dom 21.0.4 for DOM interaction tests

## Important checked invariants

- Editing and temporary research interventions do not change the original SafeTensors bytes.
- BF16/F16 rounding and F64 precision are reflected in the measured intervention.
- Autograd results agree with central finite-difference checks within numerical tolerance.
- Applying an actual edit or measured proposal produces the score previously measured in the temporary model.
- Failed experiments restore the model and do not append persistent edits.
- A stale revision or conflicting patch is rejected atomically.
- Export produces a separate checkpoint that the official SafeTensors library can read.
- Shard/index paths, tensor bounds, request bodies and export paths are validated.
- A custom partial SafeTensors file cannot silently execute a neighboring Hugging Face checkpoint.
- Missing or inconsistent tensor mappings and multiply stored tied-parameter interventions are rejected.
- The real locally generated GPT-2/tokenizer fixture exercises Transformers loading and scoring.
- Experimental snapshots include original checkpoint fingerprints and exact sparse overlays.
- UI actions perform actual HTTP requests and verify backend values, journal records and checkpoint hashes.

## What this validation does not establish

- No RTX 5090, CUDA, MPS or large production checkpoint performance measurement was performed.
- The local host was Linux. A Windows file-change regression was simulated; native Windows execution is delegated to the included CI matrix.
- The UI was checked through DOM interaction with the actual backend. **No real-browser visual rendering or screenshot verification was completed.**
- No general capability improvement, universal semantic interpretation, or global preservation guarantee is claimed.

Two dependency deprecation notices were emitted by the local test tooling (AnyIO/pytest and Starlette/httpx); they did not cause test failures.

## Reproduce

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[research,dev]"
ruff check .
pytest
npm ci --prefix tests/ui
npm test --prefix tests/ui
python -m pip wheel . --no-deps --wheel-dir dist
```

See [UI test instructions](../tests/ui/README.md) for the interpreter override. GitHub Actions is configured for Ubuntu and Windows Python tests, plus Linux DOM integration; CI status is shown by GitHub separately from this local record.
