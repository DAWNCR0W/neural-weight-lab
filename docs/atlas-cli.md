# Weight Atlas command line

A scan estimates the change in mean target-token log probability when any
stored, executable floating-point parameter is set to zero. Each example
has its own score for each included coordinate. Scores are signed estimates
stored in bfloat16. Use an influence experiment to check a suspected effect
by changing the selected weight and measuring the model again.

## Build or resume a scan

Install the research extra and open a local executable SafeTensors checkpoint
with its tokenizer and model configuration. For a guided start, list the
built-in plans for that checkpoint.

```sh
nwl atlas models/Qwen2.5-1.5B --presets
```

Pass `--preset 'Displayed name'` or supply a plan file to control the prompts and
the capabilities they represent. Preserve leading spaces where the target is
a continuation of the prompt.

```json
{
  "name": "Arithmetic and geography",
  "examples": [
    {"prompt": "The sum of 17 and 8 is", "target": " 25", "group": "addition"},
    {"prompt": "14 + 5 =", "target": " 19", "group": "addition"},
    {"prompt": "The capital of Japan is", "target": " Tokyo", "group": "capitals"}
  ]
}
```

```sh
nwl atlas models/Qwen2.5-1.5B --plan behavior.json --device cpu \
  --execution-dtype native --max-runtime-parameters 2000000000 --memory-budget-mb 12000
```

Each example uses two bytes of score storage per covered coordinate, plus
summary metadata. Three examples for 1.54 billion coordinates use about
9.3 GB of raw scores. While scanning, allow peak memory for the loaded
checkpoint, gradients and activations. The runtime memory budget covers
known buffers. Total process memory also includes allocator, operator and
framework overhead.

JSON is printed to stdout unless you pass a new path in `--output`. The result
includes the scan ID and the committed example indices. Use `--list` to find
the ID again after interrupting a scan. The workspace defaults to `.nwl`.
Pass the same `--workspace` to `nwl serve` to view the result in the app.

```sh
nwl atlas models/Qwen2.5-1.5B --list
nwl atlas models/Qwen2.5-1.5B --resume "$SCAN" --device cpu \
  --execution-dtype native --max-runtime-parameters 2000000000 --memory-budget-mb 12000
```

Run or resume with the same checkpoint, tokenizer files, execution device
type, precision and package versions. If the scan used `--patch`, pass the
same patch when reading or resuming it.

## Search and inspect

```sh
nwl atlas models/Qwen2.5-1.5B --scan "$SCAN" --search 'weights for addition' --limit 12
nwl atlas models/Qwen2.5-1.5B --scan "$SCAN" --matrix
nwl atlas models/Qwen2.5-1.5B --scan "$SCAN" \
  --coordinate 'model.layers.27.mlp.up_proj.weight[2181,503]'
```

Use `--group`, `--layer` and `--direction` to narrow a search. The coordinate
profile includes scores for every completed example and possible connections
to neighboring components. These structural connections can guide a
follow-up intervention. Select one example for neighbor analysis with
`--example INDEX`, where example indices start at zero.

Use `nwl atlas MODEL --scan ID` on its own for metadata, including tensor
shapes, names, aliases, flat coordinate offsets and reasons for exclusions.

## Export scores

Write the scores for a completed example to a new flat little-endian float32
NumPy array. The values retain the original bfloat16 score precision. The CLI
streams the array in chunks and supports a memory-mapped read with
`numpy.load(path, mmap_mode="r")`. The array uses four bytes per coordinate.
The scan metadata provides offsets for a whole-atlas export. For an export
limited by `--tensor`, offsets start at zero in that tensor's row-major order.

```sh
nwl atlas models/Qwen2.5-1.5B --scan "$SCAN" --export --example 0 \
  --tensor 'model.layers.27.mlp.up_proj.weight' --start 1024 --count 2048 \
  --output layer27-example0.npy
```

Omit `--tensor`, `--start` and `--count` to export all coordinates for the
example. Use the example's prompt and target from the scan metadata when
interpreting the array.

## Split examples across workers

Each worker loads its own full checkpoint and analyzes its assigned examples
independently. Use a shared workspace, identical plan and checkpoint,
matching runtime versions and precision, and a filesystem that supports
exclusive file creation and atomic rename. Each worker should target its own
GPU and receive disjoint zero-based example indices. Both commands below can
run at the same time when the machine has two compatible GPUs.

```sh
CUDA_VISIBLE_DEVICES=0 nwl atlas models/Qwen2.5-1.5B --workspace /shared/nwl \
  --plan behavior.json --examples 0 1 --device cuda --execution-dtype native \
  --max-runtime-parameters 2000000000 --memory-budget-mb 12000 &
CUDA_VISIBLE_DEVICES=1 nwl atlas models/Qwen2.5-1.5B --workspace /shared/nwl \
  --plan behavior.json --examples 2 --device cuda --execution-dtype native \
  --max-runtime-parameters 2000000000 --memory-budget-mb 12000 &
wait
```

The workers publish separate completed examples to the same scan. Review
`--list` for committed progress and use `--resume ID` for any remaining
examples. Workers distribute examples across independent model instances.
Each device needs enough memory to run a full instance.
