# Download a model from Hugging Face

Open the model library in Neural Weight Lab and search for a model by name or owner. Choose a result, or enter a repository ID such as `Qwen/Qwen2.5-0.5B-Instruct`. Inspect the files to see the exact Hub commit, files and disk space before downloading. A branch or tag such as `main` is resolved to that commit at inspection time. Inspect again whenever you want the latest revision. See the [Hugging Face Hub API documentation](https://huggingface.co/docs/hub/en/api).

For a source checkout, run `python -m pip install '.[hub]'` if the server reports missing Hub dependencies.

For a private or gated model, sign into Hugging Face and obtain access from the model page. Provide a read token with access to that repository in the library, or start the server with `HF_TOKEN` set. The server also recognizes `HUGGING_FACE_HUB_TOKEN`. The token is used for that Hub request and, when you start a download, for the duration of that job. It is absent from local model records and download status. `HF_HUB_OFFLINE=1` disables browsing and downloads. See the [Hub gated-model guide](https://huggingface.co/docs/hub/models-gated).

## Which files are installed?

- A SafeTensors download installs a standalone checkpoint or the index and every shard named in it. It includes recognized configuration, tokenizer and chat template files when present. Python files, pickle weights and unrelated repository contents are skipped.
- If a repository offers GGUF, select the quantization file before downloading. A split GGUF selection includes the other parts. Use the model library to check the supported actions for that file.
- The local model directory contains each completed download below `hub/`. The app verifies each planned file size, available SHA-256 checksums, and basic checkpoint integrity before it makes the directory visible. Download size and model runtime memory are distinct. Consult **Check requirements** before opening a large checkpoint.

Progress shows bytes and file counts. Only one Hub download runs at a time per server. Cancel stops the transfer at the next chunk or network timeout and clears its partial files. Completed models remain available across server restarts. A failed or cancelled run can be started again from the plan while it remains valid.

## Manage local downloads

Move a managed model to **Trash** to remove it from the local checkpoint list while retaining its files. Open another model first if the current workspace uses that download. Use **Restore** from the library to return it to its previous path. Trash retains disk usage. Files in externally added checkpoints are outside the download manager.

The model page links to its license and usage terms. Review those terms before using or sharing the model. See the [Hub model-download guide](https://huggingface.co/docs/hub/en/models-downloading).
