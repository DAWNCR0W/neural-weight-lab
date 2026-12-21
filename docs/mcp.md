# Use Neural Weight Lab through MCP

The MCP server connects to an already running Neural Weight Lab on
`127.0.0.1`. It shares the same checkpoint, active weights and revision
visible in the browser, so you can inspect each experiment in the workbench.
Inference and replay run on the workbench's configured device.

Install the optional MCP dependency. The server uses the official v1
[Python SDK](https://pypi.org/project/mcp/1.26.0/) and its
[stdio transport](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports).

```sh
pip install '.[mcp,research]'
nwl serve --demo --port 8765
```

Run the install command from a source checkout. For a local checkpoint, start `nwl serve` with its model directory or use the
workbench to open a model. Set the device and size limits on the workbench
process.

## Connect a local MCP host

Configure the host to launch the following stdio command. Use the absolute
path to `nwl-mcp` if the host cannot find your Python environment.

```json
{
  "mcpServers": {
    "neural-weight-lab": {
      "command": "nwl-mcp",
      "args": ["--port", "8765"]
    }
  }
}
```

Keep the workbench running while the host is connected. The server accepts a
local `--port` and an optional `--timeout` from 1 to 600 seconds for workbench
HTTP requests. For a checkout that has the SDK installed, you can run
`python -m neural_weight_lab.mcp_server` with the same arguments.

For a host that supports agent skills, install the companion
[Neural Weight Lab skill](../skills/neural-weight-lab/SKILL.md) from the checkout.
For example, with Codex on macOS or Linux, copy `skills/neural-weight-lab`
to `~/.codex/skills/neural-weight-lab`. Keep the tool bridge and the workbench
on the same port. Connecting the host and granting edit access are separate
choices. The host is responsible for requesting any required user approval.

## Inspect, trace and replay

Start with `model_summary`. Pass its `session_id` and `model.revision` as
`session_id` and `revision` on model operations. Read the summary again after
switching checkpoints, applying changes, or undoing a change. Recreate prompt
traces at the updated revision.

| Tool | What it returns |
| --- | --- |
| `list_models` | Checkpoint names and paths relative to the configured model directory. |
| `model_summary` | The active checkpoint metadata, revision and available execution settings. |
| `list_tensors` | Tensor names and shapes with optional substring search and pagination. |
| `tensor_window` | Current and original values for a bounded flattened matrix window. |
| `predict` | A short greedy continuation and the ID of its saved workbench experiment. |
| `studio_trace` | A trace ID, next-token options and layers available for inspection on up to eight prompts. |
| `studio_select` | Readouts for the next-token ID or first token of selected target text in a trace. |
| `studio_inner` | Internal weight candidates tested by Studio for the selected token and optional layer. |
| `studio_inspect` | Value and available mechanism for one tensor coordinate. |
| `studio_check` | An immutable scalar preview and the result of a full model replay with that replacement. |
| `studio_compare` | Compare up to eight distinct values at one coordinate against one fresh baseline. The reply keeps each requested value and preview in order. Equal stored values share a measurement. |
| `inspect_patch` | A page of the in-memory sparse edits with the base checkpoint fingerprint. |

Use `studio_trace` with `prompts` and either `target_id` or `target` to
capture new inputs. Pass its `trace_id` into subsequent Studio calls. Use
zero-based `indices` in the original tensor shape for coordinate operations.
Set `tokens` to include a greedy continuation when checking or comparing a
candidate. The temporary change is restored after its replay. Its measured
effect describes the supplied prompts and token.

The server makes requests only to the configured loopback port. Its tools
use fixed workbench routes with bounded response sizes. It keeps the
workbench's session token inside the adapter. The MCP host receives the
prompt, completion, weights and other data used in its tool calls. Use a
host approved to receive those inputs.

## Enable reversible edits

Add `--allow-edits` to the host's launch arguments when you want an authorized
client to change the in-memory workspace. The server then lists
`commit_weight` and `undo_weight`. Generation can save an experiment with
either launch mode.

1. Run `studio_check` or `studio_compare` using the replacement value to review.
   Start the workbench and MCP bridge from the same version. Comparisons
   use one model lock for the whole request, including optional continuations.
   A missing or inconsistent result prevents the bridge from retaining any
   of the new comparison previews.
2. Review the effective stored value, measured effect and selected coordinate.
3. With the user's authorization, call `commit_weight` with that result's
   `preview.preview_id`, `session_id` and `revision`.
4. Inspect the updated model summary and patch. To revert, call `undo_weight`
   at the revision produced by this process's latest successful commit.

The MCP process keeps a bounded set of recently checked previews. It sends
the reviewed tensor, indices and value to the workbench for a fresh preview
check under the workbench's edit lock. The editing tools apply exactly one
scalar and can revert the last edit made by this MCP process while the
revision still matches. Reloading the MCP process clears its checked previews
and undo ownership. If the connection drops while saving an edit, refresh
the model summary and inspect the patch before attempting another change.
