"""Check the MCP stdio contract against the same workbench a browser can use."""

from __future__ import annotations

import asyncio
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import sys
from threading import Thread
from time import monotonic, sleep

import pytest

from neural_weight_lab.mcp_server import Workbench


def test_loopback_client_rejects_redirects_and_non_loopback_input():
    class Redirect(BaseHTTPRequestHandler):
        requests = []

        def log_message(self, _format, *_args):
            pass

        def do_GET(self):
            self.requests.append(self.path)
            self.send_response(302)
            self.send_header("Location", "/never-follow")
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Redirect) as http:
        worker = Thread(target=http.serve_forever, daemon=True)
        worker.start()
        try:
            bridge = Workbench(http.server_port)
            with pytest.raises(RuntimeError, match="unexpected status"):
                bridge.summary()
            with pytest.raises(RuntimeError, match="Unknown local workbench operation"):
                bridge._get("/never-follow")
            assert Redirect.requests == ["/api/state"]
        finally:
            http.shutdown()
            worker.join(3)
    with pytest.raises(ValueError, match="loopback port"):
        Workbench("https://example.test")


@pytest.fixture
def live_workbench(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    from uvicorn import Config, Server

    from neural_weight_lab.app import create_app
    from neural_weight_lab.runtime import DEMO_FORMAT, _tiny_model

    monkeypatch.setenv("NWL_DEVICE", "cpu")
    monkeypatch.setenv("NWL_EXECUTION_DTYPE", "reference")
    checkpoint = tmp_path / "models" / "tiny"
    checkpoint.mkdir(parents=True)
    config = {"format": DEMO_FORMAT, "name": "Studio MCP test", "context_length": 8,
              "vocabulary": ["<pad>", "<bos>", "<unk>", "<eos>", "a", "b"],
              "embedding_dim": 2, "hidden_dim": 2}
    (checkpoint / "nwl_model.json").write_text(json.dumps(config), encoding="utf-8")
    weights = checkpoint / "model.safetensors"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(521)
        save_file(_tiny_model(config).state_dict(), weights)

    app = create_app(checkpoint.parent, tmp_path / "workspace", open_model="tiny")
    server = Server(Config(app, log_config=None, log_level="warning", access_log=False))
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = monotonic() + 15
            while not server.started and worker.is_alive() and monotonic() < deadline:
                sleep(0.02)
            assert server.started
            yield port, app.state.lab.token, weights
        finally:
            server.should_exit = True
            worker.join(10)
            assert not worker.is_alive()


def test_mcp_stdio_roundtrip_and_reviewed_edits(live_workbench):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    port, secret, weights = live_workbench
    source = weights.read_bytes()

    def parameters(*options):
        return StdioServerParameters(command=sys.executable, args=[
            "-m", "neural_weight_lab.mcp_server", "--port", str(port), *options])

    async def call(session, tool, *, error=None, **kwargs):
        response = await session.call_tool(tool, kwargs)
        serialized = response.model_dump_json()
        assert secret not in serialized
        if error:
            assert response.isError is True
            assert error in serialized
            return None
        assert response.isError is False, serialized
        assert isinstance(response.structuredContent, dict)
        return response.structuredContent

    async def exercise():
        async with stdio_client(parameters()) as (reader, writer), ClientSession(reader, writer) as client:
            await client.initialize()
            listing = await client.list_tools()
            names = {tool.name for tool in listing.tools}
            assert {"list_models", "model_summary", "list_tensors", "tensor_window", "predict",
                    "studio_trace", "studio_select", "studio_inner", "studio_inspect", "studio_check",
                    "studio_compare", "inspect_patch"} == names
            summary = await call(client, "model_summary")
            assert "models_dir" not in summary and "source" not in summary["model"]
            context = {"session_id": summary["session_id"], "revision": summary["model"]["revision"]}
            assert summary["model"]["edits"] == 0
            models = await call(client, "list_models", limit=1)
            assert models["total"] == 1 and models["models"][0]["path"] == "tiny"
            tensors = await call(client, "list_tensors", **context, query="head", limit=1)
            assert tensors["tensors"][0]["name"] == "head.bias" and tensors["next_offset"] == 1
            tensor = await call(client, "tensor_window", **context, tensor="head.weight", row=4, rows=1, cols=1)
            original = tensor["values"][0][0]
            await call(client, "tensor_window", **(context | {"revision": 9}),
                       tensor="head.weight", error="revision changed")
            predict = await call(client, "predict", **context, prompt="a", max_new_tokens=2)
            assert 0 < predict["generated_tokens"] <= 2 and "completion" in predict
            await call(client, "predict", **(context | {"revision": 9}), prompt="a", error="workbench is busy")
            trace = await call(client, "studio_trace", **context, prompts=["a", "b"], target="b")
            trace_info = {"trace_id": trace["trace_id"], **context}
            assert trace["options"]["selected"]["token_id"] == 5
            assert (await call(client, "studio_select", **trace_info, target_id=4))["options"]["selected"]["token_id"] == 4
            coordinate = {"tensor": "head.weight", "indices": [4, 0]}
            inspected = await call(client, "studio_inspect", **trace_info, **coordinate)
            assert inspected["current"] == inspected["original"] == original
            inner = await call(client, "studio_inner", **trace_info, target_id=4, layer=0)
            assert inner["method"] == "full_model_replay" and inner["tested"] > 0
            before = await call(client, "inspect_patch", **context)
            assert before["edits"] == [] and len(before["base_sha256"]) == 64
            draft = await call(client, "studio_check", **trace_info, **coordinate, target_id=4, value=1.25, tokens=2)
            assert draft["report"]["method"] == "full_model_replay"
            assert draft["report"]["generation"]["max_tokens"] == 2
            assert (await call(client, "inspect_patch", **context))["total"] == 0

            async with stdio_client(parameters("--allow-edits")) as (rw_reader, rw_writer):
                async with ClientSession(rw_reader, rw_writer) as editable:
                    await editable.initialize()
                    tools = {tool.name: tool for tool in (await editable.list_tools()).tools}
                    assert {"commit_weight", "undo_weight"}.issubset(tools)
                    assert tools["commit_weight"].annotations.destructiveHint is True
                    await call(editable, "commit_weight", **context, preview_id=draft["preview"]["preview_id"],
                               error="Check this exact replacement")
                    await call(editable, "undo_weight", **context, error="most recent edit")
                    comparison = await call(editable, "studio_compare", **trace_info, **coordinate, target_id=4,
                                            values=[1.25, -0.25, 1.2500000001, 0.5, 0, -1, -0.5, 1], tokens=2)
                    assert [row["report"]["value"] for row in comparison["candidates"]] == [
                        1.25, -0.25, 1.25, 0.5, 0, -1.0, -0.5, 1.0]
                    assert len({row["preview"]["preview_id"] for row in comparison["candidates"]}) == 8
                    assert comparison["candidates"][0]["report"] == comparison["candidates"][2]["report"]
                    assert comparison["candidates"][0]["report"] == draft["report"]
                    assert all(row["report"]["generation"]["max_tokens"] == 2 for row in comparison["candidates"])
                    assert all(item["report"]["current"] == original for item in comparison["candidates"])
                    preview_id = comparison["candidates"][0]["preview"]["preview_id"]
                    result = await call(editable, "commit_weight", **context, preview_id=preview_id)
                    assert result["changes"] == 1 and result["applied_preview_id"] == preview_id
                    updated = {**context, "revision": result["revision"]}
                    stale_preview = comparison["candidates"][1]["preview"]["preview_id"]
                    await call(editable, "commit_weight", **context, preview_id=stale_preview,
                               error="workbench rejected")
                    await call(editable, "studio_select", **trace_info, target_id=4, error="workbench is busy")
                    patch = await call(client, "inspect_patch", **updated)
                    assert patch["edits"] == [{**coordinate, "new": 1.25, "old": original}]
                    await call(editable, "undo_weight", **context, error="most recent edit")
                    reverted = await call(editable, "undo_weight", **updated)
                    assert reverted["revision"] == updated["revision"] + 1
                    assert (await call(client, "model_summary"))["model"]["edits"] == 0

    asyncio.run(exercise())
    assert weights.read_bytes() == source


@pytest.mark.parametrize("failure", ["partial", "reordered", "inconsistent", "duplicate", "target", "invalid"])
def test_mcp_comparison_registers_previews_only_after_all_rows_match(monkeypatch, failure):
    from neural_weight_lab.mcp_server import _Preview

    bridge = Workbench(8765, allow_edits=True)
    context = {"session_id": "a" * 32, "revision": 5}
    requested = [0.5, 0.25]
    rows = []
    for i, value in enumerate(requested):
        preview = _Preview(str(i) * 64, context["session_id"], 5, "head.weight", (4, 0), value)
        rows.append({
            "preview": {"request": preview.request(), "preview_id": preview.identifier,
                        "samples": [{"indices": [4, 0], "before": 1.0, "after": value}]},
            "report": {"contexts": [{"prompt": "a"}], "tensor": "head.weight", "indices": [4, 0],
                       "target_id": 4, "method": "full_model_replay", "current": 1.0, "value": value},
        })
    if failure == "partial":
        rows.pop()
    elif failure == "reordered":
        rows.reverse()
    elif failure == "inconsistent":
        rows[-1]["report"]["value"] = 2
    elif failure == "duplicate":
        rows[-1]["preview"]["preview_id"] = rows[0]["preview"]["preview_id"]
    elif failure == "target":
        rows[-1]["report"]["target_id"] = 5
    elif failure == "invalid":
        rows[-1] = None
    monkeypatch.setattr(bridge, "studio", lambda *args, **kwargs: {"candidates": rows})
    with pytest.raises(RuntimeError):
        bridge.compare(context, trace_id="b"*32, tensor="head.weight", indices=[4, 0],
                       values=requested, target_id=4, tokens=0)
    assert not bridge._previews
