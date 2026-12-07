"""Run against `nwl serve --demo`. All numbers come from the running model."""

import json
import urllib.request

BASE = "http://127.0.0.1:8765"


def call(path, payload=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-NWL-Token"] = token
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(BASE + path, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


state = call("/api/state")
token = state["token"]
if not state["model"]:
    state = call("/api/demo", {}, token)
examples = [{"prompt": "hello", "target": " world", "group": "greeting"}]
baseline = call("/api/evaluate", {"examples": examples}, token)
print("Baseline", json.dumps(baseline, ensure_ascii=False, indent=2))
tensors = call("/api/tensors")["tensors"]
tensor = next(t["name"] for t in tensors if t["editable"] and len(t["shape"]) == 2)
ranking = call("/api/rank", {"examples": examples, "tensor": tensor, "top_k": 3}, token)
candidate = ranking["candidates"][0]
measured = call("/api/sensitivity", {
    "prompt": "hello", "target": " world", "tensor": tensor,
    "indices": candidate["indices"], "delta": 0.01,
}, token)
print("Predicted vs measured", json.dumps(measured, ensure_ascii=False, indent=2))
