import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from neural_weight_lab import assistant_api


_DESIGN = {"prompt": "The sky is", "target": " blue", "comparisons": ["The clear sky is", "Two plus two is"],
           "notes": ["Second prompt repeats the context. Third prompt checks an unrelated context."]}
_EXPLANATION = {"summary": "The target gained 10 percentage points.", "findings": ["Example 1 changed."],
                "limitations": ["Check a held-out paraphrase."]}


def _response(provider, result):
    text = json.dumps(result)
    if provider == "openai":
        return {"output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]}
    if provider == "anthropic":
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": text}]}
    if provider == "gemini":
        return {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"thought": True, "text": "Ignore hidden thinking content."}, {"text": text}]}}]}
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


@pytest.fixture
def client(monkeypatch):
    for config in assistant_api._PROVIDERS.values():
        if config[2]:
            monkeypatch.delenv(config[2], raising=False)
    monkeypatch.delenv("NWL_ASSISTANT_LOCAL_ORIGIN", raising=False)
    monkeypatch.delenv("NWL_ASSISTANT_LOCAL_MODEL", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    app = FastAPI()
    assistant_api.register_assistant_routes(app, object())
    with TestClient(app) as client:
        yield client


def _design(provider="openai"):
    return {"provider": provider, "task": "design", "language": "ko", "goal": "\uac19\uc740 \uc870\uac74\uc5d0\uc11c sky\uac00 blue\uc778\uc9c0 \ud655\uc778\ud574 \uc8fc\uc138\uc694."}


@pytest.mark.parametrize(("locale", "language"), [
    ("en", "English"),
    ("ko", "Korean"),
    ("ja", "Japanese"),
    ("zh-CN", "Simplified Chinese"),
    ("es", "Spanish"),
])
def test_workbench_language_changes_instructions_and_keeps_experiment_literals(client, monkeypatch, locale, language):
    monkeypatch.setattr(assistant_api, "_post_json", lambda *_: pytest.fail("unexpected network request"))
    prompt = "  \u7a7a\u306f\nnot plain English "
    target = " \u9752\u3044"
    goal = f"Test whether {prompt!s} leads to {target!s} "
    evidence = {
        "method": "full_model_replay", "tensor": "head.weight", "indices": [2, 4], "target": target,
        "contexts": [{"prompt": prompt, "before_token": target, "after_token": " azul", "target_before": 0.8}],
        "continuation": {"before": " \u9752\u3044\n", "after": " azul\n"},
    }
    cases = [
        ({**_design(), "language": locale, "goal": goal}, {"goal": goal}),
        ({"provider": "openai", "task": "explain", "language": locale,
          "include_text": True, "evidence": evidence}, evidence),
    ]
    for data, expected in cases:
        preview = client.post("/api/assistant/preview", json=data)
        assert preview.status_code == 200, preview.text
        assert preview.json()["redactions"] == 0
        request = preview.json()["request"]
        assert f"draft notes in {language}." in request["instructions"]
        assert "including whitespace" in request["instructions"]
        assert json.loads(request["input"][0]["content"]) == expected
        changed = "es" if locale != "es" else "ja"
        headers = {"X-NWL-Assistant-Key": "sk-fake-openai-key-for-language-tests"}
        mismatch = client.post("/api/assistant/run", headers=headers, json={
            **data, "language": changed, "preview_id": preview.json()["preview_id"],
        })
        assert mismatch.status_code == 409


@pytest.mark.parametrize(("provider", "endpoint", "key", "expected_headers"), [
    ("openai", "https://api.openai.com/v1/responses", "sk-fake-openai-abcdef", {"Authorization": "Bearer sk-fake-openai-abcdef"}),
    ("anthropic", "https://api.anthropic.com/v1/messages", "sk-ant-fake-key-abcdef",
     {"x-api-key": "sk-ant-fake-key-abcdef", "anthropic-version": "2023-06-01"}),
    ("gemini", "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
     "AIzaabcdefghijklmnopqrstuvwxyz123456", {"x-goog-api-key": "AIzaabcdefghijklmnopqrstuvwxyz123456"}),
    ("local", "http://127.0.0.1:11434/v1/chat/completions", None, {}),
])
def test_preview_is_offline_and_run_sends_only_matching_payload(client, monkeypatch, provider, endpoint, key, expected_headers):
    calls = []

    def transfer(destination, body, headers):
        calls.append((destination, body, headers))
        return _response(provider, _DESIGN)

    monkeypatch.setattr(assistant_api, "_post_json", transfer)
    data = _design(provider)
    preview = client.post("/api/assistant/preview", json=data)
    assert preview.status_code == 200 and not calls
    info = preview.json()
    assert info["endpoint"] == endpoint
    assert info["external"] == (provider != "local")
    assert "Korean" in json.dumps(info["request"])
    with_id = {**data, "preview_id": info["preview_id"]}
    headers = {"X-NWL-Assistant-Key": key} if key else {}
    assert client.post("/api/assistant/run", json={**with_id, "goal": "different"}, headers=headers).status_code == 409
    assert not calls
    actual = client.post("/api/assistant/run", json=with_id, headers=headers)
    assert actual.status_code == 200, actual.text
    assert actual.json()["result"] == _DESIGN
    assert calls == [(endpoint, info["request"], expected_headers)]
    if key:
        assert key not in str(info) and key not in actual.text
    assert client.post("/api/assistant/run", json=with_id, headers=headers).status_code == 409
    assert len(calls) == 1


def test_expiry_and_credential_scoping_do_not_send(client, monkeypatch):
    monkeypatch.setenv("NWL_ASSISTANT_OPENAI_API_KEY", "separate-openai-key")
    monkeypatch.setenv("NWL_ASSISTANT_ANTHROPIC_API_KEY", "separate-anthropic-key")
    monkeypatch.setenv("GEMINI_API_KEY", "generic-env-key-not-owned-by-workbench")
    monkeypatch.setattr(assistant_api, "_post_json", lambda *_: pytest.fail("unexpected network request"))
    monkeypatch.setattr(assistant_api, "_PREVIEW_TTL", 0)
    options = client.get("/api/assistant/providers")
    assert options.status_code == 200
    assert "separate" not in options.text and "generic-env" not in options.text
    assert {option["id"] for option in options.json()["providers"] if option["key_configured"]} == {"openai", "anthropic"}
    data = _design()
    preview = client.post("/api/assistant/preview", json=data).json()
    payload = {**data, "preview_id": preview["preview_id"]}
    assert client.post("/api/assistant/run", json=payload,
                       headers={"X-NWL-Assistant-Key": "separate-anthropic-key"}).status_code == 400
    assert client.post("/api/assistant/run", json=payload).status_code == 409
    response = client.post("/api/assistant/run", json={**_design("gemini"), "preview_id": preview["preview_id"]})
    assert response.status_code == 400
    assert "GEMINI_API_KEY" not in response.text


def test_numeric_evidence_default_optional_text_redaction_and_safe_validation(client, monkeypatch):
    key = "the-environment-key-abcdef"
    monkeypatch.setenv("NWL_ASSISTANT_OPENAI_API_KEY", key)
    data = {"provider": "openai", "task": "explain", "language": "en", "evidence": {
        "method": "full_model_replay", "tensor": "head.weight", "indices": [12, 3], "current": 1, "value": 1.2,
        "target": " blue", "contexts": [{"prompt": f"Private text /Users/someone/reports {key} a@b.com",
                                       "before_token": " red", "after_token": " blue",
                                       "target_before": 0.4, "target_after": 0.5, "tv_distance": 0.1,
                                       "top_changed": True, "most_affected": {"token": " blue", "change": 0.1}}],
        "continuation": {"before": "secret draft content", "after": "next"}
    }}
    default = client.post("/api/assistant/preview", json=data).json()
    content = json.loads(default["request"]["input"][0]["content"])
    assert content["contexts"][0] == {"target_before": 0.4, "target_after": 0.5, "tv_distance": 0.1,
                                      "top_changed": True, "most_affected": {"change": 0.1}}
    assert "Private" not in str(default) and "secret draft" not in str(default)
    text_on = {**data, "include_text": True}
    prepared = client.post("/api/assistant/preview", json=text_on).json()
    outgoing = json.loads(prepared["request"]["input"][0]["content"])
    assert outgoing["contexts"][0]["prompt"] == "Private text [redacted] [redacted] [redacted]"
    assert prepared["redactions"] == 3
    assert outgoing["target"] == " blue" and outgoing["continuation"]["before"] == "secret draft content"
    calls = []

    def transfer(endpoint, body, headers):
        calls.append((body, headers))
        return _response("openai", {**_EXPLANATION, "findings": [f"Provider echoed {key}"]})

    monkeypatch.setattr(assistant_api, "_post_json", transfer)
    report = client.post("/api/assistant/run", json={**text_on, "preview_id": prepared["preview_id"]})
    assert report.status_code == 200, report.text
    assert calls == [(prepared["request"], {"Authorization": f"Bearer {key}"})]
    assert key not in report.text and report.json()["result"]["findings"] == ["Provider echoed [redacted]"]
    bad = client.post("/api/assistant/preview", json={**data, key: key})
    assert bad.status_code == 422 and key not in bad.text


def test_credentials_never_send_in_request_text_when_pasted_in_form(client, monkeypatch):
    key = "unrecognized-provider-key-abcdef"
    monkeypatch.setattr(assistant_api, "_post_json", lambda *_: pytest.fail("unexpected network request"))
    data = {**_design(), "goal": "Propose an experiment using " + key}
    preview = client.post("/api/assistant/preview", json=data).json()
    result = client.post("/api/assistant/run", json={**data, "preview_id": preview["preview_id"]},
                         headers={"X-NWL-Assistant-Key": key})
    assert result.status_code == 409
    assert key not in result.text
    assert "Remove the API key from the request text" in result.text


def test_recognizable_api_key_already_masked_in_preview_and_send(client, monkeypatch):
    key = "sk-test-provider-key-Abcdefghijklmnop"
    data = {**_design(), "goal": f"Run example with API key={key}"}
    review = client.post("/api/assistant/preview", json=data)
    assert review.status_code == 200 and key not in review.text
    preview = review.json()
    received = []

    def transfer(_endpoint, body, headers):
        received.append((body, headers))
        return _response("openai", _DESIGN)

    monkeypatch.setattr(assistant_api, "_post_json", transfer)
    response = client.post("/api/assistant/run", json={**data, "preview_id": preview["preview_id"]},
                           headers={"X-NWL-Assistant-Key": key})
    assert response.status_code == 200
    assert received == [(preview["request"], {"Authorization": f"Bearer {key}"})]
    assert key not in str(received[0][0])


def test_hugging_face_tokens_are_masked_and_never_used_as_provider_credentials(client, monkeypatch):
    patterned = "hf_" + "x" * 16  # minimum supported pattern length
    configured = "configured-token-with-no-known-prefix"
    legacy = "legacy-hub-token-with-no-known-prefix"
    monkeypatch.setenv("HF_TOKEN", configured)
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", legacy)
    cloud_key = "sk-fake-key-for-assistant-abcdef"
    token_text = f"\ud1a0\ud070{patterned}\uc785\ub2c8\ub2e4 {configured} {legacy}"
    goal = {**_design(), "goal": token_text}
    evidence = {
        "provider": "openai", "task": "explain", "language": "ko", "include_text": True,
        "evidence": {"method": "full_model_replay", "target": patterned,
                     "contexts": [{"prompt": token_text, "target_before": 0.2}],
                     "continuation": {"before": configured, "after": legacy}},
    }
    tokens = (patterned, configured, legacy)
    calls = []

    def transfer(_endpoint, body, headers):
        calls.append((body, headers))
        assert all(token not in str(body) for token in tokens)
        result = _DESIGN if len(calls) == 1 else _EXPLANATION
        return _response("openai", result)

    monkeypatch.setattr(assistant_api, "_post_json", transfer)
    for data, count in [(goal, 3), (evidence, 6)]:
        reviewed = client.post("/api/assistant/preview", json=data)
        assert reviewed.status_code == 200
        assert all(token not in reviewed.text for token in tokens)
        preview = reviewed.json()
        assert preview["redactions"] == count
        payload = {**data, "preview_id": preview["preview_id"]}
        for secret in tokens:
            invalid = client.post("/api/assistant/run", json=payload, headers={"X-NWL-Assistant-Key": secret})
            assert invalid.status_code == 400 and secret not in invalid.text
        sent = client.post("/api/assistant/run", json=payload, headers={"X-NWL-Assistant-Key": cloud_key})
        assert sent.status_code == 200
        assert calls[-1] == (preview["request"], {"Authorization": f"Bearer {cloud_key}"})
    assert len(calls) == 2


@pytest.mark.parametrize("origin", [
    "https://127.0.0.1:11434", "http://localhost:11434", "http://127.1:11434",
    "http://127.0.0.1:11434@external.example", "http://127.0.0.1:11434/path", "http://127.0.0.1:99000",
    "http://127.0.0.1:11434?query=x", "http://169.254.169.254:80", "http://[::2]:11434"
])
def test_local_origin_must_be_literal_loopback(client, monkeypatch, origin):
    monkeypatch.setenv("NWL_ASSISTANT_LOCAL_ORIGIN", origin)
    assert client.post("/api/assistant/preview", json=_design("local")).status_code == 400
    local, = [entry for entry in client.get("/api/assistant/providers").json()["providers"] if entry["id"] == "local"]
    assert not local["available"] and local["endpoint"] is None


def test_real_loopback_transport_refuses_redirects_and_ignores_proxies(client, monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, self.headers.get("Authorization"),
                             json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            if len(requests) == 1:
                self.send_response(307)
                self.send_header("Location", "/destination-that-must-not-see-data")
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(_response("local", _DESIGN)).encode())

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            origin = f"http://127.0.0.1:{server.server_port}"
            monkeypatch.setenv("NWL_ASSISTANT_LOCAL_ORIGIN", origin)
            monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
            monkeypatch.setenv("NO_PROXY", "")
            data = _design("local")
            preview = client.post("/api/assistant/preview", json=data).json()
            assert preview["endpoint"] == origin + "/v1/chat/completions"
            wrong_key = client.post("/api/assistant/run", json={**data, "preview_id": preview["preview_id"]},
                                    headers={"X-NWL-Assistant-Key": "sk-openai-fake-key"})
            assert wrong_key.status_code == 400 and requests == []
            redirected = client.post("/api/assistant/run", json={**data, "preview_id": preview["preview_id"]})
            assert redirected.status_code == 502
            assert len(requests) == 1 and requests[0][0] == "/v1/chat/completions"
            replay = client.post("/api/assistant/preview", json=data).json()
            answer = client.post("/api/assistant/run", json={**data, "preview_id": replay["preview_id"]})
            assert answer.status_code == 200, answer.text
            assert requests[1] == ("/v1/chat/completions", None, replay["request"])
        finally:
            server.shutdown()
            worker.join(5)


@pytest.mark.parametrize(("response", "expected"), [
    (b'{"bad": }', 502),
    (b"X" * (assistant_api._MAX_RESPONSE_BYTES + 1), 502),
])
def test_response_content_is_bounded_and_sanitized(client, monkeypatch, response, expected):
    class WireResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self, length):
            assert length == assistant_api._MAX_RESPONSE_BYTES + 1
            return response[:length]

    class WireConnection:
        class Sock:
            def shutdown(self, _how):
                raise socket.error("mock")

        sock = Sock()

        def __init__(self, *_args, **_kwargs):
            pass

        def connect(self):
            pass

        def request(self, *_args, **_kwargs):
            pass

        def getresponse(self):
            return WireResponse()

        def close(self):
            pass

    monkeypatch.setattr(assistant_api.http.client, "HTTPConnection", WireConnection)
    data = _design("local")
    preview = client.post("/api/assistant/preview", json=data).json()
    result = client.post("/api/assistant/run", json={**data, "preview_id": preview["preview_id"]})
    assert result.status_code == expected
    assert "bad" not in result.text and "XXXX" not in result.text
