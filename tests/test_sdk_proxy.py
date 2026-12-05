from fastapi.testclient import TestClient

from astra.proxy.server import app, configure
from astra.sdk.client import AstraClient


class FakeAdapter:
    name = "fake:test"

    def generate(self, messages, *, temperature=0.0, max_tokens=256, stop=None):
        from astra.adapters.base import GenerationResult

        return GenerationResult(
            text="pong",
            model=self.name,
            latency_ms=1.0,
            prompt_tokens=2,
            completion_tokens=1,
            cost_usd=0.0,
        )


def test_sdk_captures():
    client = AstraClient(adapter=FakeAdapter(), app_name="test")
    text = client.chat([{"role": "user", "content": "ping"}])
    assert text == "pong"
    assert len(client.events) == 1
    assert client.events[0].response == "pong"


def test_proxy_chat_completions(monkeypatch):
    configure(model="hf:qwen2.5-0.5b")
    # Swap in fake adapter
    import astra.proxy.server as proxy

    proxy._client = AstraClient(adapter=FakeAdapter(), app_name="proxy")
    tc = TestClient(proxy.app)
    r = tc.post(
        "/v1/chat/completions",
        json={"model": "fake", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "pong"
    caps = tc.get("/v1/astra/captures").json()
    assert caps["n"] >= 1
