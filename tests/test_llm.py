import json

import pytest

from ragbench.llm import CachedClient, ChatClient, DailyLimitReached, LLMError


def ok_body(text):
    return json.dumps({"choices": [{"message": {"content": text}}]}).encode()


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, url, headers, body, timeout):
        self.requests.append((url, headers, json.loads(body)))
        return self.responses.pop(0)


def test_complete_sends_openai_shape(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "secret")
    t = FakeTransport([(200, {}, ok_body("hi"))])
    c = ChatClient("https://api.example.com/v1/", "m1", api_key_env="TEST_KEY", transport=t)
    assert c.complete("hello") == "hi"
    url, headers, body = t.requests[0]
    assert url == "https://api.example.com/v1/chat/completions"
    assert headers["Authorization"] == "Bearer secret"
    assert body["model"] == "m1" and body["temperature"] == 0.0
    assert body["messages"] == [{"role": "user", "content": "hello"}]


def test_retry_honors_retry_after():
    sleeps = []
    t = FakeTransport([(429, {"Retry-After": "2"}, b""), (503, {}, b""), (200, {}, ok_body("done"))])
    c = ChatClient("http://x/v1", "m", transport=t, sleep=sleeps.append)
    assert c.complete("p") == "done"
    assert sleeps == [2.0, 2.0]  # Retry-After, then backoff 2**1


def test_daily_limit_raises():
    t = FakeTransport([(429, {"retry-after": "3600"}, b"")])
    with pytest.raises(DailyLimitReached, match="cached"):
        ChatClient("http://x/v1", "m", transport=t, sleep=lambda s: None).complete("p")


def test_gives_up_after_max_retries():
    t = FakeTransport([(500, {}, b"")] * 3)
    with pytest.raises(LLMError, match="cached"):
        ChatClient("http://x/v1", "m", transport=t, max_retries=2, sleep=lambda s: None).complete("p")


def test_client_error_is_not_retried():
    t = FakeTransport([(401, {}, b'{"error": "bad key"}')])
    with pytest.raises(LLMError, match="401"):
        ChatClient("http://x/v1", "m", transport=t, sleep=lambda s: None).complete("p")
    assert len(t.requests) == 1


def test_missing_key_errors(monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    with pytest.raises(LLMError, match="NOPE_KEY"):
        ChatClient("http://x/v1", "m", api_key_env="NOPE_KEY")


def test_pacing_spaces_requests():
    sleeps, clock = [], [100.0]
    t = FakeTransport([(200, {}, ok_body("a")), (200, {}, ok_body("b"))])
    c = ChatClient("http://x/v1", "m", transport=t, requests_per_minute=30, sleep=sleeps.append, clock=lambda: clock[0])
    c.complete("1")
    c.complete("2")
    assert sleeps == [pytest.approx(2.0)]


class CountingClient:
    def __init__(self):
        self.n = 0

    def complete(self, prompt):
        self.n += 1
        return f"reply to {prompt}"


def test_cache_second_run_no_calls(tmp_path):
    inner = CountingClient()
    first = CachedClient(inner, tmp_path, ("url", "m", 0.0))
    assert first.complete("p") == "reply to p"
    second = CachedClient(inner, tmp_path, ("url", "m", 0.0))
    assert second.complete("p") == "reply to p"
    assert inner.n == 1
    assert (first.calls, first.hits, second.calls, second.hits) == (1, 0, 0, 1)


def test_cache_key_differs_by_model(tmp_path):
    inner = CountingClient()
    CachedClient(inner, tmp_path, ("url", "m1", 0.0)).complete("p")
    CachedClient(inner, tmp_path, ("url", "m2", 0.0)).complete("p")
    assert inner.n == 2


def test_ssl_context_trusts_certifi_bundle():
    """macOS python.org installs ship without CA certificates; we use certifi's bundle so HTTPS works."""
    certifi = pytest.importorskip("certifi")
    from ragbench.llm import ssl_context

    ctx = ssl_context()
    assert ctx.cert_store_stats()["x509_ca"] > 0
    assert ctx.verify_mode.name == "CERT_REQUIRED"


def test_requests_send_a_user_agent():
    """Groq sits behind Cloudflare, which rejects Python's default urllib User-Agent (error 1010)."""
    t = FakeTransport([(200, {}, ok_body("hi"))])
    ChatClient("http://x/v1", "m", transport=t).complete("p")
    _, headers, _ = t.requests[0]
    assert headers["User-Agent"].startswith("ragbench/")


def test_extra_body_is_sent_and_changes_cache_key(tmp_path):
    """Provider-specific options (e.g. Groq's reasoning_effort for gpt-oss) go into the request body."""
    t = FakeTransport([(200, {}, ok_body("hi"))])
    ChatClient("http://x/v1", "m", transport=t, extra_body={"reasoning_effort": "low"}).complete("p")
    _, _, body = t.requests[0]
    assert body["reasoning_effort"] == "low"
    assert body["messages"][0]["content"] == "p"


def test_build_client_cache_key_includes_extra_body(tmp_path):
    from ragbench.__main__ import build_client

    a = build_client({"base_url": "http://x/v1", "model": "m"}, tmp_path)
    b = build_client({"base_url": "http://x/v1", "model": "m", "extra_body": {"reasoning_effort": "low"}}, tmp_path)
    assert a._path("p") != b._path("p")
