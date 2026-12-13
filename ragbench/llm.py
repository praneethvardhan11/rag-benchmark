"""A tiny client for any OpenAI-compatible chat API, plus a disk cache.

Groq, Google Gemini, Ollama and OpenAI all accept the same request at `{base_url}/chat/completions`,
so switching provider is two config lines: `base_url` and `model`. Standard library only.

The cache stores every reply on disk. An interrupted run (for example a free-tier daily limit)
resumes where it stopped, and re-scoring costs no calls.
"""
from __future__ import annotations

import hashlib
import json
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Protocol

from . import __version__

DAILY_LIMIT_SECONDS = 300  # a Retry-After longer than this means a daily (not per-minute) limit
RESUME_HINT = "Every finished call is cached, so rerunning the same command resumes where it stopped."


class LLMError(RuntimeError):
    pass


class DailyLimitReached(LLMError):
    pass


class Completer(Protocol):
    def complete(self, prompt: str) -> str: ...


def ssl_context() -> ssl.SSLContext:
    """Verify HTTPS with certifi's CA bundle when available.

    Python from python.org on macOS ships without CA certificates, which makes every HTTPS call fail
    with CERTIFICATE_VERIFY_FAILED. certifi (installed with requirements.txt) fixes that everywhere.
    """
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


Transport = Callable[[str, dict, bytes, float], "tuple[int, dict, bytes]"]


def urllib_transport(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl_context()) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read()
    except (urllib.error.URLError, TimeoutError) as e:
        return 599, {}, str(e).encode()  # network trouble: treated like a server error and retried


class ChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        temperature: float = 0.0,
        timeout_s: float = 60,
        max_retries: int = 5,
        requests_per_minute: float | None = None,
        extra_body: dict | None = None,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.temperature = model, temperature
        self.extra_body = dict(extra_body or {})
        self.timeout_s, self.max_retries = timeout_s, max_retries
        self.min_interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self.transport = transport or urllib_transport
        self.sleep, self.clock = sleep, clock
        self._last_request: float | None = None
        self.api_key = None
        if api_key_env:
            self.api_key = os.environ.get(api_key_env)
            if not self.api_key:
                raise LLMError(
                    f"Environment variable {api_key_env} is not set. Put your API key in it "
                    f"(see GETTING_STARTED.md), or remove api_key_env for a local model like Ollama."
                )

    def _pace(self) -> None:
        if self.min_interval and self._last_request is not None:
            wait = self._last_request + self.min_interval - self.clock()
            if wait > 0:
                self.sleep(wait)
        self._last_request = self.clock()

    def complete(self, prompt: str) -> str:
        payload = {"model": self.model, "temperature": self.temperature, "messages": [{"role": "user", "content": prompt}]}
        payload.update(self.extra_body)  # provider-specific options, e.g. {"reasoning_effort": "low"}
        body = json.dumps(payload).encode()
        # A named User-Agent: Cloudflare in front of some providers (Groq) rejects urllib's default one.
        headers = {"Content-Type": "application/json", "User-Agent": f"ragbench/{__version__}"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        for attempt in range(self.max_retries + 1):
            self._pace()
            status, resp_headers, resp_body = self.transport(self.url, headers, body, self.timeout_s)
            if status == 200:
                try:
                    return json.loads(resp_body)["choices"][0]["message"]["content"] or ""
                except (ValueError, KeyError, IndexError, TypeError) as e:
                    raise LLMError(f"Unexpected response from {self.url}: {resp_body[:200]!r}") from e
            if status != 429 and status < 500:
                raise LLMError(f"HTTP {status} from {self.url}: {resp_body[:300]!r}")
            wait = _retry_after(resp_headers)
            if status == 429 and wait is not None and wait > DAILY_LIMIT_SECONDS:
                raise DailyLimitReached(
                    f"The provider's rate limit asks to wait {wait / 3600:.1f} hours (likely a daily limit). "
                    + RESUME_HINT
                )
            if attempt < self.max_retries:
                self.sleep(wait if wait is not None else float(min(2**attempt, 30)))
        raise LLMError(f"Gave up after {self.max_retries + 1} attempts (last HTTP {status}). " + RESUME_HINT)


def _retry_after(headers: dict) -> float | None:
    for key, value in headers.items():
        if key.lower() == "retry-after":
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


class CachedClient:
    """Wraps a client; one JSON file per (key_parts, prompt). `calls` = network calls, `hits` = cache hits."""

    def __init__(self, client: Completer, cache_dir: str | Path, key_parts: tuple):
        self.client, self.key_parts = client, key_parts
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.calls = self.hits = 0

    def _path(self, prompt: str) -> Path:
        key = hashlib.sha256(json.dumps([*self.key_parts, prompt]).encode()).hexdigest()
        return self.dir / f"{key}.json"

    def complete(self, prompt: str) -> str:
        path = self._path(prompt)
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["reply"]
        reply = self.client.complete(prompt)
        self.calls += 1
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"key": list(self.key_parts), "reply": reply}), encoding="utf-8")
        tmp.replace(path)
        return reply
