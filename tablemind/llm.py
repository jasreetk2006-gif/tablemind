"""A minimal LLM client over plain HTTP, so no vendor SDK is needed.

Two wire formats cover most options:
  * "openai"    - any OpenAI-compatible /chat/completions server (including a
                  free local Ollama server)
  * "anthropic" - the Anthropic Messages API
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

from .errors import LLMError, TruncatedReply

DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
}
ANTHROPIC_VERSION = "2026-10-21"  # this version does not accept sampling parameters
RETRY_STATUS = {429, 500, 502, 503, 529}


@dataclass
class LLMClient:
    model: str
    provider: str = "openai"
    api_key: str = field(default="", repr=False)
    base_url: str = ""
    temperature: float | None = 0.0  # OpenAI format only; None omits it
    max_tokens: int = 8000  # Anthropic format only
    timeout: float = 120.0
    cache_path: Path | None = None
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self):
        if self.provider not in DEFAULT_BASE_URLS:
            raise LLMError(f"Unknown provider '{self.provider}'.")
        if not self.model:
            raise LLMError("No model name given (set TABLEMIND_MODEL).")
        self.api_key = self.api_key.strip()
        self.base_url = (self.base_url or DEFAULT_BASE_URLS[self.provider]).rstrip("/")
        self._cache: dict[str, str] = {}
        if self.cache_path and Path(self.cache_path).exists():
            for line in Path(self.cache_path).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._cache[entry["key"]] = entry["text"]

    @classmethod
    def from_env(cls, **overrides) -> "LLMClient":
        provider = overrides.pop("provider", None) or os.getenv("TABLEMIND_PROVIDER", "openai")
        key_name = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"
        temperature = os.getenv("TABLEMIND_TEMPERATURE", "0")
        # Environment settings belong to one provider; never carry them to another.
        same = provider == os.getenv("TABLEMIND_PROVIDER", "openai")
        # A caller-supplied URL must never receive the key stored in the environment.
        custom_url = bool(overrides.get("base_url"))
        settings = dict(
            provider=provider,
            model=os.getenv("TABLEMIND_MODEL", "") if same else "",
            api_key="" if custom_url else os.getenv(key_name, ""),
            base_url=os.getenv("TABLEMIND_BASE_URL", "") if same else "",
            temperature=None if temperature.lower() == "none" else float(temperature),
        )
        settings.update({k: v for k, v in overrides.items() if v not in (None, "")})
        return cls(**settings)

    def _request(self, system: str, user: str) -> tuple[str, dict, dict]:
        if self.provider == "anthropic":
            headers = {"x-api-key": self.api_key, "anthropic-version": ANTHROPIC_VERSION}
            body = {
                "model": self.model, "max_tokens": self.max_tokens, "system": system,
                "messages": [{"role": "user", "content": user}],
            }
            return f"{self.base_url}/messages", headers, body
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        return f"{self.base_url}/chat/completions", headers, body

    def _parse(self, data: dict) -> tuple[str, int, int]:
        usage = data.get("usage") or {}
        if self.provider == "anthropic":
            if data.get("stop_reason") == "max_tokens":
                raise TruncatedReply("The model's reply was cut off at max_tokens.")
            text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
            return text, usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise TruncatedReply("The model's reply was cut off (length limit).")
        text = choice["message"]["content"] or ""
        return text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)

    def complete(self, system: str, user: str) -> str:
        url, headers, body = self._request(system, user)
        key = hashlib.sha256(json.dumps([url, body], sort_keys=True).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]

        for attempt in range(4):
            try:
                # Redirects are not followed, so the key only goes to the configured server.
                response = requests.post(url, headers=headers, json=body, timeout=self.timeout,
                                         allow_redirects=False)
            except (requests.RequestException, ValueError) as exc:
                if attempt == 3:
                    # Only the error type: library messages can quote the API key header.
                    raise LLMError(f"Could not reach the model server ({type(exc).__name__}). "
                                   "Check the base URL, API key and connection.") from None
            else:
                if response.status_code == 200:
                    break
                if response.status_code not in RETRY_STATUS or attempt == 3:
                    # The body is not echoed: a custom URL could point at anything.
                    raise LLMError(f"Model server returned HTTP {response.status_code}. "
                                   "Check the model name, API key and base URL.")
            time.sleep(2 ** (attempt + 1))
        try:
            text, tokens_in, tokens_out = self._parse(response.json())
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError(f"Unexpected response from the model server: {exc!r}") from exc

        self.calls += 1
        self.input_tokens += tokens_in
        self.output_tokens += tokens_out
        self._cache[key] = text
        if self.cache_path:
            path = Path(self.cache_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "model": self.model, "text": text}) + "\n")
        return text


def extract_json(text: str) -> dict:
    """Return the first JSON object in a model reply (tolerates code fences and prose)."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text[start:])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    raise ValueError("No JSON object found in the model reply.")
