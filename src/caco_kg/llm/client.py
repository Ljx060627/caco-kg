"""OpenAI-compatible chat client with caching, retries, and hard budget caps."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter

from caco_kg.utils import read_json, write_json

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when live LLM calls fail or exceed configured budgets."""


class OpenAICompatibleClient:
    """Minimal HTTP client for OpenAI-compatible ``/chat/completions`` endpoints.

    - API key comes from constructor argument or environment variable ``LLM_API_KEY``
      and is never logged or written to disk caches.
    - Caches responses on disk by SHA-256 of request payload (excluding headers), so
      re-running experiments does not re-bill identical prompts.
    - Enforces ``max_calls`` and an estimated token-based cost cap in CNY as guardrails.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        temperature: float = 0.0,
        max_tokens: int = 256,
        timeout_seconds: float = 30.0,
        max_calls: int = 2000,
        cache_path: Path | str | None = None,
        max_estimated_cost_cny: float = 4.5,
        input_price_per_million_cny: float = 2.0,
        output_price_per_million_cny: float = 8.0,
        max_retries: int = 3,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
        )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.max_calls = max_calls
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.max_estimated_cost_cny = max_estimated_cost_cny
        self.input_price = input_price_per_million_cny
        self.output_price = output_price_per_million_cny
        self.max_retries = max_retries

        self._cache: dict[str, dict[str, Any]] = {}
        if self.cache_path is not None and self.cache_path.exists():
            loaded = read_json(self.cache_path)
            if isinstance(loaded, dict):
                self._cache = loaded
        self._lock = threading.Lock()
        self._session = requests.Session()
        self._session.mount(
            "https://", HTTPAdapter(pool_connections=32, pool_maxsize=32)
        )
        self._session.mount(
            "http://", HTTPAdapter(pool_connections=32, pool_maxsize=32)
        )
        self.seen_models: set[str] = set()

        self.calls_made = 0
        self.cache_hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.prompt_cache_hit_tokens = 0

    @property
    def estimated_cost_cny(self) -> float:
        """Conservative estimated spend in CNY (cache-miss prompt tokens at full"""
        billed_prompt = max(0, self.prompt_tokens - self.prompt_cache_hit_tokens)
        return (
            billed_prompt * self.input_price
            + self.completion_tokens * self.output_price
        ) / 1_000_000.0

    def _key_for(self, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _flush_cache(self) -> None:
        if self.cache_path is not None:
            write_json(self.cache_path, self._cache, indent=0)

    def complete_raw(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        force_no_cache: bool = False,
    ) -> tuple[str, bool]:
        """Return ``(raw_text, from_cache)`` for a chat completion request."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        ckey = self._key_for(payload)
        if not force_no_cache:
            with self._lock:
                cached = self._cache.get(ckey)
                if cached is not None:
                    self.cache_hits += 1
                    if cached.get("model"):
                        self.seen_models.add(str(cached["model"]))
                    return str(cached["content"]), True

        with self._lock:
            if self.calls_made >= self.max_calls:
                raise LLMError(f"Exceeded max_calls budget ({self.max_calls})")
            if self.estimated_cost_cny >= self.max_estimated_cost_cny:
                raise LLMError(
                    f"Exceeded estimated cost cap ({self.max_estimated_cost_cny} CNY)"
                )
            self.calls_made += 1

        if not self.api_key:
            raise LLMError("LLM_API_KEY is not configured for live LLM calls")

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_err = ""
        for attempt in range(self.max_retries):
            try:
                resp = self._session.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code}"
                    time.sleep(0.8 * (2**attempt))
                    continue
                if resp.status_code != 200:
                    raise LLMError(f"LLM HTTP {resp.status_code}: {resp.text[:120]}")
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                with self._lock:
                    self.prompt_tokens += int(usage.get("prompt_tokens", 0))
                    self.completion_tokens += int(usage.get("completion_tokens", 0))
                    self.prompt_cache_hit_tokens += int(
                        usage.get("prompt_cache_hit_tokens", 0)
                    )
                    resp_model = str(data.get("model") or self.model)
                    self.seen_models.add(resp_model)
                    self._cache[ckey] = {
                        "content": content,
                        "usage": usage,
                        "model": resp_model,
                    }
                    if len(self._cache) % 25 == 0:
                        self._flush_cache()
                return str(content), False
            except requests.RequestException as exc:
                last_err = type(exc).__name__
                time.sleep(0.8 * (2**attempt))

        raise LLMError(f"LLM request failed after retries: {last_err}")

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Call chat completion and return parsed JSON dict (raises ``LLMError``"""
        raw, _ = self.complete_raw(system_prompt, user_prompt, max_tokens=max_tokens)
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            lines = [ln for ln in lines if not ln.strip().startswith("```")]
            cleaned = "\n".join(lines)
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if 0 <= start < end:
                try:
                    obj = json.loads(cleaned[start : end + 1])
                except json.JSONDecodeError as inner:
                    raise LLMError("LLM output is not valid JSON") from inner
            else:
                raise LLMError("LLM output is not valid JSON") from exc
        if not isinstance(obj, dict):
            raise LLMError("LLM JSON output is not an object")
        return obj

    def close(self) -> None:
        """Persist cache and close HTTP session."""
        with self._lock:
            self._flush_cache()
        self._session.close()

    def stats(self) -> dict[str, Any]:
        """Return non-sensitive usage statistics."""
        return {
            "model": self.model,
            "seen_backend_models": sorted(self.seen_models),
            "api_calls_made": self.calls_made,
            "cache_hits": self.cache_hits,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "prompt_cache_hit_tokens": self.prompt_cache_hit_tokens,
            "estimated_cost_cny": round(self.estimated_cost_cny, 4),
        }
