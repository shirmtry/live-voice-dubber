"""OpenAI-compatible chat-completions translator for live dubbing.

* System prompt is fixed (see :data:`SYSTEM_PROMPT_TEMPLATE`).
* ``temperature=0.2``, ``max_tokens=400``.
* Retries once on 429/5xx with 500 ms backoff.
* Never raises for provider failures: falls back to ``"[EN] " + original``.
"""
from __future__ import annotations

import asyncio
import logging

import httpx

from app.constants import language_name

log = logging.getLogger(__name__)

SYSTEM_PROMPT_TEMPLATE = (
    "You are a professional live dubbing translator.\n"
    "Translate the user's text to {target_lang}.\n"
    "Output ONLY the translation — no quotes, no explanations, no notes.\n"
    "Keep it concise and natural for spoken dubbing: short sentences, natural rhythm, preserve tone and meaning.\n"
    "Do not add content not in the source."
)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
FALLBACK_PREFIX = "[EN] "


def build_system_prompt(target_lang: str) -> str:
    """Render the fixed system prompt for a target language (code or name)."""
    name = language_name(target_lang) if (target_lang or "").strip() and len((target_lang or "").strip()) <= 5 else (target_lang or "").strip()
    if not name:
        name = str(target_lang)
    return SYSTEM_PROMPT_TEMPLATE.format(target_lang=name)


def fallback_translation(text: str) -> str:
    return f"{FALLBACK_PREFIX}{text}"


class Translator:
    """Async translator backed by ``POST {base_url}/chat/completions``."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_delay: float = 0.5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = float(timeout)
        self._transport = transport
        self.retry_delay = float(retry_delay)

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=httpx.Timeout(self.timeout), transport=self._transport)

    async def translate(self, text: str, target_lang: str, *, source_lang: str | None = None) -> str:
        """Translate ``text`` to ``target_lang``; never raises on provider errors."""
        original = (text or "").strip()
        if not original:
            return ""
        if not (self.api_key or "").strip():
            log.warning("LLM_API_KEY is not configured — passing through original text.")
            return fallback_translation(original)

        prompt = build_system_prompt(target_lang)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": original},
            ],
            "temperature": 0.2,
            "max_tokens": 400,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        for attempt in (1, 2):
            try:
                async with self._new_client() as client:
                    response = await client.post(url, headers=headers, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt == 1:
                    log.warning("Translation request error (%s) — retrying once", exc)
                    await asyncio.sleep(self.retry_delay)
                    continue
                log.warning("Translation failed after retry: %s — passing through original text", exc)
                return fallback_translation(original)

            if response.status_code == 200:
                try:
                    data = response.json()
                    content = data["choices"][0]["message"]["content"]
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    log.warning("Unexpected translation response shape: %s — passing through original text", exc)
                    return fallback_translation(original)
                translated = str(content or "").strip()
                return translated or fallback_translation(original)

            snippet = response.text[:200] if response.text else ""
            if response.status_code in _RETRYABLE_STATUS and attempt == 1:
                log.warning(
                    "Translation HTTP %s — retrying once in %.0f ms",
                    response.status_code,
                    self.retry_delay * 1000,
                )
                await asyncio.sleep(self.retry_delay)
                continue

            log.warning(
                "Translation failed (HTTP %s): %s — passing through original text",
                response.status_code,
                snippet,
            )
            return fallback_translation(original)

        return fallback_translation(original)
