"""Tests for the translation system prompt and the OpenAI-compatible client."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.pipeline.translate import (
    SYSTEM_PROMPT_TEMPLATE,
    Translator,
    build_system_prompt,
    fallback_translation,
)


def make_translator(handler, api_key: str = "test-key") -> Translator:
    return Translator(
        base_url="https://api.test/v1",
        api_key=api_key,
        model="test-model",
        transport=httpx.MockTransport(handler),
        retry_delay=0.0,
    )


def ok_response(text: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


# --------------------------------------------------------------------------- prompt
def test_system_prompt_contains_target_language() -> None:
    prompt = build_system_prompt("vi")
    assert "Translate the user's text to Vietnamese." in prompt
    assert "target_lang" not in prompt
    assert prompt == SYSTEM_PROMPT_TEMPLATE.format(target_lang="Vietnamese")


def test_system_prompt_has_exact_rules() -> None:
    prompt = build_system_prompt("ja")
    assert prompt.startswith("You are a professional live dubbing translator.\n")
    assert "Translate the user's text to Japanese." in prompt
    assert "Output ONLY the translation — no quotes, no explanations, no notes." in prompt
    assert (
        "Keep it concise and natural for spoken dubbing: short sentences, natural rhythm, preserve tone and meaning."
        in prompt
    )
    assert "Do not add content not in the source." in prompt


@pytest.mark.parametrize(
    "code,name",
    [("en", "English"), ("ja", "Japanese"), ("ko", "Korean"), ("zh", "Chinese"), ("es", "Spanish"),
     ("fr", "French"), ("de", "German"), ("th", "Thai"), ("vi", "Vietnamese")],
)
def test_every_target_language_renders_into_prompt(code: str, name: str) -> None:
    prompt = build_system_prompt(code)
    assert f"Translate the user's text to {name}." in prompt


def test_prompt_accepts_language_name_and_region_codes() -> None:
    assert build_system_prompt("Vietnamese") == build_system_prompt("vi")
    assert build_system_prompt("vi-VN") == build_system_prompt("vi")
    assert "Chinese" in build_system_prompt("zh-CN")


# --------------------------------------------------------------------------- client
def test_translator_sends_exact_request() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return ok_response("  Xin chào thế giới  ")

    translator = make_translator(handler)
    result = asyncio.run(translator.translate("Hello world", "vi"))

    assert result == "Xin chào thế giới"
    assert captured["method"] == "POST"
    assert captured["url"] == "https://api.test/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    body = captured["body"]
    assert body["model"] == "test-model"
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 400
    assert body["messages"][0] == {"role": "system", "content": build_system_prompt("vi")}
    assert body["messages"][1] == {"role": "user", "content": "Hello world"}
    assert len(body["messages"]) == 2


def test_translator_retries_once_on_503_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, text="overloaded")
        return ok_response("Xin chào")

    translator = make_translator(handler)
    assert asyncio.run(translator.translate("Hello", "vi")) == "Xin chào"
    assert calls["n"] == 2


def test_translator_retries_once_on_429_then_falls_back() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, text="rate limited")

    translator = make_translator(handler)
    result = asyncio.run(translator.translate("Hello world", "vi"))
    assert result == "[EN] Hello world"
    assert calls["n"] == 2  # initial attempt + exactly one retry


def test_translator_does_not_retry_on_400() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, text="bad request")

    translator = make_translator(handler)
    result = asyncio.run(translator.translate("Hello", "vi"))
    assert result == "[EN] Hello"
    assert calls["n"] == 1


def test_translator_falls_back_on_timeout_without_raising() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ReadTimeout("timed out", request=request)

    translator = make_translator(handler)
    result = asyncio.run(translator.translate("Hello", "vi"))
    assert result == "[EN] Hello"
    assert calls["n"] == 2


def test_translator_falls_back_on_malformed_response() -> None:
    translator = make_translator(lambda request: httpx.Response(200, json={"unexpected": True}))
    assert asyncio.run(translator.translate("Hello", "vi")) == "[EN] Hello"


def test_translator_without_api_key_falls_back_without_network() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("network must not be used when the API key is missing")

    translator = make_translator(handler, api_key="")
    assert asyncio.run(translator.translate("Hello", "vi")) == "[EN] Hello"


def test_translator_empty_text_returns_empty() -> None:
    translator = make_translator(lambda request: ok_response("should not be called"))
    assert asyncio.run(translator.translate("   ", "vi")) == ""


def test_fallback_translation_prefix() -> None:
    assert fallback_translation("Hello") == "[EN] Hello"
