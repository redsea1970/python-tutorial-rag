from types import SimpleNamespace

import pytest
import requests
import rag


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def test_translate_query_returns_translated_text(monkeypatch):
    monkeypatch.setattr(
        rag.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(
            {"response": "define a function"}
        ),
    )

    result = rag.translate_query("Как определить функцию?")

    assert result == "define a function"


def test_translate_query_returns_original_when_translation_is_empty(monkeypatch):
    monkeypatch.setattr(
        rag.requests,
        "post",
        lambda *args, **kwargs: FakeResponse({"response": "   "}),
    )

    query = "Как определить функцию?"

    assert rag.translate_query(query) == query


def test_translate_query_returns_original_on_request_error(monkeypatch):
    def raise_error(*args, **kwargs):
        raise requests.ConnectionError("Ollama unavailable")

    monkeypatch.setattr(rag.requests, "post", raise_error)

    query = "Как определить функцию?"

    assert rag.translate_query(query) == query


def test_translate_query_sends_expected_request(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return FakeResponse({"response": "function definition"})

    monkeypatch.setattr(rag.requests, "post", fake_post)

    rag.translate_query("Как определить функцию?")

    assert captured["url"] == rag.OLLAMA_URL
    assert captured["json"]["model"] == rag.LLM_MODEL
    assert captured["json"]["stream"] is False
    assert captured["json"]["options"]["temperature"] == 0
    assert captured["timeout"] == rag.LLM_TIMEOUT


def test_generate_answer_returns_response(monkeypatch):
    monkeypatch.setattr(
        rag.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(
            {"response": "Ответ Python"}
        ),
    )

    hits = [
        {
            "section_title": "Functions",
            "text": "The def keyword introduces a function definition.",
        }
    ]

    result = rag.generate_answer("Что такое функция?", hits)

    assert result == "Ответ Python"


def test_generate_answer_sends_documentation_context(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return FakeResponse({"response": "Ответ"})

    monkeypatch.setattr(rag.requests, "post", fake_post)

    hits = [
        {
            "section_title": "Functions",
            "text": "The def keyword introduces a function definition.",
        }
    ]

    rag.generate_answer("Что такое функция?", hits)

    prompt = captured["json"]["prompt"]

    assert "Что такое функция?" in prompt
    assert "Functions" in prompt
    assert "The def keyword" in prompt
    assert captured["json"]["model"] == rag.LLM_MODEL
    assert captured["json"]["options"]["temperature"] == 0.1
    assert captured["timeout"] == rag.LLM_TIMEOUT


def test_generate_answer_propagates_request_error(monkeypatch):
    def raise_error(*args, **kwargs):
        raise requests.ConnectionError("Ollama unavailable")

    monkeypatch.setattr(rag.requests, "post", raise_error)

    with pytest.raises(requests.ConnectionError):
        rag.generate_answer("Question", [])