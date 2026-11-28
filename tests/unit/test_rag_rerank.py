import json

import rag


def make_hit(title, text, url=None):
    return {
        "section_title": title,
        "text": text,
        "url": url or f"https://docs.python.org/{title}",
        "search_query": "class objects",
    }


class FakeResponse:
    def __init__(self, response):
        self.data = {"response": response}

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def test_rerank_returns_empty_list_for_empty_hits():
    assert rag.rerank_hits("question", []) == []


def test_rerank_removes_duplicate_chunks(monkeypatch):
    first = make_hit("Classes", "Class documentation", "same-url")
    duplicate = make_hit("Classes", "Class documentation", "same-url")
    second = make_hit("Class Objects", "Object documentation")

    monkeypatch.setattr(
        rag.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(
            json.dumps({"scores": [{"id": 0, "score": 50},
                                   {"id": 1, "score": 90}]})
        ),
    )

    result = rag.rerank_hits("What are class objects?", [
        first, duplicate, second
    ])

    assert len(result) == 2
    assert result[0] is second
    assert result[1] is first


def test_rerank_prefers_exact_title_match(monkeypatch):
    parent = make_hit("Classes", "General class documentation")
    specific = make_hit("Class Objects", "Class object documentation")

    monkeypatch.setattr(
        rag.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(
            json.dumps({"scores": [{"id": 0, "score": 100},
                                   {"id": 1, "score": 10}]})
        ),
    )

    result = rag.rerank_hits(
        "What are class objects?",
        [parent, specific],
    )

    assert result[0] is specific


def test_rerank_uses_model_scores_when_title_scores_are_equal(monkeypatch):
    first = make_hit("Python", "First text")
    second = make_hit("Python", "Second text")

    monkeypatch.setattr(
        rag.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(
            json.dumps({"scores": [{"id": 0, "score": 20},
                                   {"id": 1, "score": 90}]})
        ),
    )

    result = rag.rerank_hits("unrelated question", [first, second])

    assert result[0] is second


def test_rerank_sends_json_request(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout

        return FakeResponse('{"scores": [{"id": 0, "score": 80}]}')

    monkeypatch.setattr(rag.requests, "post", fake_post)

    hit = make_hit("Class Objects", "Class object documentation")
    rag.rerank_hits("What are class objects?", [hit])

    assert captured["url"] == rag.OLLAMA_URL
    assert captured["json"]["model"] == rag.LLM_MODEL
    assert captured["json"]["stream"] is False
    assert captured["json"]["format"] == "json"
    assert captured["json"]["options"]["temperature"] == 0
    assert captured["timeout"] == rag.LLM_TIMEOUT


def test_rerank_returns_original_order_on_request_error(monkeypatch):
    first = make_hit("Classes", "First")
    second = make_hit("Class Objects", "Second")

    def raise_error(*args, **kwargs):
        raise rag.requests.ConnectionError("Ollama unavailable")

    monkeypatch.setattr(rag.requests, "post", raise_error)

    result = rag.rerank_hits(
        "What are class objects?",
        [first, second],
    )

    assert result == [first, second]


def test_rerank_returns_original_order_on_invalid_json(monkeypatch):
    first = make_hit("Classes", "First")
    second = make_hit("Class Objects", "Second")

    monkeypatch.setattr(
        rag.requests,
        "post",
        lambda *args, **kwargs: FakeResponse("not valid json"),
    )

    result = rag.rerank_hits(
        "What are class objects?",
        [first, second],
    )

    assert result == [first, second]