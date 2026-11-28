import rag


def make_hit(
    semantic_score=0.8,
    exact_title_score=0.0,
    text="Python documentation text",
    title="Python Tutorial",
    url="https://docs.python.org/3/tutorial/",
):
    return {
        "semantic_score": semantic_score,
        "exact_title_score": exact_title_score,
        "section_title": title,
        "text": text,
        "url": url,
    }


def test_answer_returns_empty_result_when_no_hits(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda query, k: [])

    result = rag.answer("unknown question")

    assert result == {
        "text": "Нет данных в документации.",
        "source": None,
        "score": 0.0,
    }


def test_answer_returns_fallback_for_low_confidence(monkeypatch):
    hit = make_hit(semantic_score=0.1, title="File Objects")
    monkeypatch.setattr(rag, "retrieve", lambda query, k: [hit])

    result = rag.answer("How do files work?")

    assert "Не нашёл точного ответа" in result["text"]
    assert "File Objects" in result["text"]
    assert result["source"] == hit["url"]
    assert result["score"] == 0.1


def test_answer_generates_response_and_deduplicates_sources(monkeypatch):
    hits = [
        make_hit(url="https://docs.python.org/3/tutorial/a.html"),
        make_hit(url="https://docs.python.org/3/tutorial/a.html"),
        make_hit(url="https://docs.python.org/3/tutorial/b.html"),
    ]

    monkeypatch.setattr(rag, "retrieve", lambda query, k: hits)
    monkeypatch.setattr(rag, "rerank_hits", lambda query, hits: hits)
    monkeypatch.setattr(
        rag,
        "generate_answer",
        lambda query, selected: "Generated answer",
    )

    result = rag.answer("What is Python?")

    assert result["text"] == "Generated answer"
    assert result["source"] == (
        "https://docs.python.org/3/tutorial/a.html\n"
        "https://docs.python.org/3/tutorial/b.html"
    )
    assert result["score"] == 0.8


def test_answer_returns_fallback_when_selected_hits_are_empty(monkeypatch):
    hit = make_hit()
    monkeypatch.setattr(rag, "retrieve", lambda query, k: [hit])
    monkeypatch.setattr(rag, "rerank_hits", lambda query, hits: [])

    result = rag.answer("What is Python?")

    assert result["text"] == (
        "Не удалось найти подходящие фрагменты документации."
    )
    assert result["source"] is None


def test_answer_truncates_generated_response(monkeypatch):
    hit = make_hit()
    monkeypatch.setattr(rag, "retrieve", lambda query, k: [hit])
    monkeypatch.setattr(rag, "rerank_hits", lambda query, hits: [hit])
    monkeypatch.setattr(
        rag,
        "generate_answer",
        lambda query, selected: "A" * 4000,
    )

    result = rag.answer("What is Python?")

    assert len(result["text"]) == 3500