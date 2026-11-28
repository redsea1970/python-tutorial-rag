import numpy as np
import rag


class FakeModel:
    def encode(self, texts, convert_to_numpy=True):
        return np.array([[1.0, 0.0]], dtype="float32")


class FakeIndex:
    ntotal = 3

    def search(self, query, k):
        scores = np.array([[0.9, 0.8, 0.7]], dtype="float32")
        ids = np.array([[0, 1, 2]], dtype="int64")
        return scores[:, :k], ids[:, :k]


class FakeBM25:
    def __init__(self, scores):
        self.scores = np.array(scores, dtype="float32")

    def get_scores(self, tokens):
        return self.scores


def prepare_retrieve(monkeypatch):
    chunks = [
        {
            "page_title": "Python",
            "section_title": "Functions",
            "text": "How to define functions",
        },
        {
            "page_title": "Python",
            "section_title": "Classes",
            "text": "How to define classes",
        },
        {
            "page_title": "Python",
            "section_title": "Modules",
            "text": "How to import modules",
        },
    ]

    meta = [
        {
            "id": f"chunk-{i}",
            "url": f"https://docs.python.org/3/tutorial/{i}",
            "section_title": chunks[i]["section_title"],
        }
        for i in range(3)
    ]

    monkeypatch.setattr(rag, "_load", lambda: None)
    monkeypatch.setattr(rag, "translate_query", lambda query: query)
    monkeypatch.setattr(rag, "_model", FakeModel())
    monkeypatch.setattr(rag, "_index", FakeIndex())
    monkeypatch.setattr(rag, "_chunks", chunks)
    monkeypatch.setattr(rag, "_meta", meta)
    monkeypatch.setattr(rag, "_bm25", FakeBM25([3.0, 2.0, 1.0]))
    monkeypatch.setattr(rag, "_title_bm25", FakeBM25([1.0, 3.0, 2.0]))
    monkeypatch.setattr(rag, "CANDIDATES", 3)
    monkeypatch.setattr(rag, "faiss", type("FakeFaiss", (), {
        "normalize_L2": staticmethod(lambda query: None)
    }))


def test_retrieve_returns_requested_number_of_results(monkeypatch):
    prepare_retrieve(monkeypatch)

    results = rag.retrieve("functions", k=2)

    assert len(results) == 2


def test_retrieve_returns_expected_result_fields(monkeypatch):
    prepare_retrieve(monkeypatch)

    results = rag.retrieve("functions", k=1)

    assert set(results[0]) == {
        "score",
        "rrf_score",
        "semantic_score",
        "bm25_score",
        "title_score",
        "exact_title_score",
        "id",
        "url",
        "section_title",
        "text",
        "search_query",
    }


def test_retrieve_combines_search_results(monkeypatch):
    prepare_retrieve(monkeypatch)

    results = rag.retrieve("functions", k=3)

    assert len(results) == 3
    assert {item["id"] for item in results} == {
        "chunk-0",
        "chunk-1",
        "chunk-2",
    }


def test_retrieve_uses_translated_query(monkeypatch):
    prepare_retrieve(monkeypatch)
    monkeypatch.setattr(
        rag,
        "translate_query",
        lambda query: "translated functions",
    )

    results = rag.retrieve("функции", k=1)

    assert results[0]["search_query"] == "translated functions"


def test_retrieve_returns_results_in_ranked_order(monkeypatch):
    prepare_retrieve(monkeypatch)

    results = rag.retrieve("functions", k=3)

    scores = [item["score"] for item in results]

    assert scores == sorted(scores, reverse=True)