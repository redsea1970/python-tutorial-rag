import json
from types import SimpleNamespace

import rag


class FakeBM25:
    def __init__(self, documents):
        self.documents = documents


def test_load_initializes_model_index_and_bm25(monkeypatch, tmp_path):
    chunks = [
        {
            "page_title": "Python Tutorial",
            "section_title": "Reading and Writing Files",
            "text": "Python can read and write files.",
        },
        {
            "page_title": "Python Tutorial",
            "section_title": "Functions",
            "text": "Functions are defined using def.",
        },
    ]

    metadata = [
        {"id": "chunk-0", "url": "url-0"},
        {"id": "chunk-1", "url": "url-1"},
    ]

    meta_file = tmp_path / "meta.json"
    chunks_file = tmp_path / "chunks.jsonl"

    meta_file.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    chunks_file.write_text(
        "\n".join(json.dumps(chunk) for chunk in chunks),
        encoding="utf-8",
    )

    fake_model = object()
    fake_index = object()
    loaded_models = []
    loaded_indexes = []

    def fake_sentence_transformer(name):
        loaded_models.append(name)
        return fake_model

    def fake_read_index(path):
        loaded_indexes.append(path)
        return fake_index

    monkeypatch.setattr(rag, "_model", None)
    monkeypatch.setattr(rag, "_index", None)
    monkeypatch.setattr(rag, "_meta", None)
    monkeypatch.setattr(rag, "_chunks", None)
    monkeypatch.setattr(rag, "_bm25", None)
    monkeypatch.setattr(rag, "_title_bm25", None)

    monkeypatch.setattr(rag, "META", meta_file)
    monkeypatch.setattr(rag, "CHUNKS", chunks_file)
    monkeypatch.setattr(rag, "INDEX", tmp_path / "fake.index")

    monkeypatch.setattr(
        rag,
        "SentenceTransformer",
        fake_sentence_transformer,
    )
    monkeypatch.setattr(
        rag,
        "faiss",
        SimpleNamespace(read_index=fake_read_index),
    )
    monkeypatch.setattr(rag, "BM25Okapi", FakeBM25)

    rag._load()

    assert rag._model is fake_model
    assert rag._index is fake_index
    assert rag._meta == metadata
    assert rag._chunks == chunks

    assert len(loaded_models) == 1
    assert loaded_models[0] == rag.MODEL_NAME

    assert len(loaded_indexes) == 1

    assert isinstance(rag._bm25, FakeBM25)
    assert isinstance(rag._title_bm25, FakeBM25)

    assert len(rag._bm25.documents) == 2
    assert len(rag._title_bm25.documents) == 2


def test_load_skips_initialization_when_model_exists(monkeypatch):
    existing_model = object()

    monkeypatch.setattr(rag, "_model", existing_model)

    def unexpected_call(*args, **kwargs):
        raise AssertionError("Model should not be loaded again")

    monkeypatch.setattr(rag, "SentenceTransformer", unexpected_call)

    rag._load()

    assert rag._model is existing_model


def test_normalize_token_converts_ies_to_y():
    assert rag._normalize_token("stories") == "story"
    assert rag._normalize_token("categories") == "category"