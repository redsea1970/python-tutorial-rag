import json

import numpy as np

import index


def test_load_chunks_reads_jsonl(tmp_path, monkeypatch):
    chunks_file = tmp_path / "chunks.jsonl"
    chunks_file.write_text(
        '{"id": 1, "text": "Python"}\n\n'
        '{"id": 2, "text": "Functions"}\n',
        encoding="utf-8",
    )

    monkeypatch.setattr(index, "CHUNKS", chunks_file)

    result = index.load_chunks()

    assert len(result) == 2
    assert result[0]["text"] == "Python"
    assert result[1]["id"] == 2


def test_main_builds_and_saves_faiss_index(
    tmp_path, monkeypatch, capsys
):
    chunks = [
        {
            "id": 0,
            "text": "Python tutorial",
            "url": "https://docs.python.org/tutorial/",
            "anchor": "intro",
            "section_title": "Introduction",
            "page_title": "Python",
        },
        {
            "id": 1,
            "text": "Python functions",
            "url": "https://docs.python.org/tutorial/",
            "anchor": "functions",
            "section_title": "Functions",
            "page_title": "Python",
        },
    ]

    monkeypatch.setattr(index, "load_chunks", lambda: chunks)

    index_out = tmp_path / "faiss.index"
    meta_out = tmp_path / "meta.json"

    monkeypatch.setattr(index, "INDEX_OUT", index_out)
    monkeypatch.setattr(index, "META_OUT", meta_out)

    class FakeModel:
        def encode(self, texts, **kwargs):
            assert texts == ["Python tutorial", "Python functions"]
            assert kwargs["batch_size"] == 32
            return np.array([[1.0, 0.0], [0.0, 1.0]])

    monkeypatch.setattr(
        index, "SentenceTransformer", lambda name: FakeModel()
    )

    class FakeFaissIndex:
        def __init__(self, dimension):
            self.dimension = dimension
            self.vectors = None

        def add(self, vectors):
            self.vectors = vectors

    saved = {}

    def fake_write_index(faiss_index, path):
        saved["index"] = faiss_index
        saved["path"] = path

    monkeypatch.setattr(
        index.faiss, "IndexFlatIP", FakeFaissIndex
    )
    monkeypatch.setattr(
        index.faiss, "normalize_L2", lambda vectors: None
    )
    monkeypatch.setattr(
        index.faiss, "write_index", fake_write_index
    )

    index.main()

    metadata = json.loads(meta_out.read_text(encoding="utf-8"))

    assert len(metadata) == 2
    assert metadata[0]["section_title"] == "Introduction"
    assert saved["index"].dimension == 2
    assert saved["index"].vectors.shape == (2, 2)
    assert saved["path"] == str(index_out)

    output = capsys.readouterr().out
    assert "chunks: 2" in output
    assert "dim: 2" in output