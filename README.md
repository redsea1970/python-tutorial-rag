# Python Tutorial RAG

A Retrieval-Augmented Generation (RAG) assistant for the official Python Tutorial documentation.

The project retrieves relevant sections from the Python documentation and uses a local language model to generate answers with source references. Users can interact with the assistant through a Telegram bot.

## Features

- Parsing official Python Tutorial documentation.
- Structure-aware text chunking.
- Multilingual semantic embeddings.
- FAISS vector search.
- Hybrid retrieval using semantic search, BM25, and section-title matching.
- Reciprocal Rank Fusion (RRF).
- Candidate reranking.
- Local answer generation with Ollama and Qwen 2.5 3B.
- Telegram bot interface.
- Retrieval evaluation with Hit@1, Hit@3, and MRR.
- Docker-based deployment.

## Architecture

```mermaid
flowchart TD
    A[Python Tutorial] --> B[HTML Parser]
    B --> C[Structure-aware Chunker]
    C --> D[Documentation Chunks]
    D --> E[Sentence Transformers]
    E --> F[FAISS Index]
    D --> G[BM25 Index]
    D --> H[Title Matching]

    U[User Question] --> I[Hybrid Retrieval]
    F --> I
    G --> I
    H --> I
    I --> J[Reciprocal Rank Fusion]
    J --> K[Reranking]
    K --> L[Context Selection]
    L --> M[Ollama - Qwen 2.5 3B]
    M --> N[Answer with Sources]
    N --> O[Telegram Bot]
```

## Testing

Install development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run unit tests:

```bash
python -m pytest
```

Latest results:

- 82 tests passed.
- 96.57% total code coverage.
- Minimum required coverage: 95%.

Coverage is measured with pytest-cov and configured in pytest.ini.

## Retrieval Evaluation

The retrieval pipeline is evaluated against 18 questions in eval/questions.jsonl.

Run the evaluation in PowerShell:

```powershell
$env:PYTHONPATH = "."
python eval\eval.py
```

Latest evaluation results:

| Metric | Score |
|---|---:|
| Hit@1 | 1.0000 |
| Hit@3 | 1.0000 |
| MRR | 1.0000 |

All 18 evaluation questions retrieved their expected documentation section at rank 1.
