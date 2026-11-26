import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import requests
import os

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ROOT = Path(__file__).resolve().parent.parent

INDEX = ROOT / "data" / "faiss.index"
META = ROOT / "data" / "meta.json"
CHUNKS = ROOT / "data" / "chunks.jsonl"

THRESHOLD = 0.35
CANDIDATES = 40
RRF_K = 60
TITLE_WEIGHT = 0.5
EXACT_TITLE_WEIGHT = 0.05
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
LLM_MODEL = "qwen2.5:3b"
LLM_TIMEOUT = 300

_model = None
_index = None
_meta = None
_chunks = None
_bm25 = None
_title_bm25 = None


def _normalize_token(word):
    special = {
        "defining": "define",
        "definition": "define",
    }

    if word in special:
        return special[word]

    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"

    if word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]

    if word.endswith("ing") and len(word) > 5:
        word = word[:-3]
        if len(word) > 2 and word[-1] == word[-2]:
            word = word[:-1]
        return word

    if word.endswith("ed") and len(word) > 4:
        return word[:-2]

    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]

    return word


def _tokenize(text):
    words = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
    return [_normalize_token(word) for word in words]


STOPWORDS = {
    "what",
    "is",
    "a",
    "an",
    "the",
    "how",
    "do",
    "does",
    "i",
    "to",
    "with",
    "and",
    "of",
    "in",
    "for",
    "from",
    "on",
    "have",
    "has",
    "are",
    "can",
    "my",
    "your",
}


def _exact_title_score(query, title):
    def prepare(text):
        words = _tokenize(text)
        words = [
            word[:-1] if word.endswith("e") and len(word) > 4 else word
            for word in words
        ]
        return {word for word in words if word not in STOPWORDS}

    query_words = prepare(query)
    title_words = prepare(title)

    if not query_words or not title_words:
        return 0.0

    overlap = len(query_words & title_words)

    if overlap == 0:
        return 0.0

    query_coverage = overlap / len(query_words)
    title_coverage = overlap / len(title_words)

    return query_coverage * title_coverage


def _load():
    global _model, _index, _meta, _chunks, _bm25, _title_bm25

    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
        _index = faiss.read_index(str(INDEX))
        _meta = json.loads(META.read_text(encoding="utf-8"))

        with CHUNKS.open(encoding="utf-8") as f:
            _chunks = [json.loads(line) for line in f if line.strip()]

        documents = [
            _tokenize(c["page_title"] + " " + c["section_title"] + " " + c["text"])
            for c in _chunks
        ]

        titles = [
            _tokenize(c["section_title"] + " " + c["page_title"]) for c in _chunks
        ]

        _bm25 = BM25Okapi(documents)
        _title_bm25 = BM25Okapi(titles)


def _rank_map(scores, limit):
    ids = np.argsort(scores)[::-1][:limit]
    return {int(i): float(scores[i]) for i in ids if scores[i] > 0}


def _rank_positions(scores):
    ordered = sorted(scores, key=scores.get, reverse=True)
    return {doc_id: rank + 1 for rank, doc_id in enumerate(ordered)}


def retrieve(query, k=5):
    _load()
    search_query = translate_query(query)

    tokens = _tokenize(search_query)

    bm25_scores = _bm25.get_scores(tokens)
    title_scores = _title_bm25.get_scores(tokens)

    bm25 = _rank_map(bm25_scores, CANDIDATES)
    title = _rank_map(title_scores, CANDIDATES)

    q = _model.encode([search_query], convert_to_numpy=True).astype("float32")

    faiss.normalize_L2(q)

    search_k = min(CANDIDATES, _index.ntotal)
    semantic_scores, semantic_ids = _index.search(q, search_k)

    semantic = {
        int(i): float(score)
        for score, i in zip(semantic_scores[0], semantic_ids[0])
        if i >= 0
    }

    semantic_ranks = _rank_positions(semantic)
    bm25_ranks = _rank_positions(bm25)
    title_ranks = _rank_positions(title)

    candidates = set(semantic) | set(bm25) | set(title)

    ranked = []

    for i in candidates:
        rrf_score = 0.0

        if i in semantic_ranks:
            rrf_score += 1.0 / (RRF_K + semantic_ranks[i])

        if i in bm25_ranks:
            rrf_score += 1.0 / (RRF_K + bm25_ranks[i])

        if i in title_ranks:
            rrf_score += TITLE_WEIGHT / (RRF_K + title_ranks[i])

        exact_title_score = _exact_title_score(
            search_query,
            _chunks[i]["section_title"],
        )

        rrf_score += EXACT_TITLE_WEIGHT * exact_title_score

        ranked.append(
            {
                "rrf_score": rrf_score,
                "semantic_score": semantic.get(i, 0.0),
                "bm25_score": bm25.get(i, 0.0),
                "title_score": title.get(i, 0.0),
                "exact_title_score": exact_title_score,
                "id": i,
            }
        )

    ranked.sort(
        key=lambda x: (
            x["rrf_score"],
            x["semantic_score"],
            x["id"],
        ),
        reverse=True,
    )

    out = []

    for item in ranked[:k]:
        i = item["id"]
        m = _meta[i]
        c = _chunks[i]

        out.append(
            {
                "score": float(item["rrf_score"]),
                "rrf_score": float(item["rrf_score"]),
                "semantic_score": float(item["semantic_score"]),
                "bm25_score": float(item["bm25_score"]),
                "title_score": float(item["title_score"]),
                "exact_title_score": float(item["exact_title_score"]),
                "id": m["id"],
                "url": m["url"],
                "section_title": m["section_title"],
                "text": c["text"],
                "search_query": search_query,
            }
        )

    return out


def translate_query(query):
    prompt = f"""
Translate the following Python programming question
into English for searching technical documentation.

Rules:
1. Preserve the exact technical meaning.
2. Do not answer the question.
3. Return only the translated search query.
4. Keep Python keywords and technical terms in English.
5. Use terminology commonly found in official Python documentation.
6. For questions about creating a Python function, use
   "define a function" or "function definition".
7. Prefer terminology from Python documentation section titles.

Question:
{query}
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_predict": 100,
                },
            },
            timeout=LLM_TIMEOUT,
        )

        response.raise_for_status()

        translated = response.json()["response"].strip()
        return translated if translated else query

    except requests.RequestException:
        return query


def generate_answer(query, hits):
    context_parts = []

    for hit in hits:
        context_parts.append(
            f"Раздел: {hit['section_title']}\n" f"Документация:\n{hit['text']}"
        )

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""
Ты — технический AI-ассистент по Python.

Ответь на вопрос пользователя, используя только
предоставленную документацию.

Правила:
1. Отвечай на русском языке.
2. Используй только предоставленную документацию.
3. Не придумывай факты, примеры или код.
4. Копируй код из документации дословно.
5. Не меняй имена функций, аргументы и значения.
6. Не объединяй разные примеры.
7. Если в документации есть пример, используй его без переименования.
8. Объясняй только то, что подтверждается документацией.
9. Сначала дай краткое объяснение, затем код и его разбор.
10. Если данных недостаточно, сообщи об этом.

11. Сохраняй точный смысл технических терминов документации.
12. Не смешивай разные понятия. Instantiation — создание экземпляра, initialization — инициализация. Не используй их как синонимы.
13. Если контекст содержит подходящий пример кода, включи его в ответ.
14. Сохраняй исходные имена, аргументы, значения и порядок инструкций в примерах.
15. Не добавляй факты и код, которые не подтверждены контекстом.
16. Не повторяй одну мысль и не добавляй противоречивые объяснения.

Вопрос:
{query}

Документация:
{context}

Ответ:
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_ctx": 4096,
                "num_predict": 500,
            },
        },
        timeout=LLM_TIMEOUT,
    )

    response.raise_for_status()

    result = response.json()

    return result["response"].strip()


def rerank_hits(query, hits):
    if not hits:
        return []

    # Убираем повторяющиеся фрагменты одного раздела.
    unique_hits = []
    seen_chunks = set()

    for hit in hits:
        key = (hit.get("url", ""), hit.get("text", ""))

        if key in seen_chunks:
            continue

        seen_chunks.add(key)
        unique_hits.append(hit)

    search_query = hits[0].get("search_query", query)
    query_tokens = {
        word for word in _tokenize(search_query)
        if word not in STOPWORDS
    }

    candidates = []

    for i, hit in enumerate(unique_hits):
        # Сравниваем запрос с названием конечного подраздела.
        leaf_title = hit["section_title"].split(" > ")[-1]

        title_tokens = {word for word in _tokenize(leaf_title) if word not in STOPWORDS}

        overlap = len(query_tokens & title_tokens)

        recall = overlap / len(query_tokens) if query_tokens else 0.0
        precision = overlap / len(title_tokens) if title_tokens else 0.0

        title_match = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        candidates.append(
            {
                "id": i,
                "title": hit["section_title"],
                "leaf_title": leaf_title,
                "text": hit["text"][:400],
                "title_match": round(title_match, 3),
                "exact_title_score": round(
                    _exact_title_score(search_query, leaf_title), 3
                ),
            }
        )

    prompt = f"""
Ты — эксперт по поиску в документации Python.

Вопрос пользователя:
{query}
English search query: {search_query}

Кандидаты:
{json.dumps(candidates, ensure_ascii=False)}

Оцени каждый фрагмент от 0 до 100.

Правила:
1. Оценивай соответствие вопросу по смыслу и содержанию.
2. Учитывай название конечного подраздела.
3. Предпочитай наиболее конкретный раздел, который прямо
   отвечает на вопрос, если его название точно соответствует
   предмету вопроса.
4. Не предпочитай родительский раздел только потому,
   что он шире. Например, для "What are class objects?"
   предпочитай "Class Objects", а не "Classes".
5. Для "How do I import a module?" предпочитай
   "Modules", а не "Importing from a Package".
6. Не путай импорт обычного модуля с импортом
   всех объектов из пакета через import *.
7. Для вопроса о чтении и записи файлов предпочитай
   "Reading and writing files", а не отдельные методы или JSON.
8. Не ставь фрагмент выше только потому,
   что в его тексте встречается похожее слово.

Верни только JSON:

{{
    "scores": [
        {{"id": 0, "score": 50}},
        {{"id": 1, "score": 50}}
    ]
}}
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": 0,
                    "num_predict": 200,
                },
            },
            timeout=LLM_TIMEOUT,
        )

        response.raise_for_status()

        result = response.json()
        data = json.loads(result["response"])

        scores = {item["id"]: item["score"] for item in data["scores"]}
        ranked_hits = sorted(
            enumerate(unique_hits),
            key=lambda item: (
                candidates[item[0]]["exact_title_score"],
                candidates[item[0]]["title_match"],
                scores.get(item[0], 0),
            ),
            reverse=True,
        )

        return [hit for _, hit in ranked_hits]

    except Exception as e:
        print(f"Ошибка reranking: {e}")
        return unique_hits


def answer(query, k=5):
    hits = retrieve(query, k=max(k, 20))

    if not hits:
        return {
            "text": "Нет данных в документации.",
            "source": None,
            "score": 0.0,
        }

    best = hits[0]

    if best["semantic_score"] < THRESHOLD and best["exact_title_score"] < 0.5:
        titles = ", ".join(dict.fromkeys(h["section_title"] for h in hits[:3]))

        return {
            "text": "Не нашёл точного ответа в документации. Ближайшие темы: " + titles,
            "source": best["url"],
            "score": best["semantic_score"],
        }

    ranked_hits = rerank_hits(query, hits)

    selected = [
        hit for hit in ranked_hits
        if hit["text"].strip()
    ][:3]

    if not selected:
        return {
            "text": "Не удалось найти подходящие фрагменты документации.",
            "source": None,
            "score": best["semantic_score"],
        }

    generated_text = generate_answer(query, selected)

    sources = list(dict.fromkeys(hit["url"] for hit in selected))

    return {
        "text": generated_text[:3500],
        "source": "\n".join(sources),
        "score": best["semantic_score"],
    }


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What are f-strings?"
    hits = retrieve(q)

    print("Q:", q)

    for h in hits:
        print(
            "\n",
            h["section_title"],
            "| RRF:",
            round(h["rrf_score"], 5),
            "| Semantic:",
            round(h["semantic_score"], 3),
            "| BM25:",
            round(h["bm25_score"], 3),
            "| Title:",
            round(h["title_score"], 3),
            "| URL:",
            h["url"],
        )
