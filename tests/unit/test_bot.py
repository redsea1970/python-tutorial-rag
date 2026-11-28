import json

import bot


def test_get_reply_returns_answer_and_source(tmp_path, monkeypatch):
    log_file = tmp_path / "queries.jsonl"

    monkeypatch.setattr(bot, "LOG", log_file)
    monkeypatch.setattr(
        bot,
        "answer",
        lambda question: {
            "text": "Python uses functions defined with def.",
            "source": "https://docs.python.org/3/tutorial/",
            "score": 0.87,
        },
    )

    result = bot.get_reply("What is a function?")

    assert result == (
        "Python uses functions defined with def.\n\n"
        "Источник: https://docs.python.org/3/tutorial/"
    )
    assert log_file.exists()


def test_get_reply_logs_question_and_score(tmp_path, monkeypatch):
    log_file = tmp_path / "queries.jsonl"

    monkeypatch.setattr(bot, "LOG", log_file)
    monkeypatch.setattr(
        bot,
        "answer",
        lambda question: {
            "text": "Test answer",
            "source": "test.html",
            "score": 0.75,
        },
    )

    bot.get_reply("Test question")

    record = json.loads(log_file.read_text(encoding="utf-8").strip())

    assert record["q"] == "Test question"
    assert record["score"] == 0.75
    assert record["source"] == "test.html"
    assert "ts" in record


def test_get_reply_uses_fallback_when_source_is_missing(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(bot, "LOG", tmp_path / "queries.jsonl")
    monkeypatch.setattr(
        bot,
        "answer",
        lambda question: {
            "text": "Test answer",
            "source": None,
            "score": 0.0,
        },
    )

    result = bot.get_reply("Unknown question")

    assert "Источник: Источник не указан" in result


def test_get_reply_truncates_long_response(tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "LOG", tmp_path / "queries.jsonl")
    monkeypatch.setattr(
        bot,
        "answer",
        lambda question: {
            "text": "A" * 5000,
            "source": "test.html",
            "score": 0.5,
        },
    )

    result = bot.get_reply("Long question")

    assert len(result) == 4000