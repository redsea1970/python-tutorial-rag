import asyncio
from unittest.mock import AsyncMock

import bot


def make_message(text=None):
    from types import SimpleNamespace

    return SimpleNamespace(
        text=text,
        answer=AsyncMock(),
    )


def test_start_sends_welcome_message():
    message = make_message()

    asyncio.run(bot.start(message))

    message.answer.assert_awaited_once()
    assert "учебный AI-ассистент" in message.answer.call_args.args[0]
    assert "/ask" in message.answer.call_args.args[0]


def test_help_cmd_sends_instructions():
    message = make_message()

    asyncio.run(bot.help_cmd(message))

    message.answer.assert_awaited_once()
    assert "Как пользоваться ботом" in message.answer.call_args.args[0]
    assert "/ask" in message.answer.call_args.args[0]


def test_ask_without_question_sends_hint():
    message = make_message("/ask")

    asyncio.run(bot.ask(message))

    message.answer.assert_awaited_once()
    assert "Напиши вопрос после команды" in message.answer.call_args.args[0]


def test_ask_processes_question(monkeypatch):
    message = make_message("/ask How do functions work?")
    process = AsyncMock()

    monkeypatch.setattr(bot, "process_question", process)

    asyncio.run(bot.ask(message))

    process.assert_awaited_once_with(
        message,
        "How do functions work?",
    )


def test_ask_handles_empty_message_text(monkeypatch):
    message = make_message(None)

    asyncio.run(bot.ask(message))

    message.answer.assert_awaited_once()


def test_any_text_processes_nonempty_message(monkeypatch):
    message = make_message("  What are Python classes?  ")
    process = AsyncMock()

    monkeypatch.setattr(bot, "process_question", process)

    asyncio.run(bot.any_text(message))

    process.assert_awaited_once_with(
        message,
        "What are Python classes?",
    )


def test_any_text_ignores_empty_message():
    message = make_message("   ")

    asyncio.run(bot.any_text(message))

    message.answer.assert_not_awaited()


def test_process_question_sends_response(monkeypatch):
    message = make_message("Python question")

    monkeypatch.setattr(
        bot.asyncio,
        "to_thread",
        AsyncMock(return_value="Python answer"),
    )

    asyncio.run(bot.process_question(message, "Python question"))

    assert message.answer.await_count == 2
    assert message.answer.await_args_list[0].args[0] == (
        "Ищу ответ в документации..."
    )
    assert message.answer.await_args_list[1].args[0] == "Python answer"


def test_process_question_handles_exception(monkeypatch):
    message = make_message("Python question")

    async def raise_error(*args, **kwargs):
        raise RuntimeError("RAG error")

    monkeypatch.setattr(bot.asyncio, "to_thread", raise_error)

    asyncio.run(bot.process_question(message, "Python question"))

    assert message.answer.await_count == 2
    assert "Не удалось обработать вопрос" in (
        message.answer.await_args_list[1].args[0]
    )


def test_main_starts_polling(monkeypatch, capsys):
    polling = AsyncMock()
    monkeypatch.setattr(bot.dp, "start_polling", polling)

    asyncio.run(bot.main())

    polling.assert_awaited_once_with(bot.bot)
    assert "Telegram-бот запущен." in capsys.readouterr().out