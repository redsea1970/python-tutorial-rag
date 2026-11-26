import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from aiogram import Bot, Dispatcher
from aiogram.filters import Command
from aiogram.types import Message
from dotenv import load_dotenv

# Пути относительно корня проекта
ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

TOKEN = os.getenv("BOT_TOKEN")

if not TOKEN:
    raise RuntimeError("BOT_TOKEN не найден. Проверьте файл .env в корне проекта.")

LOG = ROOT / "logs" / "queries.jsonl"
LOG.parent.mkdir(parents=True, exist_ok=True)

# Импортируем RAG-модуль
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag import answer

bot = Bot(token=TOKEN)
dp = Dispatcher()


def get_reply(question: str) -> str:
    """Получает ответ из RAG и сохраняет запрос в лог."""

    result = answer(question)

    source = result["source"] or "Источник не указан"
    response = result["text"]

    text = f"{response}\n\nИсточник: {source}"

    log_record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "q": question,
        "score": result["score"],
        "source": source,
    }

    with LOG.open("a", encoding="utf-8") as file:
        file.write(json.dumps(log_record, ensure_ascii=False) + "\n")

    return text[:4000]


@dp.message(Command("start"))
async def start(message: Message):
    await message.answer(
        "Привет! Я учебный AI-ассистент по Python Tutorial.\n\n"
        "Напиши вопрос по Python, и я попробую найти ответ "
        "в документации.\n\n"
        "Также можно использовать команду:\n"
        "/ask How to define a function?"
    )


@dp.message(Command("help"))
async def help_cmd(message: Message):
    await message.answer(
        "Как пользоваться ботом:\n\n"
        "1. Напиши вопрос обычным сообщением.\n"
        "2. Или используй команду /ask.\n\n"
        "Например:\n"
        "/ask How do f-strings work?"
    )


@dp.message(Command("ask"))
async def ask(message: Message):
    question = (message.text or "").partition(" ")[2].strip()

    if not question:
        await message.answer(
            "Напиши вопрос после команды.\n" "Пример: /ask How to define a function?"
        )
        return

    await process_question(message, question)


@dp.message()
async def any_text(message: Message):
    question = (message.text or "").strip()

    if question:
        await process_question(message, question)


async def process_question(message: Message, question: str):
    await message.answer("Ищу ответ в документации...")

    try:
        response = await asyncio.to_thread(get_reply, question)
        await message.answer(response)

    except Exception:
        await message.answer(
            "Не удалось обработать вопрос. "
            "Проверьте работу RAG и попробуйте ещё раз."
        )


async def main():
    print("Telegram-бот запущен.")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        pass
