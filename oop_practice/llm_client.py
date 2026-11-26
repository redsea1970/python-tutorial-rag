import json
from pathlib import Path

HISTORY_FILE = Path(__file__).parent / "chat_history.json"


class AIClient:
    def __init__(self):
        self.history = []
        self.load_history()

    def ask(self, question):
        self.history.append({"role": "user", "text": question})
        answer = self.generate_response(question)
        self.history.append({"role": "assistant", "text": answer})
        self.save_history()
        return answer

    def generate_response(self, question):
        previous_questions = [
            item["text"] for item in self.history[:-1]
            if item["role"] == "user"
        ]

        if previous_questions:
            return (
                f"Твой новый вопрос: {question}\n"
                f"Предыдущие вопросы: {previous_questions}"
            )

        return f"Это первый вопрос: {question}"

    def save_history(self):
        with open(HISTORY_FILE, "w", encoding="utf-8") as file:
            json.dump(self.history, file, ensure_ascii=False, indent=4)

    def load_history(self):
        if HISTORY_FILE.exists():
            with open(HISTORY_FILE, "r", encoding="utf-8") as file:
                self.history = json.load(file)

    def show_history(self):
        for message in self.history:
            print(f'{message["role"]}: {message["text"]}')


if __name__ == "__main__":
    ai = AIClient()

    while True:
        question = input("\nТы: ")

        if question.lower() in ("выход", "exit", "quit"):
            break

        if question.lower() == "история":
            ai.show_history()
            continue

        if question.lower() == "очистить":
            ai.history = []
            ai.save_history()
            print("История очищена.")
            continue

        print("\nAI:", ai.ask(question))