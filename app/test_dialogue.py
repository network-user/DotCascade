"""Память звонка попадает в следующий запрос текстовой модели."""

from __future__ import annotations

import unittest

from dialogue import Dialogue


class DialogueMemoryTests(unittest.TestCase):
    def test_second_turn_still_sees_the_first(self) -> None:
        talk = Dialogue("Ты Дед Мороз. Ребёнок {name}. Факты: {facts}. Подарок: {gift}.", "Миша", "динозавры", "конструктор")
        talk.add_assistant("Алло, Миша? Хо-хо-хо! Это Дед Мороз.")
        talk.add_user("Привет! Я люблю тираннозавров.")
        talk.add_assistant("Тираннозавр большой и громкий.")
        talk.add_user("А какой у него хвост?")

        sent = talk.messages()
        system = sent[0]["content"]
        self.assertIn("Миша: Привет! Я люблю тираннозавров.", system)
        self.assertIn("Ты: Тираннозавр большой и громкий.", system)
        self.assertIn("не переспрашивай", system)
        self.assertEqual("user", sent[-1]["role"])
        self.assertEqual("А какой у него хвост?", sent[-1]["content"])
        self.assertTrue(any(item["content"] == "Тираннозавр большой и громкий." for item in sent[1:]))

    def test_unheard_reply_leaves_the_memory(self) -> None:
        talk = Dialogue("Правила {name} {facts} {gift}", "Миша", "динозавры", "конструктор")
        talk.add_assistant("Алло, Миша?")
        talk.add_user("Привет.")
        talk.add_assistant("Расскажи про садик.")
        talk.drop_last_assistant("Расскажи про садик.")
        talk.add_user("Я хочу конструктор.")

        system = talk.messages()[0]["content"]
        self.assertIn("Миша: Привет.", system)
        self.assertNotIn("садик", system)
        self.assertIn("конструктор", talk.messages()[-1]["content"])

    def test_same_reply_is_not_stored_twice(self) -> None:
        talk = Dialogue("Правила {name} {facts} {gift}", "Миша", "динозавры", "конструктор")
        talk.add_assistant("Хо-хо-хо.")
        self.assertTrue(talk.ends_with_assistant("Хо-хо-хо."))
        if not talk.ends_with_assistant("Хо-хо-хо."):
            talk.add_assistant("Хо-хо-хо.")
        self.assertEqual(1, len(talk))


if __name__ == "__main__":
    unittest.main()
