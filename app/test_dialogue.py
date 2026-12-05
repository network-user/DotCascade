"""Память звонка попадает в следующий запрос текстовой модели."""

from __future__ import annotations

import unittest
from pathlib import Path

from dialogue import Dialogue
from llm_client import _polish_spoken

_PERSONA = Path(__file__).resolve().parents[1] / "persona"


class DialogueMemoryTests(unittest.TestCase):
    def test_second_turn_still_sees_the_first(self) -> None:
        talk = Dialogue("Ты Дед Мороз. Ребёнок {name}. Факты: {facts}. Подарок: {gift}.", "Миша", "динозавры", "конструктор")
        talk.add_assistant("Алло, Миша? Хо-хо-хо! Это Дед Мороз.")
        talk.add_user("Привет! Я люблю тираннозавров.")
        talk.add_assistant("Тираннозавр большой и громкий.")
        talk.add_user("А какой у него хвост?")

        sent = talk.messages()
        system = sent[0]["content"]
        self.assertNotIn("Миша: Привет", system)
        self.assertNotIn("Тираннозавр большой и громкий.", system)
        self.assertIn("не переспрашивай", system)
        self.assertIn("другими словами", system)
        self.assertIn("неясную реплику", system)
        self.assertIn("предыдущую свою реплику", system)
        self.assertEqual("user", sent[-1]["role"])
        self.assertEqual("А какой у него хвост?", sent[-1]["content"])
        self.assertTrue(any(item["content"] == "Привет! Я люблю тираннозавров." for item in sent[1:]))
        self.assertTrue(any(item["content"] == "Тираннозавр большой и громкий." for item in sent[1:]))

    def test_only_lines_outside_the_chat_window_enter_the_preamble(self) -> None:
        talk = Dialogue("Правила {name} {facts} {gift}", "Миша", "динозавры", "конструктор")
        talk.add_user("ранняя реплика про снег")
        talk.add_assistant("ранний ответ про снег")
        for index in range(6):
            talk.add_user(f"ход {index}")
            talk.add_assistant(f"ответ {index}")
        talk.add_user("сейчас")

        sent = talk.messages()
        system = sent[0]["content"]
        self.assertIn("Миша: ранняя реплика про снег", system)
        self.assertNotIn("ответ 5", system)
        self.assertTrue(any(item["content"] == "ответ 5" for item in sent[1:]))

    def test_unheard_reply_leaves_the_memory(self) -> None:
        talk = Dialogue("Правила {name} {facts} {gift}", "Миша", "динозавры", "конструктор")
        talk.add_assistant("Алло, Миша?")
        talk.add_user("Привет.")
        talk.add_assistant("Расскажи про садик.")
        talk.drop_last_assistant("Расскажи про садик.")
        talk.add_user("Я хочу конструктор.")

        sent = talk.messages()
        system = sent[0]["content"]
        self.assertNotIn("садик", system)
        self.assertNotIn("Миша: Привет", system)
        self.assertTrue(any(item["content"] == "Привет." for item in sent))
        self.assertIn("конструктор", sent[-1]["content"])

    def test_same_reply_is_not_stored_twice(self) -> None:
        talk = Dialogue("Правила {name} {facts} {gift}", "Миша", "динозавры", "конструктор")
        talk.add_assistant("Хо-хо-хо.")
        self.assertTrue(talk.ends_with_assistant("Хо-хо-хо."))
        if not talk.ends_with_assistant("Хо-хо-хо."):
            talk.add_assistant("Хо-хо-хо.")
        self.assertEqual(1, len(talk))


class SpokenPolishTests(unittest.TestCase):
    def test_transcript_paraphrase_is_not_spoken(self) -> None:
        messages = [
            {"role": "assistant", "content": "Алло, Миша? Хо-хо-хо! Это Дед Мороз."},
            {"role": "user", "content": "Привет, Дед Мороз."},
            {"role": "assistant", "content": "Хо-хо-хо! Ты уже ждал меня?"},
            {"role": "user", "content": "Довёл в этом году."},
        ]
        text = _polish_spoken("Хо-хо-хо! А что, ты уже ждал меня?", messages)
        self.assertEqual("Слышу тебя.", text)

    def test_first_laugh_is_allowed(self) -> None:
        messages = [
            {"role": "assistant", "content": "Алло, Миша? Хо-хо-хо! Это Дед Мороз."},
            {"role": "user", "content": "Привет."},
        ]
        text = _polish_spoken("Хо-хо-хо! Ты уже ждал меня?", messages)
        self.assertEqual("Хо-хо-хо! Ты уже ждал меня?", text)

    def test_repeated_laugh_is_removed_from_a_new_question(self) -> None:
        messages = [{"role": "assistant", "content": "Хо-хо-хо! Ты уже ждал меня?"}]
        text = _polish_spoken("Хо-хо-хо! А во что ты играешь?", messages)
        self.assertEqual("А во что ты играешь?", text)

    def test_reaction_stays_when_the_question_repeats(self) -> None:
        messages = [{"role": "assistant", "content": "Хо-хо-хо! Ты уже ждал меня?"}]
        text = _polish_spoken("Вот это здорово. А что, ты уже ждал меня?", messages)
        self.assertEqual("Вот это здорово.", text)

    def test_word_order_and_ending_still_count_as_the_same_question(self) -> None:
        messages = [{"role": "assistant", "content": "Ты уже ждал меня?"}]
        self.assertEqual("Слышу тебя.", _polish_spoken("Меня ты уже ждал?", messages))
        self.assertEqual("Слышу тебя.", _polish_spoken("Ты уже ждала меня?", messages))

    def test_another_person_and_another_topic_stay(self) -> None:
        waited = [{"role": "assistant", "content": "Ты уже ждал меня?"}]
        self.assertEqual("Ты уже ждал маму?", _polish_spoken("Ты уже ждал маму?", waited))
        likes = [{"role": "assistant", "content": "Тебе нравится зима?"}]
        self.assertEqual("Тебе нравится снег?", _polish_spoken("Тебе нравится снег?", likes))
        color = [{"role": "assistant", "content": "Какой у тебя любимый цвет?"}]
        self.assertEqual(
            "Какой у тебя любимый мультик?",
            _polish_spoken("Какой у тебя любимый мультик?", color),
        )

    def test_other_catchphrase_is_not_stripped_after_a_laugh(self) -> None:
        messages = [{"role": "assistant", "content": "Хо-хо-хо! Привет."}]
        text = _polish_spoken("Хрум! Какой снег?", messages)
        self.assertEqual("Хрум! Какой снег?", text)

    def test_repeated_look_opener_is_stripped(self) -> None:
        messages = [{"role": "assistant", "content": "Смотри-ка! Ты любишь снег?"}]
        text = _polish_spoken("Смотри-ка! А какой снег тебе нравится?", messages)
        self.assertEqual("А какой снег тебе нравится?", text)

    def test_question_from_call_memory_is_not_asked_again(self) -> None:
        messages = [
            {"role": "system", "content": "Правила.\nТы: Какой подарок тебе нужен?"},
            {"role": "user", "content": "Забыл."},
        ]
        text = _polish_spoken("А какой подарок тебе нужен?", messages)
        self.assertEqual("Слышу тебя.", text)

    def test_second_empty_repeat_uses_another_line(self) -> None:
        messages = [
            {"role": "assistant", "content": "Ты уже ждал меня?"},
            {"role": "user", "content": "Ага."},
            {"role": "assistant", "content": "Слышу тебя."},
            {"role": "user", "content": "Угу."},
        ]
        text = _polish_spoken("А что, ты уже ждал меня?", messages)
        self.assertEqual("Я рядом.", text)

    def test_reply_stays_two_sentences(self) -> None:
        self.assertEqual("Раз. Два.", _polish_spoken("Раз. Два. Три.", []))

    def test_repeated_statement_uses_the_childs_words(self) -> None:
        messages = [
            {"role": "assistant", "content": "Тогда давай познакомимся с твоей куклой!"},
            {"role": "user", "content": "Я в садик хожу и принцесс рисую."},
        ]
        text = _polish_spoken("Тогда давай познакомимся с твоей куклой!", messages)
        self.assertNotIn("куклой", text)
        self.assertIn("садик", text)

    def test_ded_moroz_leads_with_the_year_and_the_gift(self) -> None:
        ded = (_PERSONA / "system.txt").read_text(encoding="utf-8")
        self.assertIn("весь год", ded)
        self.assertIn("родителей", ded)
        self.assertIn("какой подарок", ded)
        self.assertIn("не повторяй предыдущую свою реплику", ded.lower())

    def test_personas_forbid_a_repeated_question_and_catchphrase(self) -> None:
        ded = (_PERSONA / "system.txt").read_text(encoding="utf-8")
        girl = (_PERSONA / "presets" / "snegurochka.txt").read_text(encoding="utf-8")
        snow = (_PERSONA / "presets" / "snegovik.txt").read_text(encoding="utf-8")
        for text in (ded, girl, snow):
            self.assertIn("другими словами", text)
            self.assertIn("предыдущая твоя реплика", text)
            self.assertIn("короткая или неясная", text)
        self.assertIn("Хо-хо-хо", ded)
        self.assertIn("смотри-ка", girl)
        self.assertIn("хрум", snow)
        self.assertIn("Без «хо-хо-хо»", girl)
        self.assertIn("Без «хо-хо-хо»", snow)


if __name__ == "__main__":
    unittest.main()
