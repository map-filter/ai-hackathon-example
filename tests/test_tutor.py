import json

from app.leak import leaks_answer
from app.tutor import (TutorAnswer, clean_text, finalize, lang_ok, parse_answer,
                       RuleBackend, template_parts)

RU = {"id": 1, "subject": "math", "language": "ru", "task": "Найдите f'(2), если f(x)=(5x-1)^2.",
      "correct_answer": "90", "student_answer": "18"}
KK = {"id": 2, "subject": "math", "language": "kk", "task": "f(x) = (5x + 4)^5 болса, f'(1) табыңыз.",
      "correct_answer": "164025", "student_answer": "1000"}


def check_full(ans, row):
    assert ans.diagnosis and ans.check_question
    assert 2 <= len(ans.hint_steps) <= 4
    assert all(ans.hint_steps)
    assert lang_ok(ans.text(), row["language"])


def test_leak_removed_and_replaced():
    raw = json.dumps({"diagnosis": "Ты не умножил на 2, получится 90.",
                      "hint_steps": ["Найди производную", "Итого 90"],
                      "check_question": "Верно ли, что ответ 90?"}, ensure_ascii=False)
    ans = finalize(parse_answer(raw), RU)
    check_full(ans, RU)
    assert not leaks_answer(ans.text(), RU["correct_answer"], RU["task"])


def test_broken_or_empty_gives_template_in_language():
    for raw in ("", "не json", "{\"diagnosis\": ", "{}", "[1,2]"):
        for row in (RU, KK):
            check_full(finalize(parse_answer(raw), row), row)
    check_full(finalize(None, KK), KK)


def test_truncate_to_four_steps():
    raw = json.dumps({"diagnosis": "Ошибка в производной.",
                      "hint_steps": [f"Шаг номер {i}" for i in range(8)],
                      "check_question": "Что получится?"}, ensure_ascii=False)
    ans = finalize(parse_answer(raw), RU)
    assert len(ans.hint_steps) == 4


def test_wrong_language_replaced():
    raw = json.dumps({"diagnosis": "Ты ошибся в вычислении производной.",
                      "hint_steps": ["Перечитай условие", "Найди производную"],
                      "check_question": "Что такое производная?"}, ensure_ascii=False)
    ans = finalize(parse_answer(raw), KK)
    check_full(ans, KK)
    assert "Ты ошибся" not in ans.text()
    # казахский текст в русской записи
    raw = json.dumps({"diagnosis": "Жауабың қате болды.", "hint_steps": ["Шартты оқы", "Қайта есепте"],
                      "check_question": "Қай қадамда қателестің?"}, ensure_ascii=False)
    check_full(finalize(parse_answer(raw), RU), RU)


def test_clean_markdown():
    assert clean_text("**Шаг 1:** найди `f'(x)`") == "найди f'(x)"
    assert clean_text('"Проверь ответ"') == "Проверь ответ"
    assert clean_text("- 2. Проверь") == "2. Проверь" or clean_text("- Проверь") == "Проверь"


def test_right_and_wrong_templates_differ():
    right = dict(RU, student_answer="90")
    assert template_parts(right)["diagnosis"] != template_parts(RU)["diagnosis"]
    ans = finalize(TutorAnswer("Ответ неверный, ошибка.", ["a b c d e f g", "h i j k l"], "Вопрос?"), right)
    assert "неверн" not in ans.diagnosis.lower()


def test_rule_backend_valid():
    for row in (RU, KK):
        check_full(finalize(parse_answer(RuleBackend().generate(row, [])), row), row)


def test_repeated_steps_dropped():
    raw = json.dumps({"diagnosis": "Ошибка в производной.", "hint_steps": ["Найди f", "Найди f", "найди f."],
                      "check_question": "Что получится?"}, ensure_ascii=False)
    ans = finalize(parse_answer(raw), RU)
    check_full(ans, RU)
    assert ans.hint_steps.count("Найди f") == 1
