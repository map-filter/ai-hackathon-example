"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Это КАРКАС с базовой моделью без дообучения. Дообучение, сборку GGUF, промпт и постобработку
команды делают сами в рамках правил ТЗ.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def load_fewshot(path: Path | None = None, k: int = 1) -> list[dict]:
    """Берёт k примеров с эталонными ответами из открытого CSV для few-shot (неверные ответы ученика)."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct", "false") == "false":
                rows.append(row)
    # по одному примеру на язык, чтобы модель видела оба
    picked, seen = [], set()
    for row in rows:
        if row["language"] not in seen:
            picked.append(row)
            seen.add(row["language"])
        if len(picked) >= k:
            break
    return picked


def user_message(row: dict, strong_lang: bool = False) -> str:
    verdict = "верный" if is_same_answer(row["student_answer"], row["correct_answer"]) else "неверный"
    lang = "ТОЛЬКО ҚАЗАҚША (kk)" if row["language"] == "kk" else "ТОЛЬКО ПО-РУССКИ (ru)"
    msg = (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']} ({verdict})"
    )
    if strong_lang:
        msg += f"\nВАЖНО: пиши {lang}, без других языков."
    return msg


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": [s.strip() for s in row["ref_hints"].split(" | ") if s.strip()][:4],
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict], strong_lang: bool = False) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row, strong_lang)})
    return messages


# ---------------------------------------------------------------- разбор ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Страховка: выкидываем подсказки, где модель всё-таки назвала ответ."""
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return ans
    correct, task = row["correct_answer"], row["task"]
    hints = [h for h in ans.hint_steps if not leaks_answer(h, correct, task)]
    diagnosis = ans.diagnosis if not leaks_answer(ans.diagnosis, correct, task) else ""
    check = ans.check_question if not leaks_answer(ans.check_question, correct, task) else ""
    return TutorAnswer(diagnosis, hints, check)


# ---------------------------------------------------------------- очистка, язык, шаблоны

KAZAKH_LETTERS = set("әғқңөұүһі")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)]|(?:шаг|қадам|step)\s*\d+\s*[:.)-])\s*", re.I)


def clean_text(text: str) -> str:
    """Убирает markdown, маркеры списка и обрамляющие кавычки."""
    t = re.sub(r"\s+", " ", str(text)).strip()
    t = t.replace("**", "").replace("__", "").replace("`", "").lstrip("#").strip()
    t = _BULLET_RE.sub("", t)
    for l, r in (('"', '"'), ("'", "'"), ("«", "»"), ("“", "”")):
        if len(t) > 1 and t[0] == l and t[-1] == r and l not in t[1:-1]:
            t = t[1:-1].strip()
    return t


def kk_ratio(text: str) -> float:
    letters = [c for c in text.lower() if "а" <= c <= "я" or c in KAZAKH_LETTERS or c == "ё"]
    if not letters:
        return 0.0
    return sum(c in KAZAKH_LETTERS for c in letters) / len(letters)


def _cyr_count(text: str) -> int:
    return sum(("а" <= c <= "я") or c in KAZAKH_LETTERS or c == "ё" for c in text.lower())


def lang_ok(text: str, language: str) -> bool:
    """Дешёвая эвристика языка: в казахском тексте есть әғқңөұүһі, в русском их нет.

    Короткие куски почти без кириллицы (формулы) подходят любому языку.
    """
    has_kk = any(c in KAZAKH_LETTERS for c in text.lower())
    if language != "kk":
        return not has_kk
    if _cyr_count(text) < 10:
        return True
    return has_kk and kk_ratio(text) >= 0.03


_NEGATIVE = ("неверн", "неправильн", "ошибк", "дұрыс емес", "қате", "жаңылыс")


TEMPLATES = {
    "ru": {
        "right": {
            "diagnosis": ["Верно: ответ совпадает с правильным, ты верно выполнил решение.",
                          "Верно, ответ правильный: ты правильно применил нужный способ и довёл счёт до конца."],
            "steps": ["Проговори, какое правило или формулу ты применил.",
                      "Проверь, что единицы измерения и округление соответствуют условию."],
            "check": ["Сработает ли такой же способ, если изменить числа в условии?"],
        },
        "wrong": {
            "diagnosis": ["Ответ неверный: ошибка где-то в ходе решения, скорее всего в применении формулы или в счёте.",
                          "Ответ не совпадает с правильным: в одном из шагов допущена ошибка."],
            "steps": ["Перечитай условие и выпиши, что дано и что нужно найти.",
                      "Запиши нужную формулу или правило для этой темы.",
                      "Подставь данные по одному и проверь каждое действие отдельно.",
                      "Сверь единицы измерения и округление с требованием задачи."],
            "check": ["На каком именно шаге у тебя могла появиться ошибка?"],
        },
    },
    "kk": {
        "right": {
            "diagnosis": ["Дұрыс: жауабың дұрыс, шешуді дұрыс орындадың.",
                          "Дұрыс жауап: қажетті тәсілді дұрыс қолданып, есепті соңына дейін жеткіздің."],
            "steps": ["Қандай ереже немесе формула қолданғаныңды айтып шық.",
                      "Өлшем бірліктері мен дөңгелектеу шартқа сәйкес екенін тексер."],
            "check": ["Шарттағы сандарды өзгертсек, осы тәсіл жұмыс істей ме?"],
        },
        "wrong": {
            "diagnosis": ["Жауабың дұрыс емес: шешу барысында қате бар, көбіне формуланы қолдануда немесе есептеуде.",
                          "Жауап дұрыс жауапқа сәйкес келмейді: қадамдардың бірінде қате жіберілген."],
            "steps": ["Шартты қайта оқып, не берілгенін және нені табу керегін жаз.",
                      "Осы тақырыпқа қажетті формуланы немесе ережені жаз.",
                      "Мәндерді бір-бірлеп қойып, әр әрекетті жеке тексер.",
                      "Өлшем бірліктері мен дөңгелектеуді есеп талабымен салыстыр."],
            "check": ["Қатені дәл қай қадамда жіберуің мүмкін?"],
        },
    },
}


def template_parts(row: dict) -> dict:
    lang = "kk" if row["language"] == "kk" else "ru"
    kind = "right" if is_same_answer(row["student_answer"], row["correct_answer"]) else "wrong"
    return TEMPLATES[lang][kind]


def finalize(ans: TutorAnswer | None, row: dict) -> TutorAnswer:
    """Чистит, убирает утечки и чужой язык, дополняет шаблонами. Поля никогда не пустые."""
    tpl = template_parts(row)
    right = is_same_answer(row["student_answer"], row["correct_answer"])
    if ans is None:
        ans = TutorAnswer("", [], "")
    ans = TutorAnswer(clean_text(ans.diagnosis), [clean_text(h) for h in ans.hint_steps],
                      clean_text(ans.check_question))
    ans = remove_leaks(ans, row)
    lang = row["language"]
    hints, seen = [], set()
    for h in ans.hint_steps:  # повторы (зацикливание модели) выкидываем
        key = re.sub(r"\W+", " ", h.lower()).strip()
        if h and key not in seen and lang_ok(h, lang):
            seen.add(key)
            hints.append(h)
    diagnosis = ans.diagnosis if lang_ok(ans.diagnosis, lang) else ""
    check = ans.check_question if lang_ok(ans.check_question, lang) else ""
    if check and (check.rstrip("?").lower() in (diagnosis.lower(), *[h.lower().rstrip(".") for h in hints])):
        check = ""
    if right and any(n in diagnosis.lower() for n in _NEGATIVE):
        diagnosis = ""
    hints = hints[:4]
    if not diagnosis:
        diagnosis = tpl["diagnosis"][0]
    for step in tpl["steps"]:
        if len(hints) >= 2:
            break
        hints.append(step)
    if not check:
        check = tpl["check"][0]
    return TutorAnswer(diagnosis, hints, check)


def answer_ok(ans: TutorAnswer | None, row: dict) -> bool:
    """Ответ модели годится без вставки шаблонов."""
    if ans is None:
        return False
    ans = remove_leaks(ans, row)
    return bool(ans.diagnosis and ans.check_question and len(ans.hint_steps) >= 2
                and all(lang_ok(t, row["language"]) for t in [ans.diagnosis, ans.check_question,
                                                              *ans.hint_steps]))


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict], strong_lang: bool = False) -> str:
        tpl = template_parts(row)
        ans = TutorAnswer(tpl["diagnosis"][0], tpl["steps"][:2], tpl["check"][0])
        return json.dumps(ans.to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict], strong_lang: bool = False) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot, strong_lang), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string", "maxLength": int(os.getenv("MAX_DIAG_CHARS", "200"))},
        "hint_steps": {"type": "array", "minItems": 2, "maxItems": int(os.getenv("MAX_STEPS", "4")),
                       "items": {"type": "string", "maxLength": int(os.getenv("MAX_STEP_CHARS", "140"))}},
        "check_question": {"type": "string", "maxLength": int(os.getenv("MAX_CHECK_CHARS", "140"))},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.requests = requests
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "200"))
        self.use_schema = os.getenv("USE_SCHEMA", "1") != "0"

    def generate(self, row: dict, fewshot: list[dict], strong_lang: bool = False,
                 timeout: float = 25.0) -> str:
        body = {
            "messages": build_messages(row, fewshot, strong_lang),
            "temperature": 0, "max_tokens": self.max_tokens,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.use_schema:
            # ответ по схеме: JSON всегда валиден, 2-4 шага
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "tutor", "schema": ANSWER_SCHEMA}}
        resp = self.requests.post(self.url, timeout=timeout, json=body)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}

# бюджет: на одну запись до 30 с (жёсткий лимит ТЗ); повтор только если первая попытка была быстрой
RETRY_MAX_FIRST_S = float(os.getenv("RETRY_MAX_FIRST_S", "9"))


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "1")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)

    def answer(self, row: dict) -> tuple[TutorAnswer, str]:
        """Возвращает (готовый непустой ответ, сырой текст модели)."""
        start = time.perf_counter()
        raw = self.backend.generate(row, self.fewshot)
        parsed = parse_answer(raw)
        retried = False
        if not self._lang_good(parsed, row) and time.perf_counter() - start < RETRY_MAX_FIRST_S:
            retried = True
            # один повтор с усиленным указанием языка
            try:
                raw2 = self.backend.generate(row, self.fewshot, strong_lang=True)
                parsed2 = parse_answer(raw2)
                if self._lang_good(parsed2, row):
                    parsed, raw = parsed2, raw2
            except Exception:  # noqa: BLE001 - повтор необязателен, остаёмся с первым
                pass
        final = finalize(parsed, row)
        if os.getenv("TUTOR_LOG"):
            print(f"tutor id={row.get('id')} lang={row['language']} retried={retried} "
                  f"model_ok={answer_ok(parsed, row)} t={time.perf_counter() - start:.1f}",
                  file=sys.stderr, flush=True)
        return final, raw

    @staticmethod
    def _lang_good(parsed: TutorAnswer | None, row: dict) -> bool:
        return parsed is not None and lang_ok(parsed.text(), row["language"])
