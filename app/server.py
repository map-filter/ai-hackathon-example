"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI
from pydantic import BaseModel

from app.tutor import Tutor, finalize

app = FastAPI(title="AI Tutor")
tutor = Tutor()


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    row = req.model_dump()
    try:
        parsed, _ = tutor.answer(row)
    except Exception:  # noqa: BLE001 - модель недоступна/таймаут: отвечаем шаблоном, не пустотой
        parsed = finalize(None, row)
    return parsed.to_dict()
