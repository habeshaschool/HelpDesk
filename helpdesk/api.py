"""FastAPI surface — one chat endpoint + health + FAQ listing."""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from . import agent, llm
from .knowledge import FaqStore

app = FastAPI(title="HelpDesk", version="0.1.0")
store = FaqStore()


class ChatIn(BaseModel):
    message: str
    session: str | None = None  # reserved: session memory lands later


@app.post("/api/chat")
def chat(body: ChatIn):
    return agent.answer(body.message, store)


@app.get("/api/faqs")
def faqs():
    return [{"id": f.id, "category": f.category,
             "q_am": f.q_am, "q_en": f.q_en} for f in store.faqs]


@app.get("/health")
def health():
    return {"ok": llm.up(), "faqs": len(store.faqs)}
