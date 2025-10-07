from typing import Any, Dict

from fastapi import FastAPI
from pydantic import BaseModel

from .config import load_config
from .orchestrator import Orchestrator


class AnswerRequest(BaseModel):
    query: str


def create_app(config_path: str) -> FastAPI:
    cfg = load_config(config_path)
    orch = Orchestrator(cfg)
    orch.index_demo()

    app = FastAPI(title="Redact RAG Router")

    @app.post("/answer")
    async def answer(req: AnswerRequest) -> Dict[str, Any]:
        text, post = orch.answer(req.query)
        return {"answer": text, "posteriors": post}

    return app
