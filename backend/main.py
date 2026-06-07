import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel

from generation import generate
from retrieval import load_index, retrieve

load_dotenv()

INDEX_PATH = "data/index.faiss"
CHUNKS_PATH = "data/chunks.json"

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    _state["client"] = OpenAI(api_key=api_key)
    _state["index"], _state["chunks"] = load_index(INDEX_PATH, CHUNKS_PATH)
    yield
    _state.clear()


app = FastAPI(title="LexSearch", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str


@app.post("/ask")
async def ask(body: AskRequest):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="question cannot be empty")

    chunks = retrieve(
        query=body.question,
        index=_state["index"],
        chunks=_state["chunks"],
        client=_state["client"],
    )
    return generate(query=body.question, chunks=chunks, client=_state["client"])


@app.get("/health")
async def health():
    return {"status": "ok", "chunk_count": len(_state.get("chunks", []))}
