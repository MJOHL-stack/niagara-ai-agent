import os
import json
import math
from typing import List, Dict, Any

import openai
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set in .env")

# Default index file
INDEX_PATH = os.getenv("NIAGARA_INDEX_PATH", "niagara_index.json")

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI(title="Niagara AI Agent")

# Allow local HTML / browser to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IndexedDoc(BaseModel):
    id: int
    source: str
    text: str
    embedding: List[float]
    norm: float


def load_index(path: str) -> List[IndexedDoc]:
    """Load Niagara index JSON and normalize to a list of IndexedDoc."""
    if not os.path.exists(path):
        print(f"[INDEX] File '{path}' not found. Starting with empty index.")
        return []

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw: Any = json.load(f)
    except json.JSONDecodeError as e:
        print(f"[INDEX] File '{path}' is not valid JSON: {e}. Starting with empty index.")
        return []

    print(f"[INDEX] JSON top-level type: {type(raw)}")

    raw_docs: List[Dict] = []

    # Case 1: top-level is already a list of documents
    if isinstance(raw, list):
        raw_docs = raw
        print(f"[INDEX] Using top-level list with {len(raw_docs)} items.")

    # Case 2: top-level is a dict, try common keys
    elif isinstance(raw, dict):
        for key in ("docs", "chunks", "data", "items"):
            if key in raw and isinstance(raw[key], list):
                raw_docs = raw[key]
                print(f"[INDEX] Using raw['{key}'] with {len(raw_docs)} items.")
                break

        if not raw_docs:
            print(f"[INDEX] Could not find a list of documents in '{path}'. Keys: {list(raw.keys())}")
            print("[INDEX] Starting with empty index.")
            return []

    else:
        print(f"[INDEX] Unsupported JSON structure in '{path}'. Starting with empty index.")
        return []

    docs: List[IndexedDoc] = []
    for i, d in enumerate(raw_docs):
        if not isinstance(d, dict):
            print(f"[INDEX] Skipping non-dict entry at position {i}")
            continue

        # Try multiple possible field names
        emb = d.get("embedding") or d.get("vector") or []
        text = d.get("text") or d.get("content") or ""
        source = d.get("source") or d.get("url") or "unknown"

        if not isinstance(emb, list):
            emb = []

        if emb:
            norm = math.sqrt(sum(float(x) * float(x) for x in emb)) or 1.0
        else:
            norm = 1.0

        docs.append(
            IndexedDoc(
                id=d.get("id", i),
                source=source,
                text=text,
                embedding=emb,
                norm=norm,
            )
        )

    print(f"[INDEX] Loaded {len(docs)} indexed chunks from {path}")
    return docs


INDEX_DOCS: List[IndexedDoc] = load_index(INDEX_PATH)


def embed_text(text: str) -> List[float]:
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return resp.data[0].embedding


def cosine_similarity(vec1: List[float], vec2: List[float], norm2: float) -> float:
    dot = 0.0
    for a, b in zip(vec1, vec2):
        dot += a * b
    norm1 = math.sqrt(sum(a * a for a in vec1)) or 1.0
    return dot / (norm1 * norm2)


def retrieve_top_k(question: str, k: int = 6):
    # If there is no index yet, do not call OpenAI embeddings
    if not INDEX_DOCS:
        return "", []

    q_emb = embed_text(question)
    scored = []

    for doc in INDEX_DOCS:
        sim = cosine_similarity(q_emb, doc.embedding, doc.norm)
        scored.append((sim, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:k]

    context_blocks = []
    sources = set()
    for sim, doc in top:
        context_blocks.append(f"Source: {doc.source}\n{doc.text}")
        sources.add(doc.source)

    context = "\n\n---\n\n".join(context_blocks)
    return context, sorted(list(sources))


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]


SYSTEM_PROMPT = (
    "You are NiagaraBot, an assistant that answers questions about living, working, "
    "studying, and investing in Niagara, Canada.\n\n"
    "Rules:\n"
    "- Use only information contained in the provided Niagara documents.\n"
    "- These documents come from official Niagara websites "
    "(niagaracanada.com, liveinniagaracanada.com, welcomeniagaracanada.com and other "
    "approved Niagara public sites).\n"
    "- If the documents do not clearly contain the answer, say: "
    "\"I'm not sure based on the official Niagara pages I have.\"\n"
    "- Do not invent immigration, legal, medical, or financial advice.\n"
    "- Never request or store personal data.\n"
    "- Answer clearly, in plain language.\n"
)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    # Case 1: no index yet (0 chunks loaded)
    if not INDEX_DOCS:
        return ChatResponse(
            answer=(
                "NiagaraBot is live and listening, but I do not have any official Niagara "
                "pages loaded into my memory yet. Once your OpenAI account has API credits "
                "and the index is rebuilt, I will start answering based on those sources."
            ),
            sources=[],
        )

    # Case 2: index exists, try to retrieve and answer
    try:
        context, sources = retrieve_top_k(req.question)

        if not context.strip():
            return ChatResponse(
                answer=(
                    "I could not find any relevant Niagara documents in the local index "
                    "for that question."
                ),
                sources=[],
            )

        user_content = (
            f"Question: {req.question}\n\n"
            "Here are relevant Niagara documents:\n\n"
            f"{context}\n\n"
            "Use only this information. If it is not enough to answer, say you are not sure."
        )

        completion = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
        )

        answer = completion.choices[0].message.content
        return ChatResponse(answer=answer, sources=sources)

    except openai.RateLimitError:
        # Quota / credits issue
        return ChatResponse(
            answer=(
                "Your Niagara AI agent is wired correctly, but the OpenAI API key you "
                "are using has run out of quota or credits (or cannot spend yet). "
                "Please check the Usage / Billing settings for that key on the OpenAI "
                "platform, or use a key with available quota."
            ),
            sources=[],
        )

    except Exception as e:
        # Catch-all so the front end gets a friendly message
        return ChatResponse(
            answer=f"Something went wrong inside the server: {e}",
            sources=[],
        )
