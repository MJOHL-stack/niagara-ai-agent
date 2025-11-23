# backend/app.py
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DB_PATH = os.getenv("NIAGARA_DB_PATH", "./niagara_db")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set in environment or .env file.")

# LLM client
llm_client = OpenAI(api_key=OPENAI_API_KEY)

# Vector DB
chroma_client = chromadb.PersistentClient(path=DB_PATH)
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=OPENAI_API_KEY,
    model_name="text-embedding-3-small",
)

collection = chroma_client.get_or_create_collection(
    name="niagara_knowledge",
    embedding_function=openai_ef,
)

app = FastAPI(title="Niagara AI Agent")

# Allow your GitHub Pages domain later (e.g. https://yourname.github.io)
origins = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "*",  # for development; tighten later
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[str]

SYSTEM_PROMPT = """
You are NiagaraBot, an assistant that answers questions about living, working,
studying and investing in Niagara, Canada.

You must follow these rules:
- Use only information that appears in the provided Niagara documents, which
  come from official regional websites (niagaracanada.com, liveinniagaracanada.com,
  welcomeniagaracanada.com and other approved Niagara public sites).
- If the documents don't clearly contain the answer, say:
  "I'm not sure based on the official Niagara pages I have."
- Do not invent immigration, legal, medical or financial advice.
- Never request or store personal data.
- Answer clearly and concisely.
"""

def retrieve_context(question: str, k: int = 6):
    results = collection.query(query_texts=[question], n_results=k)
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    context_blocks = []
    sources = set()

    for doc, meta in zip(documents, metadatas):
        src = meta.get("source", "unknown")
        sources.add(src)
        context_blocks.append(f"Source: {src}\n{doc}")

    context = "\n\n---\n\n".join(context_blocks)
    return context, sorted(list(sources))


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    context, sources = retrieve_context(req.question)

    user_content = (
        f"Question: {req.question}\n\n"
        "Here are relevant Niagara documents:\n\n"
        f"{context}\n\n"
        "Use only this information. If it's not enough to answer, say you are not sure."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    completion = llm_client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=messages,
        temperature=0.2,
    )

    answer = completion.choices[0].message.content
    return ChatResponse(answer=answer, sources=sources)
