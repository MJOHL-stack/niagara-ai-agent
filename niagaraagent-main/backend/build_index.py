# backend/build_index.py
import os
import time
import urllib.parse
import requests
from bs4 import BeautifulSoup
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DB_PATH = os.getenv("NIAGARA_DB_PATH", "./niagara_db")

# --------- CONFIG ---------
ALLOWED_DOMAINS = [
    "niagaracanada.com",
    "liveinniagaracanada.com",
    "welcomeniagaracanada.com",
]

# add any official sub-sites here later, e.g.:
# ALLOWED_DOMAINS += ["visitniagaracanada.com"]

PREFERRED_PATH_KEYWORDS = [
    "moving-to-niagara",
    "finding-a-job",
    "finding-a-home",
    "local-immigration-partnership",
    "why-niagara",
    "quick-facts",
    "communities",
    "immigration",
    "services",
]

BLOCKED_PATH_KEYWORDS = [
    "/blog",
    "/news",
    "/media",
    "/events",
    "/search",
    "/contact",
    "/privacy",
    "/terms",
    "/cookies",
    "/wp-json",
    "/feed",
    "/category",
]

START_URLS = [
    "https://niagaracanada.com/",
    "https://liveinniagaracanada.com/",
    "https://welcomeniagaracanada.com/",
]

MAX_PAGES = 200
REQUEST_TIMEOUT = 10

# --------- URL HELPERS ---------
def is_allowed_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False

    hostname = parsed.netloc.lower().replace("www.", "")
    allowed_hosts = [d.replace("www.", "") for d in ALLOWED_DOMAINS]
    if hostname not in allowed_hosts:
        return False

    path = parsed.path.lower()
    for bad in BLOCKED_PATH_KEYWORDS:
        if bad in path:
            return False

    return True


def score_url(url: str) -> int:
    """Boost pages with keywords so we crawl them earlier."""
    score = 0
    path = urllib.parse.urlparse(url).path.lower()
    for kw in PREFERRED_PATH_KEYWORDS:
        if kw in path:
            score += 5
    return score


def fetch_html(url: str) -> str | None:
    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT)
        if "text/html" not in resp.headers.get("Content-Type", ""):
            return None
        return resp.text
    except Exception:
        return None


def clean_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    # Strip scripts/styles/nav/footer
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    for cls in ["site-footer", "footer", "header", "site-header", "nav"]:
        for t in soup.select(f".{cls}"):
            t.decompose()

    text = soup.get_text(separator="\n")
    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    return "\n".join(lines)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i : i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks


# --------- VECTOR DB SETUP ---------
client = chromadb.PersistentClient(path=DB_PATH)

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=OPENAI_API_KEY,
    model_name="text-embedding-3-small",
)

collection = client.get_or_create_collection(
    name="niagara_knowledge",
    embedding_function=openai_ef,
)


def crawl_and_index():
    visited = set()
    to_visit = START_URLS.copy()

    while to_visit and len(visited) < MAX_PAGES:
        to_visit.sort(key=score_url, reverse=True)
        url = to_visit.pop(0)

        if url in visited or not is_allowed_url(url):
            continue
        visited.add(url)
        print(f"Crawling: {url}")

        html = fetch_html(url)
        if not html:
            continue

        text = clean_text(html)
        if len(text) < 300:
            continue

        chunks = chunk_text(text)
        ids = []
        docs = []
        metas = []

        for i, ch in enumerate(chunks):
            ids.append(f"{url}#chunk-{i}")
            docs.append(ch)
            metas.append({"source": url, "chunk_index": i})

        if docs:
            collection.upsert(ids=ids, documents=docs, metadatas=metas)
            print(f"  Indexed {len(docs)} chunks from {url}")

        # Extract and enqueue more links
        soup = BeautifulSoup(html, "html.parser")
        for a in soup.find_all("a", href=True):
            href = urllib.parse.urljoin(url, a["href"])
            if is_allowed_url(href) and href not in visited:
                to_visit.append(href)

        time.sleep(0.5)


if __name__ == "__main__":
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set in environment or .env file.")
    crawl_and_index()
    print("Index built.")
