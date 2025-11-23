import os
import time
import json
import urllib.parse
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set in .env")

INDEX_PATH = os.getenv("NIAGARA_INDEX_PATH", "niagara_index.json")

client = OpenAI(api_key=OPENAI_API_KEY)

# --------- CONFIG ---------
ALLOWED_DOMAINS = [
    "niagaracanada.com",
    "liveinniagaracanada.com",
    "welcomeniagaracanada.com",
]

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

MAX_PAGES = 100
REQUEST_TIMEOUT = 10

# --------- HELPERS ---------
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

    # Remove scripts and styles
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


def embed_text(text: str) -> list[float]:
    """Get an embedding vector from OpenAI."""
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return resp.data[0].embedding


def crawl_and_build_index():
    visited = set()
    to_visit = START_URLS.copy()
    documents = []
    doc_id = 0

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
        for ch in chunks:
            try:
                embedding = embed_text(ch)
            except Exception as e:
                print(f"  Skipping chunk due to embedding error: {e}")
                continue

            documents.append(
                {
                    "id": doc_id,
                    "source": url,
                    "text": ch,
                    "embedding": embedding,
                }
            )
            doc_id += 1

        print(f"  Added {len(chunks)} chunks from {url}")

        # Extract and enqueue links
        soup = BeautifulSoup(html, "html.parser")
        for a in soup.find_all("a", href=True):
            href = urllib.parse.urljoin(url, a["href"])
            if is_allowed_url(href) and href not in visited:
                to_visit.append(href)

        time.sleep(0.5)

    print(f"Total chunks indexed: {len(documents)}")

    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(documents, f)

    print(f"Index written to {INDEX_PATH}")


if __name__ == "__main__":
    crawl_and_build_index()
