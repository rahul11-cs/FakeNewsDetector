"""Text preprocessing and dataset loading utilities for fake-news-detector."""

from __future__ import annotations

import gc
import ipaddress
import re
import socket
from pathlib import Path
from urllib.parse import urljoin, urlparse

import nltk
import pandas as pd
import trafilatura
from bs4 import BeautifulSoup
from curl_cffi import requests as curl_requests
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure required NLTK resources are available at runtime.
_NLTK_RESOURCES = [
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora if not already installed."""
    for resource_path, download_name in _NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(download_name, quiet=True)


ensure_nltk_resources()

_STOP_WORDS: set[str] = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()

# Precompiled regex patterns for cleaning and leakage removal.
_REUTERS_DATELINE_RE = re.compile(
    r"^\s*[A-Z][A-Za-z\s,./()\-]{0,70}\(\s*Reuters\s*\)\s*[-—–:]?\s*"
)
_GENERIC_DATELINE_RE = re.compile(
    r"^\s*[A-Z]{2,}(?:[\s,/]+[A-Z]{2,})*(?:,\s*[A-Za-z]+\.?\s*\d{0,2})?\s*[-—–:]\s+"
)
_REUTERS_ANYWHERE_RE = re.compile(r"\(?\s*\breuters\b\s*\)?", flags=re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")

_MAX_RESPONSE_BYTES = 5 * 1024 * 1024
_MAX_REDIRECTS = 3


class BlockedAccessError(Exception):
    """Raised when a remote website returns HTTP 401 or 403 blocking automated access."""


def _validate_public_url(url: str) -> str:
    """Validate http/https URL and verify all resolved IPs are public global addresses."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Only http:// and https:// URLs are supported.")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Invalid URL: missing hostname.")
    if hostname.lower() in {"localhost", "localhost.localdomain"}:
        raise ValueError("Local or private network URLs are not allowed.")

    try:
        addr_info = socket.getaddrinfo(
            hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
        )
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname '{hostname}'.") from exc

    if not addr_info:
        raise ValueError(f"No network addresses resolved for '{hostname}'.")

    for _, _, _, _, sockaddr in addr_info:
        ip_str = sockaddr[0].split("%")[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if not ip_obj.is_global:
            raise ValueError(
                "Private, loopback, or link-local network URLs are not allowed."
            )

    return parsed.geturl()


def _extract_with_beautifulsoup(raw_html: str) -> tuple[str, str]:
    """Extract headline and clean paragraph text using BeautifulSoup."""
    soup = BeautifulSoup(raw_html, "html.parser")

    headline = ""
    h1 = soup.find("h1")
    if h1 and h1.get_text(strip=True):
        headline = " ".join(h1.get_text(" ", strip=True).split())
    else:
        og_title = soup.find("meta", attrs={"property": "og:title"})
        if og_title and og_title.get("content"):
            headline = " ".join(str(og_title["content"]).split())
        elif soup.title and soup.title.get_text(strip=True):
            headline = " ".join(soup.title.get_text(" ", strip=True).split())

    for tag in soup(["script", "style", "noscript", "nav", "footer", "aside"]):
        tag.decompose()

    article_el = soup.find("article")
    target = article_el if article_el else soup
    paragraphs = []
    for p in target.find_all("p"):
        text = " ".join(p.get_text(" ", strip=True).split())
        if len(text.split()) >= 5:
            paragraphs.append(text)

    if not paragraphs and article_el:
        for p in soup.find_all("p"):
            text = " ".join(p.get_text(" ", strip=True).split())
            if len(text.split()) >= 5:
                paragraphs.append(text)

    return headline, "\n\n".join(paragraphs).strip()


def fetch_article_from_url(url: str, timeout: int = 10) -> dict[str, str]:
    """Fetch a public news URL with Chrome TLS impersonation and extract article text."""
    current_url = _validate_public_url(url)

    response = None
    for _ in range(_MAX_REDIRECTS + 1):
        parsed = urlparse(current_url)
        headers = {
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;"
                "q=0.9,image/avif,image/webp,*/*;q=0.8"
            ),
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": f"{parsed.scheme}://{parsed.netloc}/",
            "Upgrade-Insecure-Requests": "1",
        }
        resp = curl_requests.get(
            current_url,
            impersonate="chrome",
            headers=headers,
            timeout=timeout,
            allow_redirects=False,
            stream=True,
        )
        if resp.status_code in {401, 403}:
            resp.close()
            raise BlockedAccessError(
                f"HTTP {resp.status_code}: This website blocks automated access."
            )
        if resp.status_code in {301, 302, 303, 307, 308}:
            location = resp.headers.get("Location", "")
            resp.close()
            if not location:
                raise ValueError("Redirect response missing Location header.")
            next_url = urljoin(current_url, location)
            current_url = _validate_public_url(next_url)
            continue
        response = resp
        break

    if response is None:
        raise ValueError("Too many redirects while fetching the URL.")

    try:
        if response.status_code in {401, 403}:
            raise BlockedAccessError(
                f"HTTP {response.status_code}: This website blocks automated access."
            )
        response.raise_for_status()

        content_type = (response.headers.get("Content-Type") or "").lower()
        if content_type and not any(
            allowed in content_type
            for allowed in ("text/html", "application/xhtml+xml", "text/plain")
        ):
            raise ValueError(f"Unsupported content type: {content_type}")

        chunks: list[bytes] = []
        total_bytes = 0
        for chunk in response.iter_content(chunk_size=16384):
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > _MAX_RESPONSE_BYTES:
                break
            chunks.append(chunk)

        encoding = response.encoding or "utf-8"
        raw_html = b"".join(chunks).decode(encoding, errors="replace")
    except curl_requests.RequestsError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in {401, 403}:
            raise BlockedAccessError(
                f"HTTP {status}: This website blocks automated access."
            ) from exc
        raise ValueError(str(exc)) from exc
    finally:
        response.close()

    if "text/plain" in content_type:
        body = " ".join(raw_html.split())
        if not body:
            raise ValueError("The URL returned empty text content.")
        return {"url": current_url, "title": "", "text": body}

    # Primary extractor: trafilatura; fallback: BeautifulSoup <p> extraction.
    extracted_body = (
        trafilatura.extract(
            raw_html,
            url=current_url,
            include_comments=False,
            include_tables=False,
        )
        or ""
    ).strip()
    headline, bs_body = _extract_with_beautifulsoup(raw_html)

    body = extracted_body if len(extracted_body.split()) >= 20 else (bs_body or extracted_body)
    if headline and headline.lower() not in body[: len(headline) + 40].lower():
        combined = f"{headline}\n\n{body}".strip() if body else headline
    else:
        combined = body or headline

    if not combined:
        raise ValueError(
            "Could not extract readable article text from this URL "
            "(the page may require JavaScript or block automated access)."
        )

    return {"url": current_url, "title": headline, "text": combined}


def clean_text(text: str) -> str:
    """Clean news text and strip source/location giveaways to avoid data leakage."""
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. Remove leading location datelines and URLs before lowercasing/source stripping.
    cleaned = _REUTERS_DATELINE_RE.sub(" ", text)
    cleaned = _GENERIC_DATELINE_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _REUTERS_ANYWHERE_RE.sub(" ", cleaned).lower()

    # 3. Remove punctuation, numbers, and extra symbols.
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)

    # 4. Tokenize, drop stopwords/short tokens, and lemmatize.
    tokens = [
        _LEMMATIZER.lemmatize(tok)
        for tok in cleaned.split()
        if len(tok) > 1 and tok not in _STOP_WORDS
    ]
    return " ".join(tokens)


def load_and_prepare_dataset(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load Fake.csv (label=1) and True.csv (label=0), deduplicate, and clean."""
    base = Path(data_dir)
    fake_path = base / "Fake.csv"
    true_path = base / "True.csv"

    if not fake_path.exists() or not true_path.exists():
        raise FileNotFoundError(
            f"Dataset files not found in '{base.resolve()}'. "
            "Place Kaggle's 'Fake.csv' and 'True.csv' inside the data/ directory."
        )

    cols = lambda c: c in {"title", "text"}
    fake_df = pd.read_csv(fake_path, usecols=cols)
    true_df = pd.read_csv(true_path, usecols=cols)

    fake_df["label"] = 1
    true_df["label"] = 0

    df = pd.concat([fake_df, true_df], ignore_index=True)
    del fake_df, true_df
    gc.collect()

    # Combine title and body text cleanly, then drop raw columns to save memory.
    title = df["title"].fillna("") if "title" in df.columns else ""
    body = df["text"].fillna("") if "text" in df.columns else ""
    df["raw_text"] = (title + " " + body).str.strip()
    df = df[["raw_text", "label"]]

    # Drop empty and duplicate raw articles to prevent train/test leakage.
    df = df[df["raw_text"] != ""].drop_duplicates(subset=["raw_text"]).copy()

    # Apply NLP cleaning and drop raw_text immediately to keep RAM low.
    df["clean_text"] = df["raw_text"].apply(clean_text)
    df = df.drop(columns=["raw_text"])
    gc.collect()

    df = df[df["clean_text"] != ""].drop_duplicates(subset=["clean_text"]).copy()
    df["label"] = df["label"].astype("int8")

    return df[["clean_text", "label"]].reset_index(drop=True)
