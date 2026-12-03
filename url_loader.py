"""
Fetch a document from a web link and turn it into plain text for summarization.

Handles SEC EDGAR links, including the Inline XBRL viewer format, e.g.
  https://www.sec.gov/ix?doc=/Archives/edgar/data/0000051143/000005114326000095/ibm-20260930.htm
which is a JavaScript viewer. The real filing is at the path after "doc=", so the link
is rewritten to https://www.sec.gov/Archives/... before downloading.

Can also pull out a single section (MD&A, Risk Factors, Business) so a long 10-K/10-Q
is cut down to the part an analyst actually wants summarized.
"""

import re
from typing import Dict, Any, Optional
from urllib.parse import unquote, urlparse

# The SEC blocks requests without a descriptive User-Agent that includes contact info.
# https://www.sec.gov/os/accessing-edgar-data  -> replace with your team's real email.
SEC_USER_AGENT = "BAIM660 Student Project (Western New England University) your.email@wne.edu"

MAX_WORDS = 6000   # cap on text passed to the summarizer (keeps CPU latency reasonable)

SECTION_PATTERNS = {
    # 10-K uses Item 7 for MD&A; 10-Q uses Item 2
    "Management's Discussion and Analysis (MD&A)":
        r"item\s*[27]\s*[.:\-–—]?\s*management[’'`]?s\s+discussion\s+and\s+analysis",
    "Risk Factors":
        r"item\s*1a\s*[.:\-–—]?\s*risk\s+factors",
    "Business Overview":
        r"item\s*1\s*[.:\-–—]?\s*business\b",
}
SECTION_CHOICES = list(SECTION_PATTERNS.keys()) + ["Full document"]
_NEXT_ITEM = re.compile(r"\n\s*item\s*\d+[a-z]?\s*[.:\-–—]", re.I)


def normalize_url(url: str) -> str:
    """Convert an SEC Inline XBRL viewer link into a direct link to the filing."""
    url = url.strip()
    if "sec.gov/ix" in url:
        match = re.search(r"[?&]doc=([^&#]+)", url)
        if match:
            path = unquote(match.group(1))
            url = "https://www.sec.gov" + path if path.startswith("/") else path
    return url


def html_to_text(raw_html: str) -> str:
    """Strip HTML/iXBRL markup and hidden XBRL data, keeping readable line breaks."""
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(raw_html, "lxml")
        for tag in soup(["script", "style", "head", "ix:header"]):
            tag.decompose()
        for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
            tag.decompose()
        text = soup.get_text("\n")
    except Exception:
        text = re.sub(r"(?is)<(script|style|head).*?</\1>", " ", raw_html)
        text = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d)>", "\n", text)
        text = re.sub(r"<[^>]+>", " ", text)
        import html
        text = html.unescape(text)

    text = text.replace("\xa0", " ")
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line or re.fullmatch(r"\d{1,3}|table of contents", line, re.I):
            continue          # drop page numbers and repeated TOC links
        lines.append(line)
    # Re-join lines that were broken mid-sentence by HTML layout
    joined = "\n".join(lines)
    joined = re.sub(r"(?<![.!?:])\n(?=[a-z(\$\d])", " ", joined)
    return joined


def extract_section(text: str, section: str) -> Optional[str]:
    """
    Return the requested section. A filing mentions each heading several times
    (table of contents, cross-references), so the longest match is taken as the real one.
    """
    pattern = SECTION_PATTERNS.get(section)
    if not pattern:
        return None
    best = ""
    for m in re.finditer(pattern, text, re.I):
        rest = text[m.start() + 60:]
        nxt = _NEXT_ITEM.search(rest)
        candidate = text[m.start(): m.start() + 60 + (nxt.start() if nxt else len(rest))]
        if len(candidate) > len(best):
            best = candidate
    return best if len(best.split()) > 150 else None


def fetch_url_text(url: str, section: str = "Full document") -> Dict[str, Any]:
    """
    Download a page and return:
      success, text, source_url, section, section_found, words, truncated, message
    """
    out = {"success": False, "text": "", "source_url": url, "section": section,
           "section_found": False, "words": 0, "truncated": False, "message": ""}

    if not url or not url.strip():
        out["message"] = "Please enter a web address."
        return out
    url = normalize_url(url)
    out["source_url"] = url
    if urlparse(url).scheme not in ("http", "https"):
        out["message"] = "The link must start with http:// or https://"
        return out

    headers = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
    try:
        import requests
        resp = requests.get(url, headers=headers, timeout=20)
    except Exception as e:
        out["message"] = f"Could not reach the page: {e}"
        return out
    if resp.status_code != 200:
        out["message"] = f"The site returned HTTP {resp.status_code}."
        if resp.status_code == 403 and "sec.gov" in url:
            out["message"] += " The SEC requires a User-Agent with contact info (see SEC_USER_AGENT in url_loader.py)."
        return out

    content_type = resp.headers.get("Content-Type", "")
    if "pdf" in content_type.lower():
        out["message"] = "PDF links are not supported yet. Use the HTML version of the filing."
        return out

    text = html_to_text(resp.text) if "html" in content_type.lower() or "<html" in resp.text[:2000].lower() else resp.text

    if section != "Full document":
        sec_text = extract_section(text, section)
        if sec_text:
            text, out["section_found"] = sec_text, True
        else:
            out["message"] = f"Couldn't find the '{section}' section, so the full document was loaded instead. "

    words = text.split()
    if len(words) > MAX_WORDS:
        text = " ".join(words[:MAX_WORDS])
        out["truncated"] = True
    out.update({"success": True, "text": text, "words": min(len(words), MAX_WORDS)})
    out["message"] += f"Loaded {out['words']:,} words" + (f" (first {MAX_WORDS:,} of {len(words):,})" if out["truncated"] else "") + "."
    return out
