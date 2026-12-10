"""
Fetch a document from a web link and turn it into plain text for summarization.

Handles SEC EDGAR links, including the Inline XBRL viewer format, e.g.
  https://www.sec.gov/ix?doc=/Archives/edgar/data/0000051143/000005114326000095/ibm-20260930.htm
which is a JavaScript viewer. The real filing is at the path after "doc=", so the link
is rewritten to https://www.sec.gov/Archives/... before downloading.

Can also pull out a single section (MD&A, Risk Factors, Business) so a long 10-K/10-Q
is cut down to the part an analyst actually wants summarized.
"""

import ipaddress
import re
import socket
from typing import Dict, Any, Optional
from urllib.parse import unquote, urlparse, urljoin

# The SEC blocks requests without a descriptive User-Agent that includes contact info.
# https://www.sec.gov/os/accessing-edgar-data  -> replace with your team's real email.
SEC_USER_AGENT = "BAIM660 Student Project (Western New England University) your.email@wne.edu"

MAX_WORDS = 6000            # cap on text passed to the summarizer (keeps CPU latency reasonable)
MAX_DOWNLOAD_BYTES = 15_000_000   # refuse pages larger than 15 MB (protects server memory)
MAX_REDIRECTS = 3
ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain", "application/xml", "text/xml")


class UnsafeURLError(ValueError):
    """Raised when a link points somewhere the server must not fetch."""


def validate_public_url(url: str) -> None:
    """
    Block server-side request forgery (SSRF): only allow http/https on standard ports,
    and only hosts that resolve to public internet addresses. This stops the URL box
    from being used to reach localhost, private networks, or cloud metadata services
    such as 169.254.169.254.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise UnsafeURLError("The link must start with http:// or https://")
    if not parsed.hostname:
        raise UnsafeURLError("The link has no website address.")
    if parsed.username or parsed.password:
        raise UnsafeURLError("Links containing usernames or passwords are not allowed.")
    if parsed.port not in (None, 80, 443):
        raise UnsafeURLError("Only standard web ports (80 and 443) are allowed.")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror:
        raise UnsafeURLError("That website address could not be found.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not ip.is_global or ip.is_multicast:
            raise UnsafeURLError("Links to private, local, or internal network addresses are not allowed.")


def safe_get(url: str, headers: Dict[str, str], timeout: int = 20):
    """
    Fetch a URL with SSRF checks on every redirect hop, a timeout, and a size cap.
    Returns (final_url, status_code, content_type, text).
    """
    import requests
    for _ in range(MAX_REDIRECTS + 1):
        validate_public_url(url)
        resp = requests.get(url, headers=headers, timeout=timeout, stream=True, allow_redirects=False)
        if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location")
            resp.close()
            if not location:
                raise UnsafeURLError("The site sent a redirect without a destination.")
            url = urljoin(url, location)
            continue

        content_type = resp.headers.get("Content-Type", "").lower()
        declared = resp.headers.get("Content-Length")
        if declared and declared.isdigit() and int(declared) > MAX_DOWNLOAD_BYTES:
            resp.close()
            raise UnsafeURLError(f"The page is larger than {MAX_DOWNLOAD_BYTES // 1_000_000} MB.")

        chunks, total = [], 0
        for chunk in resp.iter_content(chunk_size=65536):
            total += len(chunk)
            if total > MAX_DOWNLOAD_BYTES:
                resp.close()
                raise UnsafeURLError(f"The page is larger than {MAX_DOWNLOAD_BYTES // 1_000_000} MB.")
            chunks.append(chunk)
        body = b"".join(chunks)
        encoding = resp.encoding or "utf-8"
        return url, resp.status_code, content_type, body.decode(encoding, errors="replace")
    raise UnsafeURLError("The link redirected too many times.")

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
    if len(url) > 2000:
        out["message"] = "That link is too long."
        return out
    url = normalize_url(url)
    out["source_url"] = url

    # Only send the SEC contact header to the SEC; other sites get a generic agent.
    host = (urlparse(url).hostname or "").lower()
    agent = SEC_USER_AGENT if host == "sec.gov" or host.endswith(".sec.gov") else "BAIM660-Summarizer/1.0"
    headers = {"User-Agent": agent, "Accept-Encoding": "gzip, deflate"}
    try:
        final_url, status, content_type, body = safe_get(url, headers)
    except UnsafeURLError as e:
        out["message"] = str(e)
        return out
    except Exception as e:
        out["message"] = f"Could not reach the page ({type(e).__name__})."
        return out
    out["source_url"] = final_url

    if status != 200:
        out["message"] = f"The site returned HTTP {status}."
        if status == 403 and "sec.gov" in host:
            out["message"] += " The SEC requires a User-Agent with contact info (see SEC_USER_AGENT in url_loader.py)."
        return out
    if "pdf" in content_type:
        out["message"] = "PDF links are not supported yet. Use the HTML version of the filing."
        return out
    if content_type and not content_type.startswith(ALLOWED_CONTENT_TYPES):
        out["message"] = f"This link is not a web page or text document ({content_type.split(';')[0]})."
        return out

    text = html_to_text(body) if "html" in content_type or "<html" in body[:2000].lower() else body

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
