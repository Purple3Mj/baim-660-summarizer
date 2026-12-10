"""
Hugging Face & SEC-API.io dataset loader with local caching and offline fallback.
Supports:
  1. SEC Form 10-K Content Dataset (https://api.sec-api.io/datasets/form-10k-content.json)
  2. Public Hugging Face benchmarks (CNN/DailyMail, BillSum, EDGAR-WNT)
  3. Custom Form 10-K JSON / ZIP uploads and live SEC-API token queries
"""

import json
import random
import zipfile
import io
from typing import List, Dict, Any, Optional
import sample_data
import url_loader

SEC_API_DATASET_URL = "https://api.sec-api.io/datasets/form-10k-content.json"

# Upload safety limits (protect server memory from oversized files and "zip bombs")
MAX_UPLOAD_BYTES = 20_000_000          # 20 MB per uploaded file
MAX_ZIP_MEMBER_BYTES = 20_000_000      # 20 MB uncompressed per file inside a ZIP
MAX_ZIP_TOTAL_BYTES = 60_000_000       # 60 MB uncompressed across the ZIP
MAX_ZIP_RATIO = 100                    # reject files compressed more than 100:1
MAX_ARTICLE_CHARS = 200_000            # text kept per record
SEC_API_BULK_ZIP_URL = "https://api.sec-api.io/datasets/form-10k-content.zip"

def get_available_datasets() -> Dict[str, Dict[str, Any]]:
    """Return dictionary of available benchmark datasets and metadata."""
    return sample_data.HF_BENCHMARK_DATASETS

def load_benchmark_samples(dataset_key: str = "sec_form_10k", max_samples: int = 5) -> List[Dict[str, Any]]:
    """
    Load sample rows from the chosen benchmark dataset.
    Handles SEC Form 10-K, CNN/DailyMail, and BillSum.
    Falls back gracefully to high-quality pre-bundled benchmark rows.
    """
    if dataset_key not in sample_data.HF_BENCHMARK_DATASETS:
        dataset_key = "sec_form_10k"
    
    benchmark_meta = sample_data.HF_BENCHMARK_DATASETS[dataset_key]
    bundled_samples = benchmark_meta.get("samples", [])

    # Dynamic loading from Hugging Face if 'datasets' is available
    if dataset_key != "sec_form_10k":
        try:
            from datasets import load_dataset
            hf_id = benchmark_meta.get("hf_id", "cnn_dailymail")
            
            live_samples = []
            if "cnn_dailymail" in hf_id:
                ds = load_dataset("cnn_dailymail", "3.0.0", split="test", streaming=True)
                for i, row in enumerate(ds):
                    if i >= max_samples:
                        break
                    live_samples.append({
                        "id": f"hf_live_cnn_{i+1}",
                        "title": f"CNN/DailyMail Test Sample #{i+1}",
                        "article": row.get("article", ""),
                        "reference_summary": row.get("highlights", ""),
                        "source": "Hugging Face Live Stream (test split)"
                    })
            elif "billsum" in hf_id:
                ds = load_dataset("billsum", split="test", streaming=True)
                for i, row in enumerate(ds):
                    if i >= max_samples:
                        break
                    live_samples.append({
                        "id": f"hf_live_bill_{i+1}",
                        "title": row.get("title", f"US Bill Legislation #{i+1}"),
                        "article": row.get("text", ""),
                        "reference_summary": row.get("summary", ""),
                        "source": "Hugging Face Live Stream (billsum)"
                    })
            
            elif "FNS_Summarization" in hf_id:
                ds = load_dataset(hf_id, split="test", streaming=True)
                text_f = benchmark_meta.get("text_field", "Annual Reports")
                summ_f = benchmark_meta.get("summary_field", "Gold Summaries")
                for row in ds:
                    if len(live_samples) >= max_samples:
                        break
                    article = " ".join(str(row.get(text_f) or "").split())   # collapse extraction noise
                    summary = " ".join(str(row.get(summ_f) or "").split())
                    if len(article.split()) < 300 or len(summary.split()) < 30:
                        continue      # skip empty or broken rows
                    first_words = " ".join(article.split()[:12])
                    live_samples.append({
                        "id": f"hf_live_fns_{len(live_samples) + 1}",
                        "title": f"Annual report #{len(live_samples) + 1}: {first_words[:70]}...",
                        "article": article[:MAX_ARTICLE_CHARS],
                        "reference_summary": summary[:MAX_ARTICLE_CHARS],
                        "source": "Hugging Face Live Stream (ragha05/FNS_Summarization, test split)"
                    })

            if live_samples:
                return live_samples
        except Exception:
            pass

    # Datasets with no bundled rows (e.g. FNS) can't work offline: say so instead of crashing
    if not bundled_samples:
        return [{
            "id": f"{dataset_key}_unavailable",
            "title": "Dataset could not be loaded",
            "article": ("This dataset is loaded live from Hugging Face and could not be reached. "
                        "Check that the 'datasets' package is installed and the server has internet access."),
            "reference_summary": "",
            "has_reference": False,
            "unavailable": True,
            "source": f"Benchmark ({benchmark_meta['name']})"
        }]

    # Return curated benchmark samples with proper labeling
    curated_samples = []
    for s in bundled_samples:
        curated_samples.append({
            "id": s["id"],
            "title": s["title"],
            "article": s["article"],
            "reference_summary": s["reference_summary"],
            "source": f"Benchmark ({benchmark_meta['name']})"
        })
    return curated_samples

def fetch_sec_api_metadata(api_token: Optional[str] = None) -> Dict[str, Any]:
    """
    Query the SEC-API.io Form 10-K Content index endpoint:
    https://api.sec-api.io/datasets/form-10k-content.json
    The token is sent in the Authorization header, NOT in the URL, so it never
    appears in server logs, proxy logs, or error messages. If no token is passed,
    it is read from the SEC_API_TOKEN environment variable / Streamlit secret.
    """
    import os
    url = SEC_API_DATASET_URL
    token = (api_token or os.environ.get("SEC_API_TOKEN", "")).strip()
    headers = {"Authorization": token} if token else {}

    try:
        import requests
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            data = response.json()
            return {
                "success": True,
                "data": data,
                "message": f"Successfully retrieved SEC-API Form 10-K index ({len(data)} items found)."
            }
        else:
            return {
                "success": False,
                "data": None,
                "status_code": response.status_code,
                "message": f"SEC-API returned HTTP {response.status_code}."
            }
    except Exception as e:
        return {
            "success": False,
            "data": None,
            "message": f"Unable to reach SEC-API endpoint ({type(e).__name__})."
        }

def parse_uploaded_10k_file(uploaded_file) -> List[Dict[str, Any]]:
    """
    Parse an uploaded form-10k-content.json or form-10k-content.zip file.
    Extracts text sections (Item 1, Item 1A, Item 7) for immediate testing.
    """
    filings = []
    file_name = uploaded_file.name.lower()

    try:
        data = uploaded_file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError(f"File is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB.")

        # If user uploaded a ZIP archive
        if file_name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                members = [m for m in z.infolist() if not m.is_dir()][:10]  # first 10 files only
                total = 0
                for m in members:
                    # Zip-bomb checks use the sizes declared in the archive, before decompressing
                    if m.file_size > MAX_ZIP_MEMBER_BYTES:
                        raise ValueError(f"'{m.filename}' is too large once unzipped.")
                    if m.compress_size and m.file_size / m.compress_size > MAX_ZIP_RATIO:
                        raise ValueError(f"'{m.filename}' is compressed suspiciously tightly.")
                    total += m.file_size
                    if total > MAX_ZIP_TOTAL_BYTES:
                        raise ValueError("The ZIP is too large once unzipped.")
                for m in members:
                    fname = m.filename
                    if fname.endswith(".json"):
                        with z.open(m) as jf:
                            content = json.loads(jf.read(MAX_ZIP_MEMBER_BYTES + 1))
                            filings.extend(_extract_filings_from_json(content, fname))
                    elif fname.endswith(".txt") or fname.endswith(".htm") or fname.endswith(".html"):
                        with z.open(m) as tf:
                            raw_text = tf.read(MAX_ZIP_MEMBER_BYTES + 1).decode("utf-8", errors="ignore")
                            # Strip HTML / iXBRL markup so the summarizer sees plain text
                            clean_txt = url_loader.html_to_text(raw_text) if fname.endswith((".htm", ".html")) else raw_text
                            filings.append({
                                "id": f"uploaded_{fname}",
                                "title": f"10-K Filing: {fname}",
                                "article": clean_txt[:8000], # excerpt
                                "reference_summary": "",
                                "has_reference": False,
                                "source": f"Uploaded ZIP Archive ({fname})"
                            })
        # If user uploaded a JSON file
        elif file_name.endswith(".json"):
            content = json.loads(data)
            filings = _extract_filings_from_json(content, uploaded_file.name)
        # If user uploaded a plain text file
        elif file_name.endswith(".txt"):
            text = data.decode("utf-8", errors="ignore")[:MAX_ARTICLE_CHARS]
            filings.append({
                "id": "uploaded_custom_txt",
                "title": f"Custom Form 10-K Text ({uploaded_file.name})",
                "article": text,
                "reference_summary": "",
                "has_reference": False,
                "source": "Uploaded Text File"
            })
    except Exception as e:
        filings.append({
            "id": "upload_error",
            "title": "Error Parsing File",
            "article": f"Could not read the uploaded file: {str(e)[:200]}",
            "reference_summary": "",
            "has_reference": False,
            "source": "Parser Error"
        })

    return filings

def _extract_filings_from_json(data: Any, filename: str) -> List[Dict[str, Any]]:
    """Helper to normalize various SEC JSON formats into clean filing records."""
    records = []
    if isinstance(data, list):
        items = data[:10]
    elif isinstance(data, dict):
        if "filings" in data:
            items = data["filings"][:10]
        elif "data" in data:
            items = data["data"][:10]
        else:
            items = [data]
    else:
        items = []

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        ticker = item.get("ticker", item.get("symbol", "CORP"))
        company = item.get("companyName", item.get("company", f"Company {ticker}"))
        
        # Check standard 10-K item keys
        item7_text = item.get("item7", item.get("mda", item.get("Item 7", "")))
        item1a_text = item.get("item1a", item.get("riskFactors", item.get("Item 1A", "")))
        item1_text = item.get("item1", item.get("business", item.get("Item 1", "")))
        full_text = item.get("content", item.get("text", item.get("form10k", "")))

        target_text = item7_text or item1a_text or item1_text or full_text or json.dumps(item)[:4000]
        target_text = str(target_text)[:MAX_ARTICLE_CHARS]
        section_label = "Item 7 (MD&A)" if item7_text else ("Item 1A (Risks)" if item1a_text else "10-K Annual Filing")

        records.append({
            "id": f"sec_json_{idx+1}",
            "title": f"{str(company)[:80]} ({str(ticker)[:10]}) - Form 10-K [{section_label}]",
            "article": target_text,
            # Use a real summary only if the JSON provides one; never score against a placeholder
            "reference_summary": item.get("summary", item.get("reference_summary", "")),
            "has_reference": bool(item.get("summary") or item.get("reference_summary")),
            "source": f"SEC JSON Dataset ({filename})"
        })

    return records


def load_random_samples(dataset_key: str, n: int, seed: Optional[int] = None) -> Dict[str, Any]:
    """
    Draw N random rows for batch evaluation.
    Hugging Face datasets: streams a pool of max(3N, 30) test rows and samples from it.
    SEC 10-K: only the curated, pre-bundled filings are available, so N is capped.
    Returns {"samples": [...], "note": str}
    """
    pool_size = max(n * 3, 30)
    # FNS reports are huge, so stream a smaller pool for that dataset
    if dataset_key == "fns_annual_reports":
        pool_size = max(n * 2, 12)
    pool = load_benchmark_samples(dataset_key, max_samples=pool_size)
    if pool and pool[0].get("unavailable"):
        return {"samples": [], "note": pool[0]["article"]}
    rng = random.Random(seed)
    note = ""
    if n > len(pool):
        note = (f"Only {len(pool)} rows are available for this dataset "
                f"(the bundled offline set), so all of them were used.")
        n = len(pool)
    return {"samples": rng.sample(pool, n), "note": note}
