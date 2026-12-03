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
            
            if live_samples:
                return live_samples
        except Exception:
            pass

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
    """
    url = SEC_API_DATASET_URL
    if api_token and api_token.strip():
        url = f"{url}?token={api_token.strip()}"

    try:
        import requests
        response = requests.get(url, timeout=10)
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
                "message": f"SEC-API returned HTTP {response.status_code}: {response.text[:200]}"
            }
    except Exception as e:
        return {
            "success": False,
            "data": None,
            "message": f"Unable to reach SEC-API endpoint: {str(e)}"
        }

def parse_uploaded_10k_file(uploaded_file) -> List[Dict[str, Any]]:
    """
    Parse an uploaded form-10k-content.json or form-10k-content.zip file.
    Extracts text sections (Item 1, Item 1A, Item 7) for immediate testing.
    """
    filings = []
    file_name = uploaded_file.name.lower()

    try:
        # If user uploaded a ZIP archive
        if file_name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(uploaded_file.read())) as z:
                # Find JSON or text files in zip
                for fname in z.namelist()[:10]: # limit to first 10 for safety
                    if fname.endswith(".json"):
                        with z.open(fname) as jf:
                            content = json.load(jf)
                            filings.extend(_extract_filings_from_json(content, fname))
                    elif fname.endswith(".txt") or fname.endswith(".htm") or fname.endswith(".html"):
                        with z.open(fname) as tf:
                            raw_text = tf.read().decode("utf-8", errors="ignore")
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
            content = json.load(uploaded_file)
            filings = _extract_filings_from_json(content, uploaded_file.name)
        # If user uploaded a plain text file
        elif file_name.endswith(".txt"):
            text = uploaded_file.read().decode("utf-8", errors="ignore")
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
            "article": f"Failed to parse uploaded filing: {str(e)}",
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
        ticker = item.get("ticker", item.get("symbol", "CORP"))
        company = item.get("companyName", item.get("company", f"Company {ticker}"))
        
        # Check standard 10-K item keys
        item7_text = item.get("item7", item.get("mda", item.get("Item 7", "")))
        item1a_text = item.get("item1a", item.get("riskFactors", item.get("Item 1A", "")))
        item1_text = item.get("item1", item.get("business", item.get("Item 1", "")))
        full_text = item.get("content", item.get("text", item.get("form10k", "")))

        target_text = item7_text or item1a_text or item1_text or full_text or json.dumps(item)[:4000]
        section_label = "Item 7 (MD&A)" if item7_text else ("Item 1A (Risks)" if item1a_text else "10-K Annual Filing")

        records.append({
            "id": f"sec_json_{idx+1}",
            "title": f"{company} ({ticker}) - Form 10-K [{section_label}]",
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
    pool = load_benchmark_samples(dataset_key, max_samples=pool_size)
    rng = random.Random(seed)
    note = ""
    if n > len(pool):
        note = (f"Only {len(pool)} rows are available for this dataset "
                f"(the bundled offline set), so all of them were used.")
        n = len(pool)
    return {"samples": rng.sample(pool, n), "note": note}
