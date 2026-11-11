"""
Core Summarization Engine for BAIM 660 Text Summarization.
Integrates Hugging Face Transformers with PyTorch (supporting NVIDIA GTX 1650 CUDA / CPU)
and includes an intelligent rule-based fallback engine for resilient offline execution.
"""

import time
import re
from typing import Dict, Any, List, Optional, Tuple

# Global cached pipeline
_CACHED_PIPELINE = None
_CACHED_MODEL_NAME = None

def get_system_hardware_info() -> Dict[str, Any]:
    """Inspect PyTorch and CUDA hardware status."""
    info = {
        "torch_available": False,
        "cuda_available": False,
        "device_name": "CPU",
        "device_count": 0,
        "vram_gb": 0.0,
        "transformers_available": False
    }

    try:
        import torch
        info["torch_available"] = True
        info["cuda_available"] = torch.cuda.is_available()
        if info["cuda_available"]:
            info["device_name"] = torch.cuda.get_device_name(0)
            info["device_count"] = torch.cuda.device_count()
            vram_bytes = torch.cuda.get_device_properties(0).total_memory
            info["vram_gb"] = round(vram_bytes / (1024 ** 3), 2)
        else:
            info["device_name"] = "CPU"
    except ImportError:
        pass

    try:
        import transformers
        info["transformers_available"] = True
    except ImportError:
        pass

    return info

def get_model_pipeline(model_name: str = "sshleifer/distilbart-cnn-12-6"):
    """
    Load or retrieve cached Hugging Face summarization pipeline.
    Automatically assigns to CUDA GPU if available, else CPU.
    """
    global _CACHED_PIPELINE, _CACHED_MODEL_NAME

    if _CACHED_PIPELINE is not None and _CACHED_MODEL_NAME == model_name:
        return _CACHED_PIPELINE

    try:
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        # Use float16 on GPU if memory is constrained (e.g., 4GB GTX 1650)
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        pipe = pipeline(
            "summarization",
            model=model_name,
            device=device,
            torch_dtype=torch_dtype
        )
        _CACHED_PIPELINE = pipe
        _CACHED_MODEL_NAME = model_name
        return pipe
    except Exception as e:
        return None

def fallback_extractive_summarize(
    text: str,
    max_sentences: int = 3,
    style: str = "Executive Summary"
) -> str:
    """
    Intelligent frequency-based extractive summarization algorithm.
    Provides immediate zero-dependency summarization when neural weights are offline.
    """
    if not text or not text.strip():
        return ""

    # Split into sentences
    raw_sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 15]

    if not sentences:
        return text

    if len(sentences) <= max_sentences:
        chosen = sentences
    else:
        # Word frequency scoring
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        stop_words = {
            'the', 'and', 'for', 'that', 'this', 'with', 'from', 'have', 'were',
            'which', 'will', 'been', 'their', 'about', 'would', 'there', 'they'
        }
        word_freq = {}
        for w in words:
            if w not in stop_words:
                word_freq[w] = word_freq.get(w, 0) + 1

        # Score sentences
        sentence_scores = []
        for i, sent in enumerate(sentences):
            sent_words = re.findall(r'\b[a-zA-Z]{3,}\b', sent.lower())
            score = sum(word_freq.get(w, 0) for w in sent_words)
            # Favor lead sentences in business news
            if i == 0:
                score *= 1.4
            elif i == 1:
                score *= 1.2
            sentence_scores.append((score, i, sent))

        # Sort by score descending and take top max_sentences
        sentence_scores.sort(key=lambda x: x[0], reverse=True)
        top_sentences = sentence_scores[:max_sentences]
        # Restore chronological order
        top_sentences.sort(key=lambda x: x[1])
        chosen = [item[2] for item in top_sentences]

    # Format according to requested style
    if style == "Key Bullet Points":
        return "\n".join([f"• {sent}" for sent in chosen])
    elif style == "TL;DR / Quick Take":
        return f"TL;DR: {chosen[0]}" if chosen else ""
    else:
        return " ".join(chosen)

def format_summary_style(summary_text: str, style: str) -> str:
    """Post-process neural summary into requested style format."""
    summary_text = summary_text.strip()
    if not summary_text:
        return ""

    if style == "Key Bullet Points":
        sentences = re.split(r'(?<=[.!?])\s+', summary_text)
        valid_sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
        return "\n".join([f"• {s}" for s in valid_sentences])
    elif style == "TL;DR / Quick Take":
        if not summary_text.lower().startswith("tl;dr"):
            # Take first strong sentence
            first_sent = re.split(r'(?<=[.!?])\s+', summary_text)[0]
            return f"TL;DR: {first_sent}"
        return summary_text
    else:
        # Standard executive paragraph
        return summary_text

def summarize_text(
    text: str,
    model_name: str = "sshleifer/distilbart-cnn-12-6",
    min_length: int = 30,
    max_length: int = 130,
    style: str = "Executive Summary"
) -> Dict[str, Any]:
    """
    Summarize input business text using deep learning transformers or intelligent fallback.
    Returns generated summary, latency (seconds), and operational metadata.
    """
    start_time = time.time()
    
    if not text or not text.strip():
        return {
            "summary": "",
            "latency_sec": 0.0,
            "engine": "none",
            "model_name": model_name
        }

    input_word_count = len(text.split())
    # Adjust min/max length dynamically if input is short
    effective_max = min(max_length, max(30, int(input_word_count * 0.7)))
    effective_min = min(min_length, max(10, int(effective_max * 0.4)))

    pipe = get_model_pipeline(model_name)
    
    if pipe is not None:
        try:
            # Neural inference via Hugging Face Pipeline
            res = pipe(
                text,
                min_length=effective_min,
                max_length=effective_max,
                do_sample=False,
                truncation=True
            )
            raw_summary = res[0]["summary_text"]
            formatted_summary = format_summary_style(raw_summary, style)
            latency = round(time.time() - start_time, 2)
            return {
                "summary": formatted_summary,
                "latency_sec": latency,
                "engine": "Hugging Face Neural (Transformers)",
                "model_name": model_name
            }
        except Exception as e:
            # Fall back if GPU OOM or model execution error
            pass

    # Use intelligent extractive fallback
    max_sents = 2 if style == "TL;DR / Quick Take" else (4 if style == "Key Bullet Points" else 3)
    fallback_sum = fallback_extractive_summarize(text, max_sentences=max_sents, style=style)
    latency = round(time.time() - start_time, 3)

    return {
        "summary": fallback_sum,
        "latency_sec": latency,
        "engine": "Extractive TextRank Fallback (Zero-Dependency)",
        "model_name": model_name
    }
