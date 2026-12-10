"""
Core Summarization Engine for BAIM 660 Text Summarization.

Neural path:  Hugging Face seq2seq models (DistilBART, BART, T5) loaded directly with
              AutoTokenizer + AutoModelForSeq2SeqLM, so it works across transformers versions.
              Long documents are split into chunks that fit the model's input window,
              summarized one by one, then condensed into a final summary.
Fallback:     Extractive sentence ranking (word frequency + financial-figure weighting)
              that respects the requested target length.

Every result reports which engine actually ran and, if the neural model failed, why.
"""

import re
import time
from typing import Dict, Any, List, Optional, Tuple

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
LENGTH_PRESETS = {          # target summary length in words
    "Concise": 40,
    "Standard": 80,
    "Detailed": 130,
}
MAX_CHUNKS = 6              # cap on chunks per document to keep CPU latency reasonable
MAX_INPUT_WORDS = 20000     # hard cap on input size so one request can't tie up the server
TOKENS_PER_WORD = 1.35      # rough English word -> subword token ratio for BART/T5

_MODEL_CACHE: Dict[str, Tuple[Any, Any, str]] = {}
_LOAD_ERRORS: Dict[str, str] = {}

FINANCIAL_TERMS = {
    "revenue", "revenues", "margin", "margins", "income", "earnings", "profit", "loss",
    "cash", "flow", "growth", "guidance", "eps", "operating", "expense", "expenses",
    "capital", "expenditures", "debt", "liquidity", "risk", "risks", "segment",
    "increase", "increased", "decrease", "decreased", "decline", "declined", "billion",
    "million", "percent", "quarter", "fiscal", "dividend", "repurchase", "outlook",
}
STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "were", "which", "will",
    "been", "their", "about", "would", "there", "they", "our", "its", "are", "was", "has",
    "also", "such", "these", "other", "than", "into", "over", "may", "can", "could",
}


# ------------------------------------------------------------------------------
# Hardware / model loading
# ------------------------------------------------------------------------------
def get_system_hardware_info() -> Dict[str, Any]:
    """Report the hardware the app is ACTUALLY running on (no hard-coded values)."""
    info = {
        "torch_available": False,
        "cuda_available": False,
        "device_name": "CPU",
        "vram_gb": 0.0,
        "transformers_available": False,
        "transformers_version": None,
    }
    try:
        import torch
        info["torch_available"] = True
        info["cuda_available"] = torch.cuda.is_available()
        if info["cuda_available"]:
            info["device_name"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    except ImportError:
        pass
    try:
        import transformers
        info["transformers_available"] = True
        info["transformers_version"] = transformers.__version__
    except ImportError:
        pass
    return info


def load_model(model_name: str) -> Tuple[Optional[Tuple[Any, Any, str]], Optional[str]]:
    """
    Load (or fetch from cache) a tokenizer + seq2seq model.
    Returns ((tokenizer, model, device), None) on success or (None, error_message) on failure.
    Failures are cached so the app does not re-attempt a slow download on every click;
    call reset_model_errors() to retry.
    """
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name], None
    if model_name in _LOAD_ERRORS:
        return None, _LOAD_ERRORS[model_name]
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        # float32 everywhere: fp16 BART on older consumer GPUs can produce empty/NaN output
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        model.eval()
        _MODEL_CACHE[model_name] = (tokenizer, model, device)
        return _MODEL_CACHE[model_name], None
    except Exception as e:  # ImportError, download failure, out of memory, etc.
        msg = f"{type(e).__name__}: {str(e)[:300]}"
        _LOAD_ERRORS[model_name] = msg
        return None, msg


def reset_model_errors() -> None:
    """Clear cached load failures so the next request retries loading the model."""
    _LOAD_ERRORS.clear()


# ------------------------------------------------------------------------------
# Text preparation
# ------------------------------------------------------------------------------
_HEADING_RE = re.compile(r"^\s*(item\s+\d+[a-z]?\.?.*|part\s+[ivx]+\.?.*|[^.!?]{0,120}:)\s*$", re.I)


def clean_source_text(text: str) -> str:
    """
    Remove section headings (e.g. 'Item 7. Management's Discussion...:' or
    'Liquidity and Capital Structure:') so they are never copied into a summary,
    and join the remaining lines into clean paragraphs.
    """
    kept = []
    for line in text.replace("\xa0", " ").splitlines():
        line = line.strip()
        if not line:
            continue
        if _HEADING_RE.match(line) and len(line.split()) <= 18:
            continue
        kept.append(line)
    return " ".join(kept)


def split_sentences(text: str) -> List[str]:
    """Split on sentence-ending punctuation followed by a capital letter, quote, or $."""
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z"\'(\$])', text.strip())
    return [p.strip() for p in parts if len(p.strip().split()) >= 4]


def resolve_target_words(target_words: int, input_words: int) -> int:
    """Never ask for a summary longer than ~60% of a short input."""
    return max(15, min(target_words, int(input_words * 0.6)))


# ------------------------------------------------------------------------------
# Extractive fallback
# ------------------------------------------------------------------------------
def fallback_extractive_summarize(text: str, target_words: int = 80, style: str = "Executive Summary") -> str:
    """
    Extractive summary that respects the requested length.
    Sentences are scored by length-normalised word frequency, with extra weight for
    sentences that contain financial figures ($, %, billion) and financial vocabulary.
    Sentences are added in score order until the word budget is reached, then restored
    to their original order so the summary reads naturally.
    """
    clean = clean_source_text(text)
    sentences = split_sentences(clean)
    if not sentences:
        return clean[:600]

    words = [w for w in re.findall(r"\b[a-z]{3,}\b", clean.lower()) if w not in STOP_WORDS]
    freq: Dict[str, int] = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1

    scored = []
    for i, sent in enumerate(sentences):
        toks = [w for w in re.findall(r"\b[a-z]{3,}\b", sent.lower()) if w not in STOP_WORDS]
        if not toks:
            continue
        score = sum(freq.get(w, 0) for w in toks) / (len(toks) ** 0.5)
        if re.search(r"\$\s?\d|\d+(\.\d+)?\s?(%|percent|billion|million|basis points)", sent, re.I):
            score *= 1.35                                    # contains a key figure
        score *= 1 + 0.05 * min(4, sum(1 for w in toks if w in FINANCIAL_TERMS))
        if i == 0:
            score *= 1.15                                    # mild lead bias only
        scored.append((score, i, sent))

    if style == "TL;DR / Quick Take":
        best = max(scored, key=lambda x: x[0])[2]
        return f"TL;DR: {best}"

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen, total = [], 0
    for score, i, sent in scored:
        n = len(sent.split())
        if chosen and total + n > target_words * 1.25:
            continue                                         # would overshoot; try a shorter sentence
        chosen.append((i, sent))
        total += n
        if total >= target_words * 0.85:
            break
    chosen.sort(key=lambda x: x[0])
    picked = [s for _, s in chosen]

    if style == "Key Bullet Points":
        return "\n".join(f"• {s}" for s in picked)
    return " ".join(picked)


# ------------------------------------------------------------------------------
# Neural summarization
# ------------------------------------------------------------------------------
def _model_input_limit(model_name: str) -> int:
    return 512 if "t5" in model_name.lower() else 1024


def _generate(tokenizer, model, device, text: str, model_name: str, min_tokens: int, max_tokens: int) -> str:
    import torch
    prefix = "summarize: " if "t5" in model_name.lower() else ""
    inputs = tokenizer(prefix + text, return_tensors="pt", truncation=True,
                       max_length=_model_input_limit(model_name)).to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            num_beams=4,
            min_length=min_tokens,
            max_length=max_tokens,
            no_repeat_ngram_size=3,
            length_penalty=1.0,
            early_stopping=True,
        )
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()


def chunk_by_tokens(text: str, tokenizer, max_tokens: int) -> List[str]:
    """Group whole sentences into chunks that fit the model's input window."""
    chunks, current, current_len = [], [], 0
    for sent in split_sentences(text):
        n = len(tokenizer.encode(sent, add_special_tokens=False))
        if current and current_len + n > max_tokens:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sent)
        current_len += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def format_summary_style(summary_text: str, style: str) -> str:
    """Post-process a neural summary into the requested format."""
    summary_text = summary_text.strip()
    if not summary_text:
        return ""
    sentences = split_sentences(summary_text) or [summary_text]
    if style == "Key Bullet Points":
        return "\n".join(f"• {s}" for s in sentences)
    if style == "TL;DR / Quick Take":
        return f"TL;DR: {sentences[0]}"
    return summary_text


def summarize_text(
    text: str,
    model_name: str = "sshleifer/distilbart-cnn-12-6",
    target_words: int = 80,
    style: str = "Executive Summary",
    allow_fallback: bool = True,
    **_legacy_kwargs,   # accepts old min_length/max_length arguments without breaking
) -> Dict[str, Any]:
    """
    Summarize business text. Returns:
      summary, latency_sec, engine, engine_type ('neural' | 'extractive' | 'none'),
      model_name, fallback_reason, chunks_used, chunks_total, target_words
    """
    start = time.time()
    result = {
        "summary": "", "latency_sec": 0.0, "engine": "none", "engine_type": "none",
        "model_name": model_name, "fallback_reason": None,
        "chunks_used": 0, "chunks_total": 0, "target_words": target_words,
    }
    if not text or not text.strip():
        return result

    words_in = text.split()
    if len(words_in) > MAX_INPUT_WORDS:
        text = " ".join(words_in[:MAX_INPUT_WORDS])
        result["input_truncated"] = True
    clean = clean_source_text(text)
    input_words = len(clean.split())
    target = resolve_target_words(target_words, input_words)
    result["target_words"] = target

    loaded, load_error = load_model(model_name)
    if loaded is not None:
        tokenizer, model, device = loaded
        try:
            target_tokens = int(target * TOKENS_PER_WORD)
            min_tokens = max(10, int(target_tokens * 0.75))
            max_tokens = target_tokens + 20

            window = _model_input_limit(model_name) - 24
            chunks = chunk_by_tokens(clean, tokenizer, window) or [clean]
            result["chunks_total"] = len(chunks)
            chunks = chunks[:MAX_CHUNKS]
            result["chunks_used"] = len(chunks)

            if len(chunks) == 1:
                raw = _generate(tokenizer, model, device, chunks[0], model_name, min_tokens, max_tokens)
            else:
                # Map step: short summary per chunk. Reduce step: condense to target length.
                partials = [_generate(tokenizer, model, device, c, model_name, 20, 90) for c in chunks]
                raw = _generate(tokenizer, model, device, " ".join(partials), model_name, min_tokens, max_tokens)

            result.update({
                "summary": format_summary_style(raw, style),
                "engine": f"Neural model ({model_name})",
                "engine_type": "neural",
            })
            result["latency_sec"] = round(time.time() - start, 2)
            return result
        except Exception as e:
            load_error = f"Generation failed - {type(e).__name__}: {str(e)[:300]}"

    result["fallback_reason"] = load_error
    if not allow_fallback:
        result["latency_sec"] = round(time.time() - start, 2)
        return result

    result.update({
        "summary": fallback_extractive_summarize(text, target_words=target, style=style),
        "engine": "Extractive fallback (sentences copied from the source)",
        "engine_type": "extractive",
    })
    result["latency_sec"] = round(time.time() - start, 3)
    return result
