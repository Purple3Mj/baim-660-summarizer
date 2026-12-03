"""
Evaluation and text analytics metrics for BAIM 660 Text Summarization.
Includes ROUGE-1, ROUGE-2, ROUGE-L calculation (with pure-Python fallback),
compression ratios, word counts, and estimated reading time savings.
"""

import re
import math
from typing import Dict, Any, List, Set, Tuple

def clean_text_for_metrics(text: str) -> str:
    """Normalize text for tokenization and metric comparison."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return ' '.join(text.split())

def get_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    """Extract n-grams from a list of tokens."""
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

def lcs_length(tokens_a: List[str], tokens_b: List[str]) -> int:
    """Compute the Longest Common Subsequence length between two token lists."""
    m, n = len(tokens_a), len(tokens_b)
    if m == 0 or n == 0:
        return 0
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if tokens_a[i - 1] == tokens_b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[n]

def calculate_rouge_scores(candidate: str, reference: str) -> Dict[str, float]:
    """
    Calculate ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.
    Uses rouge-score if installed; otherwise uses high-precision pure-Python fallback.
    """
    if not candidate or not reference:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    # Try rouge_score library first if available
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        scores = scorer.score(reference, candidate)
        return {
            "rouge1": round(scores['rouge1'].fmeasure * 100, 2),
            "rouge2": round(scores['rouge2'].fmeasure * 100, 2),
            "rougeL": round(scores['rougeL'].fmeasure * 100, 2),
        }
    except Exception:
        pass

    # High-precision built-in fallback implementation
    cand_tokens = clean_text_for_metrics(candidate).split()
    ref_tokens = clean_text_for_metrics(reference).split()

    if not cand_tokens or not ref_tokens:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    # ROUGE-1
    cand_unigrams = cand_tokens
    ref_unigrams = ref_tokens
    cand_uni_counts = {}
    for w in cand_unigrams:
        cand_uni_counts[w] = cand_uni_counts.get(w, 0) + 1
    ref_uni_counts = {}
    for w in ref_unigrams:
        ref_uni_counts[w] = ref_uni_counts.get(w, 0) + 1

    overlap_1 = sum(min(count, cand_uni_counts.get(w, 0)) for w, count in ref_uni_counts.items())
    rec_1 = overlap_1 / len(ref_unigrams) if ref_unigrams else 0.0
    prec_1 = overlap_1 / len(cand_unigrams) if cand_unigrams else 0.0
    f1_1 = (2 * prec_1 * rec_1 / (prec_1 + rec_1)) if (prec_1 + rec_1) > 0 else 0.0

    # ROUGE-2
    cand_bigrams = get_ngrams(cand_tokens, 2)
    ref_bigrams = get_ngrams(ref_tokens, 2)
    cand_bi_counts = {}
    for bg in cand_bigrams:
        cand_bi_counts[bg] = cand_bi_counts.get(bg, 0) + 1
    ref_bi_counts = {}
    for bg in ref_bigrams:
        ref_bi_counts[bg] = ref_bi_counts.get(bg, 0) + 1

    overlap_2 = sum(min(count, cand_bi_counts.get(bg, 0)) for bg, count in ref_bi_counts.items())
    rec_2 = overlap_2 / len(ref_bigrams) if ref_bigrams else 0.0
    prec_2 = overlap_2 / len(cand_bigrams) if cand_bigrams else 0.0
    f1_2 = (2 * prec_2 * rec_2 / (prec_2 + rec_2)) if (prec_2 + rec_2) > 0 else 0.0

    # ROUGE-L
    lcs = lcs_length(cand_tokens, ref_tokens)
    rec_l = lcs / len(ref_tokens) if ref_tokens else 0.0
    prec_l = lcs / len(cand_tokens) if cand_tokens else 0.0
    f1_l = (2 * prec_l * rec_l / (prec_l + rec_l)) if (prec_l + rec_l) > 0 else 0.0

    return {
        "rouge1": round(f1_1 * 100, 2),
        "rouge2": round(f1_2 * 100, 2),
        "rougeL": round(f1_l * 100, 2),
    }

def compute_text_statistics(original_text: str, summary_text: str) -> Dict[str, Any]:
    """
    Compute words, character counts, compression percentage, and reading time savings.
    Average human reading speed is approx. 200-230 words per minute.
    """
    orig_words = len(original_text.split()) if original_text else 0
    summ_words = len(summary_text.split()) if summary_text else 0
    orig_chars = len(original_text) if original_text else 0
    summ_chars = len(summary_text) if summary_text else 0

    if orig_words > 0:
        reduction_pct = max(0.0, round(((orig_words - summ_words) / orig_words) * 100, 1))
        compression_ratio = round(orig_words / max(summ_words, 1), 2)
    else:
        reduction_pct = 0.0
        compression_ratio = 1.0

    # Reading speed: 200 words per minute
    orig_read_time_sec = (orig_words / 200.0) * 60.0
    summ_read_time_sec = (summ_words / 200.0) * 60.0
    time_saved_sec = max(0.0, orig_read_time_sec - summ_read_time_sec)

    return {
        "orig_words": orig_words,
        "summ_words": summ_words,
        "orig_chars": orig_chars,
        "summ_chars": summ_chars,
        "reduction_pct": reduction_pct,
        "compression_ratio": compression_ratio,
        "time_saved_sec": round(time_saved_sec, 1),
        "time_saved_str": f"{int(time_saved_sec // 60)}m {int(time_saved_sec % 60)}s" if time_saved_sec >= 60 else f"{int(time_saved_sec)}s"
    }


# ------------------------------------------------------------------------------
# Figure verification (trust / faithfulness check)
# ------------------------------------------------------------------------------
_FIGURE_RE = re.compile(
    r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:billion|million|trillion|thousand|bn|B|M)\b)?"
    r"|\d[\d,]*(?:\.\d+)?\s?(?:%|percent\b|basis points\b|GWh\b)",
    re.I,
)
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers_in(text: str) -> Set[str]:
    """Numeric values in text, normalised ('1,120' -> '1120'); ignores single digits."""
    nums = set()
    for n in _NUMBER_RE.findall(text or ""):
        n = n.replace(",", "").rstrip(".")
        if len(n.replace(".", "")) >= 2:
            nums.add(n)
    return nums


def check_figures(summary: str, source: str, max_missing: int = 6) -> Dict[str, Any]:
    """
    Compare the numbers in a summary against its source document.
      verified   - figures in the summary that also appear in the source
      unverified - figures in the summary NOT found in the source (possible hallucination)
      missing    - important figures ($, %, billion...) in the source the summary left out
    """
    source_nums = _numbers_in(source)
    summary_nums = _numbers_in(summary)

    verified = sorted(n for n in summary_nums if n in source_nums)
    unverified = sorted(n for n in summary_nums if n not in source_nums)

    missing, seen = [], set()
    for fig in _FIGURE_RE.findall(source or ""):
        nums = _numbers_in(fig)
        key = fig.strip().lower()
        if nums and not (nums & summary_nums) and key not in seen:
            seen.add(key)
            missing.append(fig.strip())
        if len(missing) >= max_missing:
            break

    return {"verified": verified, "unverified": unverified, "missing": missing}
