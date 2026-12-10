"""
BAIM 660 Text Summarization: SEC Filing and Business Report Summarizer
A two-mode NLP web application built with Streamlit.
  Mode 1 - Summarize a Document: paste text or enter a web link (including SEC EDGAR filings).
  Mode 2 - Evaluate Against Benchmarks: score the model against reference summaries with ROUGE.
"""

import html
import streamlit as st
import pandas as pd

import sample_data
import summarizer
import dataset_loader
import metrics
import url_loader

st.set_page_config(
    page_title="SEC Filing and Business Report Summarizer",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------
# Styling: high-contrast, muted palette (Stephen Few: neutral backgrounds, dark text,
# saturated color only where emphasis is needed). Every custom box sets its own text
# color so it stays readable even if a viewer's browser is in dark mode.
# ------------------------------------------------------------------------------
st.markdown("""
<style>
    .main-header { font-size: 2.0rem; font-weight: 700; color: #1F3A5F; margin-bottom: 0.2rem; }
    .sub-header  { font-size: 1.05rem; color: #2D3748; margin-bottom: 1.2rem; }
    .metric-card { background-color: #F5F7FA; border: 1px solid #CBD2DC; border-radius: 6px;
                   padding: 12px 16px; text-align: center; color: #1A202C; }
    .metric-val  { font-size: 1.5rem; font-weight: 700; color: #1F3A5F; }
    .metric-lbl  { font-size: 0.85rem; color: #2D3748; }
    .summary-box { background-color: #F5F7FA; border-left: 4px solid #1F3A5F; border-radius: 4px;
                   padding: 14px 18px; margin: 8px 0; color: #1A202C;
                   font-size: 1.05rem; line-height: 1.6; white-space: pre-wrap; }
    .ref-box     { background-color: #FFFFFF; border: 1px solid #CBD2DC; border-radius: 6px;
                   padding: 14px; min-height: 290px; line-height: 1.55; color: #1A202C; white-space: pre-wrap; }
    .model-box   { background-color: #F5F7FA; border: 1px solid #1F3A5F; border-radius: 6px;
                   padding: 14px; min-height: 290px; line-height: 1.55; color: #1A202C; white-space: pre-wrap; }
    [data-testid="stCaptionContainer"] { color: #2D3748 !important; }
</style>
""", unsafe_allow_html=True)

LENGTH_OPTIONS = {
    "Concise (about 40 words)": 40,
    "Standard (about 80 words)": 80,
    "Detailed (about 130 words)": 130,
}
STYLE_HELP = {
    "Executive Summary": "One short paragraph for a reader who needs the main points.",
    "Key Bullet Points": "One point per line, easy to scan.",
    "TL;DR / Quick Take": "A single sentence. The length setting does not apply.",
}


@st.cache_resource(show_spinner=False)
def warm_model(model_name: str):
    """Load the model once per server process so the first summary isn't slow."""
    return summarizer.load_model(model_name)


@st.cache_data(show_spinner=False)
def cached_samples(key: str):
    """Load benchmark rows once per dataset and reuse them in both modes."""
    return dataset_loader.load_benchmark_samples(key, max_samples=10)


FNS_KEY = "fns_annual_reports"
FNS_MAX_WORDS = 6000   # same cap as web links, keeps summaries fast


def esc(text: str) -> str:
    """Escape text before inserting it into HTML so filing content can't inject markup or scripts."""
    return html.escape(text or "")


def md_safe(text: str) -> str:
    """
    Make untrusted text safe for Streamlit markdown: neutralize link/markdown syntax
    and dollar signs (Streamlit renders $...$ as math, which garbles financial figures).
    """
    text = str(text or "")
    for ch in "\\`*_[]()<>#|$~":
        text = text.replace(ch, "\\" + ch)
    return text


def metric_card(value: str, label: str) -> str:
    return f'<div class="metric-card"><div class="metric-val">{value}</div><div class="metric-lbl">{label}</div></div>'


def show_engine_status(result: dict, key: str):
    """Make it obvious which engine produced the summary."""
    if result["engine_type"] == "neural":
        note = ""
        if result.get("chunks_total", 0) > result.get("chunks_used", 0):
            note = (f" Only the first {result['chunks_used']} of {result['chunks_total']} "
                    f"sections of this long document were summarized.")
        st.success(f"Summary written by the neural model `{result['model_name']}` in {result['latency_sec']}s.{note}")
    elif result["engine_type"] == "extractive":
        st.warning(
            "**The neural model did not run.** This summary was made by the backup method, "
            "which copies the highest-ranked sentences from the source instead of writing new ones."
        )
        if result.get("fallback_reason"):
            with st.expander("Why the neural model did not run"):
                st.code(result["fallback_reason"])
                if st.button("Try loading the model again", key=f"retry_{key}"):
                    summarizer.reset_model_errors()
                    warm_model.clear()
                    st.rerun()


def show_figure_check(summary: str, source: str):
    """Show whether the numbers in the summary are backed by the source."""
    check = metrics.check_figures(summary, source)
    with st.expander("Figure check: are the summary's numbers in the source?", expanded=True):
        if check["unverified"]:
            st.error("Numbers NOT found in the source (check these before relying on them): "
                     + md_safe(", ".join(check["unverified"])))
        if check["verified"]:
            st.write("✓ Found in the source: " + md_safe(", ".join(check["verified"])))
        if not check["verified"] and not check["unverified"]:
            st.write("The summary contains no figures.")
        if check["missing"]:
            st.write("Figures in the source that the summary leaves out: " + md_safe(", ".join(check["missing"])))


# ------------------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------------------
with st.sidebar:
    st.title("Settings")
    model_choice = st.selectbox(
        "Summarization model",
        [
            "sshleifer/distilbart-cnn-12-6 (recommended: fast and accurate)",
            "facebook/bart-large-cnn (higher quality, slower)",
            "t5-small (smallest, lowest quality)",
        ],
        index=0,
        help="Pre-trained transformer models from Hugging Face. DistilBART is a compressed "
             "version of BART trained on news summaries.",
    )
    model_id = model_choice.split(" ")[0]

    hw = summarizer.get_system_hardware_info()
    with st.expander("Technical details"):
        st.markdown(
            f"- **Running on:** {hw['device_name']}"
            + (f" ({hw['vram_gb']} GB)" if hw["cuda_available"] else "") + "\n"
            f"- **PyTorch:** {'installed' if hw['torch_available'] else 'not installed'}\n"
            f"- **Transformers:** {hw['transformers_version'] or 'not installed'}\n"
            f"- **Built with:** Antigravity and Streamlit"
        )
    st.caption("BAIM 660: Deep Learning and Natural Language Processing\n\nWestern New England University")

# ------------------------------------------------------------------------------
# Header
# ------------------------------------------------------------------------------
st.markdown('<div class="main-header">📑 SEC Filing and Business Report Summarizer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Turn long 10-K and 10-Q sections, earnings calls, and business reports '
    'into short summaries an analyst or executive can read in under a minute.</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["Mode 1: Summarize a Document", "Mode 2: Evaluate Against Benchmarks", "About This Build"])

# ==============================================================================
# MODE 1: SUMMARIZE A DOCUMENT
# ==============================================================================
with tab1:
    if "input_text" not in st.session_state:
        st.session_state.input_text = ""
    if "source_label" not in st.session_state:
        st.session_state.source_label = ""

    def fetch_url():
        res = url_loader.fetch_url_text(st.session_state.url_input, st.session_state.url_section)
        st.session_state.fetch_result = res
        if res["success"]:
            st.session_state.input_text = res["text"]
            st.session_state.source_label = res["source_url"]
            st.session_state.gold = None

    def load_sample():
        name = st.session_state.sample_choice
        if name in sample_data.DEMO_PRESETS:
            st.session_state.input_text = sample_data.DEMO_PRESETS[name]["text"]
            st.session_state.source_label = f"Sample: {name}"
            st.session_state.gold = None

    def load_fns():
        rows = cached_samples(FNS_KEY)
        st.session_state.fns_message = None
        if not rows or rows[0].get("unavailable"):
            st.session_state.fns_message = rows[0]["article"] if rows else "The FNS dataset could not be loaded."
            cached_samples.clear()   # don't remember the failure, so the next click retries
            return
        row = rows[min(int(st.session_state.fns_choice), len(rows)) - 1]
        text = " ".join(row["article"].split()[:FNS_MAX_WORDS])
        st.session_state.input_text = text
        st.session_state.source_label = f"FNS dataset, {row['title']}"
        # Keep the gold summary so the result can be compared against it
        st.session_state.gold = {"summary": row["reference_summary"], "text": text}

    # --- Option A: web link --------------------------------------------------
    st.markdown("#### 1. Choose a document")
    st.markdown("**From a web link** (for example, an SEC EDGAR filing)")
    u1, u2, u3 = st.columns([5, 3, 1.4])
    with u1:
        st.text_input(
            "Web address",
            key="url_input",
            placeholder="https://www.sec.gov/ix?doc=/Archives/edgar/data/0000051143/000005114326000095/ibm-20260930.htm",
            label_visibility="collapsed",
            max_chars=2000,
        )
    with u2:
        st.selectbox("Section", url_loader.SECTION_CHOICES, key="url_section", label_visibility="collapsed",
                     help="10-K and 10-Q filings are long. Pick the section to summarize.")
    with u3:
        st.button("Fetch", on_click=fetch_url, use_container_width=True)

    fr = st.session_state.get("fetch_result")
    if fr:
        (st.info if fr["success"] else st.error)(md_safe(fr["message"]))

    # --- Option B: sample document -------------------------------------------
    s1, s2 = st.columns([8, 1.4])
    with s1:
        st.selectbox(
            "**Or load a sample document**",
            list(sample_data.DEMO_PRESETS.keys()),
            key="sample_choice",
        )
    with s2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        st.button("Load", on_click=load_sample, use_container_width=True)

    # --- Option B2: real annual report from the FNS dataset ------------------
    f1, f2 = st.columns([8, 1.4])
    with f1:
        st.number_input(
            "**Or load a real annual report from the FNS dataset** (report number 1-10)",
            min_value=1, max_value=10, value=1, key="fns_choice",
            help="UK company annual reports with gold summaries written for the Financial Narrative "
                 "Summarisation task. The first load downloads the reports and can take a minute.",
        )
    with f2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        st.button("Load", key="load_fns", on_click=load_fns, use_container_width=True)
    if st.session_state.get("fns_message"):
        st.error(md_safe(st.session_state.fns_message))

    # --- Option C: paste text (also shows fetched or sample text) ------------
    st.text_area(
        "**Or paste text here** (fetched and sample documents also appear here so you can edit them)",
        key="input_text",
        height=220,
        max_chars=200_000,
    )
    if st.session_state.source_label:
        st.caption(f"Source: {md_safe(st.session_state.source_label)} · {len(st.session_state.input_text.split()):,} words")

    # --- Controls ------------------------------------------------------------
    st.markdown("#### 2. Choose the summary format")
    c1, c2, c3 = st.columns([2, 3, 2])
    with c1:
        summary_style = st.selectbox("Format", list(STYLE_HELP.keys()),
                                     help="\n\n".join(f"**{k}:** {v}" for k, v in STYLE_HELP.items()))
    with c2:
        length_label = st.select_slider("Length", options=list(LENGTH_OPTIONS.keys()),
                                        value="Standard (about 80 words)",
                                        disabled=(summary_style == "TL;DR / Quick Take"))
    with c3:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        generate = st.button("Generate summary", type="primary", use_container_width=True)

    current_params = (st.session_state.input_text, summary_style, length_label, model_id)

    if generate:
        if not st.session_state.input_text.strip():
            st.warning("Please enter a web link, load a sample, or paste text to summarize.")
        elif len(st.session_state.input_text.split()) < 40:
            st.warning("This text is very short (under 40 words). A summary won't be much shorter than the original.")
        else:
            with st.spinner("Reading the document and writing the summary..."):
                warm_model(model_id)
                result = summarizer.summarize_text(
                    text=st.session_state.input_text,
                    model_name=model_id,
                    target_words=LENGTH_OPTIONS[length_label],
                    style=summary_style,
                )
            st.session_state.last_result = result
            st.session_state.last_stats = metrics.compute_text_statistics(st.session_state.input_text, result["summary"])
            st.session_state.last_params = current_params

    if st.session_state.get("last_result", {}).get("summary"):
        res = st.session_state.last_result
        stats = st.session_state.last_stats

        st.markdown("---")
        st.markdown(f"#### 3. Summary: {st.session_state.last_params[1]}")
        if st.session_state.last_params != current_params:
            st.info("You changed the text or settings. Click **Generate summary** to update.")

        show_engine_status(res, "mode1")
        st.markdown(f'<div class="summary-box">{esc(res["summary"])}</div>', unsafe_allow_html=True)
        st.download_button("Download summary (.txt)", res["summary"], file_name="summary.txt")

        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(metric_card(f"{stats['orig_words']:,} → {stats['summ_words']}", "Words (original → summary)"), unsafe_allow_html=True)
        m2.markdown(metric_card(f"{stats['reduction_pct']}%", "Shorter than the original"), unsafe_allow_html=True)
        m3.markdown(metric_card(stats["time_saved_str"], "Reading time saved (at 200 words/min)"), unsafe_allow_html=True)
        m4.markdown(metric_card(f"{res['latency_sec']}s", "Time to generate"), unsafe_allow_html=True)

        show_figure_check(res["summary"], st.session_state.input_text)

        gold = st.session_state.get("gold")
        if gold and gold["text"] == st.session_state.last_params[0]:
            with st.expander("Compare with the dataset's gold summary", expanded=True):
                rouge = metrics.calculate_rouge_scores(res["summary"], gold["summary"])
                g1, g2, g3 = st.columns(3)
                g1.markdown(metric_card(rouge["rouge1"], "ROUGE-1: shared words"), unsafe_allow_html=True)
                g2.markdown(metric_card(rouge["rouge2"], "ROUGE-2: shared two-word phrases"), unsafe_allow_html=True)
                g3.markdown(metric_card(rouge["rougeL"], "ROUGE-L: longest shared word sequence"), unsafe_allow_html=True)
                st.caption("FNS gold summaries are much longer than ours, so these scores run lower than on "
                           "the other datasets. Use Mode 2 to benchmark many reports at once.")
                gold_words = gold["summary"].split()
                shown = " ".join(gold_words[:600]) + (" ..." if len(gold_words) > 600 else "")
                st.markdown(f'<div class="ref-box">{esc(shown)}</div>', unsafe_allow_html=True)
                st.caption(f"Gold summary: {len(gold_words):,} words"
                           + (" (first 600 shown)" if len(gold_words) > 600 else ""))

# ==============================================================================
# MODE 2: EVALUATE AGAINST BENCHMARKS
# ==============================================================================
with tab2:
    st.write(
        "Compare the model's summaries with summaries written by people, and score how closely "
        "they match with ROUGE. Use the bundled 10-K filings, the FNS annual-report dataset, "
        "the CNN/DailyMail news dataset, or the BillSum legislation dataset."
    )

    datasets = dataset_loader.get_available_datasets()

    # --- Dataset and rows, grouped together ----------------------------------
    d1, d2 = st.columns([3, 2])
    with d1:
        dataset_choice = st.selectbox("Dataset", list(datasets.keys()),
                                      format_func=lambda k: datasets[k]["name"])
    with d2:
        run_mode = st.radio("Rows to test", ["One row", "Random sample of N rows"], horizontal=True)
    info = datasets[dataset_choice]
    st.caption(f"{info['description']} · Source ID: {info['hf_id']} · Split: {info['split']}")

    with st.expander("Use your own 10-K files (upload)"):
        uploaded_file = st.file_uploader("Upload form-10k-content .json, .zip, or .txt", type=["json", "zip", "txt"])
        st.caption("Uploaded filings usually have no human-written summary, so ROUGE scores are skipped for them.")

    if uploaded_file is not None:
        samples = dataset_loader.parse_uploaded_10k_file(uploaded_file)
        st.success(f"Loaded {len(samples)} filing(s) from {md_safe(uploaded_file.name)}.")
    else:
        samples = cached_samples(dataset_choice)

    def score_row(row: dict) -> dict:
        out = summarizer.summarize_text(row["article"], model_name=model_id,
                                        target_words=info.get("target_words", 80),
                                        style="Executive Summary")
        has_ref = row.get("has_reference", True) and bool(row.get("reference_summary"))
        rouge = metrics.calculate_rouge_scores(out["summary"], row["reference_summary"]) if has_ref else None
        return {"row": row, "out": out, "rouge": rouge,
                "stats": metrics.compute_text_statistics(row["article"], out["summary"])}

    # --- One row -------------------------------------------------------------
    if run_mode == "One row":
        r1, r2 = st.columns([4, 1.4])
        with r1:
            idx = st.selectbox("Row", range(len(samples)), format_func=lambda i: samples[i]["title"])
        with r2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            run_one = st.button("Run test", type="primary", use_container_width=True)
        if run_one and samples[idx].get("unavailable"):
            st.error(samples[idx]["article"])
        elif run_one:
            with st.spinner("Summarizing and scoring..."):
                warm_model(model_id)
                st.session_state.bench_single = score_row(samples[idx])
            st.session_state.pop("bench_batch", None)

    # --- Random N rows -------------------------------------------------------
    else:
        n1, n2, n3 = st.columns([2, 2, 1.4])
        with n1:
            n_rows = st.number_input("N (number of rows)", min_value=1, max_value=10, value=5,
                                     help="Capped at 10 to keep the shared server responsive.")
        with n2:
            seed = st.number_input("Random seed (same seed = same rows)", min_value=0, value=42)
        with n3:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            run_batch = st.button("Run test", type="primary", use_container_width=True)
        if run_batch:
            drawn = (dataset_loader.load_random_samples(dataset_choice, int(n_rows), int(seed))
                     if uploaded_file is None else {"samples": samples[: int(n_rows)], "note": ""})
            if drawn["note"]:
                st.info(md_safe(drawn["note"]))
            results, bar = [], st.progress(0.0, text="Summarizing rows...")
            warm_model(model_id)
            for i, row in enumerate(drawn["samples"]):  # empty if the dataset couldn't load
                results.append(score_row(row))
                bar.progress((i + 1) / len(drawn["samples"]), text=f"Summarized {i + 1} of {len(drawn['samples'])}")
            bar.empty()
            st.session_state.bench_batch = results or None
            st.session_state.pop("bench_single", None)

        if st.session_state.get("bench_batch"):
            batch = st.session_state.bench_batch
            table = pd.DataFrame([{
                "Row": r["row"]["title"][:70],
                "ROUGE-1": r["rouge"]["rouge1"] if r["rouge"] else None,
                "ROUGE-2": r["rouge"]["rouge2"] if r["rouge"] else None,
                "ROUGE-L": r["rouge"]["rougeL"] if r["rouge"] else None,
                "Summary words": r["stats"]["summ_words"],
                "Engine": "Neural" if r["out"]["engine_type"] == "neural" else "Extractive fallback",
                "Seconds": r["out"]["latency_sec"],
            } for r in batch])
            st.markdown("#### Results")
            a1, a2, a3 = st.columns(3)
            for col, name in zip((a1, a2, a3), ("ROUGE-1", "ROUGE-2", "ROUGE-L")):
                avg = table[name].mean()
                col.markdown(metric_card(f"{avg:.1f}" if pd.notna(avg) else "n/a", f"Average {name} (0-100)"),
                             unsafe_allow_html=True)
            st.dataframe(table, use_container_width=True, hide_index=True)
            pick = st.selectbox("View one row side by side", range(len(batch)),
                                format_func=lambda i: batch[i]["row"]["title"])
            st.session_state.bench_view = batch[pick]

    # --- Side-by-side view ---------------------------------------------------
    view = st.session_state.get("bench_single") if run_mode == "One row" else st.session_state.get("bench_view")
    if view:
        row, out, rouge, stats = view["row"], view["out"], view["rouge"], view["stats"]
        st.markdown("---")
        st.markdown("#### Side-by-side comparison")
        show_engine_status(out, "mode2")
        v1, v2, v3 = st.columns(3)
        with v1:
            st.markdown("##### Original text")
            st.text_area("Original text", value=row["article"], height=300, disabled=True,
                         key=f"orig_{row['id']}", label_visibility="collapsed")
            st.caption(f"{stats['orig_words']:,} words")
        with v2:
            st.markdown("##### Human-written summary")
            ref = row["reference_summary"] if rouge is not None else "No human-written summary available for this row."
            st.markdown(f'<div class="ref-box">{esc(ref)}</div>', unsafe_allow_html=True)
            st.caption(f"{len(row['reference_summary'].split())} words")
        with v3:
            st.markdown("##### Model summary")
            st.markdown(f'<div class="model-box">{esc(out["summary"])}</div>', unsafe_allow_html=True)
            st.caption(f"{stats['summ_words']} words · {out['latency_sec']}s")

        if rouge is not None:
            st.markdown("#### ROUGE scores (0-100, higher means closer to the human summary)")
            g1, g2, g3, g4 = st.columns(4)
            g1.markdown(metric_card(rouge["rouge1"], "ROUGE-1: shared words"), unsafe_allow_html=True)
            g2.markdown(metric_card(rouge["rouge2"], "ROUGE-2: shared two-word phrases"), unsafe_allow_html=True)
            g3.markdown(metric_card(rouge["rougeL"], "ROUGE-L: longest shared word sequence"), unsafe_allow_html=True)
            g4.markdown(metric_card(f"{stats['compression_ratio']}x", "Compression (original ÷ summary)"), unsafe_allow_html=True)
            with st.expander("How to read these scores"):
                st.markdown(
                    "ROUGE counts how many words and phrases the model's summary shares with the "
                    "human-written one. It measures overlap, not accuracy. A summary can score well and "
                    "still get a number wrong, or score poorly while saying the same thing in different words.\n\n"
                    "- **ROUGE-1** looks at single words, **ROUGE-2** at two-word phrases, and **ROUGE-L** at "
                    "the longest run of words appearing in the same order.\n"
                    "- Published neural summarizers score roughly 40-45 ROUGE-1 and about 20 ROUGE-2 on "
                    "CNN/DailyMail, so use those as a rough benchmark.\n"
                    "- The extractive fallback often scores higher on ROUGE-2 than it deserves, because it copies "
                    "source phrases word for word."
                )
        show_figure_check(out["summary"], row["article"])

# ==============================================================================
# ABOUT THIS BUILD
# ==============================================================================
with tab3:
    import os
    about_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "about_build.md")
    try:
        with open(about_path, encoding="utf-8") as f:
            st.markdown(f.read())
    except FileNotFoundError:
        st.info("about_build.md was not found. Upload it next to app.py.")
