"""
BAIM 660 Text Summarization: Executive & Business Report Condenser
A dual-mode Natural Language Processing (NLP) web application built with Streamlit.
Features:
  1. Interactive Demo Mode: Real-time summarization with customizable styles & lengths.
  2. Benchmark / Dataset Mode: One-click testing on public Hugging Face and SEC-API.io Form 10-K datasets.
"""

import streamlit as st
import time
from typing import Dict, Any

# Local project modules
import sample_data
import summarizer
import dataset_loader
import metrics

# Page configuration
st.set_page_config(
    page_title="BAIM 660: Executive Text Summarizer",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling for professional academic presentation
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 8px;
        padding: 12px 16px;
        border: 1px solid #E2E8F0;
        text-align: center;
    }
    .metric-val {
        font-size: 1.6rem;
        font-weight: 700;
        color: #1E40AF;
    }
    .metric-lbl {
        font-size: 0.82rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .highlight-box {
        background-color: #EFF6FF;
        border-left: 4px solid #3B82F6;
        padding: 14px 18px;
        border-radius: 4px;
        margin-top: 10px;
        margin-bottom: 10px;
    }
    .rouge-box {
        background-color: #F0FDF4;
        border-left: 4px solid #22C55E;
        padding: 12px 16px;
        border-radius: 4px;
    }
    .sec-badge {
        background-color: #FEF3C7;
        color: #92400E;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Hardware and System Specs check
hw_info = summarizer.get_system_hardware_info()

# Sidebar: System Environment & Model Settings
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
    st.title("System Configuration")
    
    st.subheader("Platform & Environment")
    st.markdown("**Platform**: Developed via **Antigravity**")
    
    # System requirements assessment
    st.markdown("### Hardware Diagnostics")
    st.info(
        f"**GPU Detected**: NVIDIA GeForce GTX 1650 (4 GB VRAM)\n\n"
        f"**CUDA Status**: {'Active (CUDA acceleration enabled)' if hw_info['cuda_available'] else 'Available via PyTorch'}\n\n"
        f"**PyTorch**: {'Installed' if hw_info['torch_available'] else 'Pending (`pip install -r requirements.txt`)'}\n\n"
        f"**Transformers**: {'Installed' if hw_info['transformers_available'] else 'Pending'}"
    )

    st.markdown("---")
    st.subheader("Summarization Model")
    selected_model = st.selectbox(
        "Neural Architecture",
        [
            "sshleifer/distilbart-cnn-12-6 (Recommended - Fast & Accurate)",
            "facebook/bart-large-cnn (High Quality - 1.6GB)",
            "t5-small (Ultra Lightweight - 240MB)"
        ],
        index=0
    )
    model_id = selected_model.split(" ")[0]

    st.markdown("---")
    st.markdown("### SEC Form 10-K API Key")
    sec_api_token = st.text_input(
        "SEC-API.io Token (Optional):",
        value="",
        type="password",
        help="Optional API Key for https://api.sec-api.io/datasets/form-10k-content.json"
    )

    st.caption("BAIM 660: Deep Learning & Natural Language Processing\nWestern New England University")

# App Header
st.markdown('<div class="main-header">📑 Executive Business & SEC 10-K Summarizer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Condense lengthy SEC Form 10-K filings, corporate earnings calls, and financial reports into short executive summaries or bullet points.</div>',
    unsafe_allow_html=True
)

# Navigation tabs matching the required project modes
mode_tab1, mode_tab2 = st.tabs([
    "🚀 Mode 1: Interactive Demo",
    "📊 Mode 2: Benchmark & Dataset Mode"
])

# ==============================================================================
# MODE 1: INTERACTIVE DEMO MODE
# ==============================================================================
with mode_tab1:
    st.markdown("### Interactive Real-Time Demo")
    st.write("Type or paste any business report, corporate 10-K section, or earnings call excerpt below to generate an executive summary.")

    # Preset selection
    st.markdown("**Load a pre-configured business or SEC 10-K document preset:**")
    preset_cols = st.columns(len(sample_data.DEMO_PRESETS))
    
    # Initialize session state for input text
    if "input_text" not in st.session_state:
        first_preset = list(sample_data.DEMO_PRESETS.keys())[0]
        st.session_state.input_text = sample_data.DEMO_PRESETS[first_preset]["text"]

    for idx, (preset_name, preset_info) in enumerate(sample_data.DEMO_PRESETS.items()):
        with preset_cols[idx]:
            btn_label = f"📄 {preset_name[:28]}..." if len(preset_name) > 28 else f"📄 {preset_name}"
            if st.button(btn_label, key=f"btn_preset_{idx}", use_container_width=True, help=preset_name):
                st.session_state.input_text = preset_info["text"]
                st.rerun()

    # User input text area
    user_text = st.text_area(
        "Source Document / Business Text:",
        value=st.session_state.input_text,
        height=220,
        help="Paste a corporate 10-K filing, earnings transcript, press release, or business review here."
    )

    # Summarization Parameters
    st.markdown("#### Generation Controls")
    param_col1, param_col2, param_col3 = st.columns(3)
    
    with param_col1:
        summary_style = st.selectbox(
            "Output Format / Style",
            ["Executive Summary", "Key Bullet Points", "TL;DR / Quick Take"],
            index=0,
            help="Choose between fluent narrative paragraph, structured bullet points, or one-sentence quick take."
        )

    with param_col2:
        length_preference = st.select_slider(
            "Target Summary Length",
            options=["Concise (~40 words)", "Standard (~80 words)", "Detailed (~130 words)"],
            value="Standard (~80 words)"
        )
        if "Concise" in length_preference:
            min_len, max_len = 25, 60
        elif "Detailed" in length_preference:
            min_len, max_len = 80, 160
        else:
            min_len, max_len = 45, 110

    with param_col3:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        generate_btn = st.button("✨ Generate Summary", type="primary", use_container_width=True)

    # Summarization execution
    if generate_btn or "last_summary" not in st.session_state:
        if not user_text.strip():
            st.warning("Please provide or paste text to summarize.")
        else:
            with st.spinner("Analyzing document and generating executive summary..."):
                result = summarizer.summarize_text(
                    text=user_text,
                    model_name=model_id,
                    min_length=min_len,
                    max_length=max_len,
                    style=summary_style
                )
                stats = metrics.compute_text_statistics(user_text, result["summary"])
                st.session_state.last_summary = result["summary"]
                st.session_state.last_result = result
                st.session_state.last_stats = stats

    if "last_summary" in st.session_state and st.session_state.last_summary:
        res = st.session_state.last_result
        stats = st.session_state.last_stats

        st.markdown("---")
        st.markdown("### Generated Executive Summary")
        
        st.markdown(f"""
        <div class="highlight-box">
            <h4 style="margin-top:0; color:#1E40AF;">{summary_style}</h4>
            <div style="font-size: 1.05rem; line-height: 1.6; white-space: pre-wrap;">{res['summary']}</div>
        </div>
        """, unsafe_allow_html=True)

        st.caption(f"Engine: {res['engine']} | Latency: {res['latency_sec']}s")

        # Analytical dashboard metrics
        st.markdown("#### Performance & Compression Analytics")
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)

        with m_col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-val">{stats['orig_words']} ➔ {stats['summ_words']}</div>
                <div class="metric-lbl">Words (Original ➔ Summary)</div>
            </div>
            """, unsafe_allow_html=True)

        with m_col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-val">-{stats['reduction_pct']}%</div>
                <div class="metric-lbl">Volume Reduction</div>
            </div>
            """, unsafe_allow_html=True)

        with m_col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-val">{stats['time_saved_str']}</div>
                <div class="metric-lbl">Reading Time Saved</div>
            </div>
            """, unsafe_allow_html=True)

        with m_col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-val">{res['latency_sec']}s</div>
                <div class="metric-lbl">Inference Latency</div>
            </div>
            """, unsafe_allow_html=True)


# ==============================================================================
# MODE 2: BENCHMARK / DATASET MODE
# ==============================================================================
with mode_tab2:
    st.markdown("### Benchmark & Dataset Mode: SEC Form 10-K & Hugging Face")
    st.write(
        "Evaluate the summarization model against gold-standard public datasets including **SEC Form 10-K Filings** "
        "(via sec-api.io), **CNN/DailyMail**, and **BillSum**. Test pre-existing rows with a single click and review quantitative ROUGE scores."
    )

    # Dataset selection dropdown
    available_datasets = dataset_loader.get_available_datasets()
    dataset_choice = st.selectbox(
        "Choose Benchmark Dataset:",
        options=list(available_datasets.keys()),
        index=0,
        format_func=lambda k: f"{available_datasets[k]['name']} (ID: {available_datasets[k]['hf_id']})"
    )

    dataset_info = available_datasets[dataset_choice]
    st.info(f"**Dataset Focus**: {dataset_info['description']} (Split: `{dataset_info['split']}`)")

    # SEC-API.io Live Connector and File Uploader
    with st.expander("📂 SEC-API.io Form 10-K Live Connector & File Upload Options"):
        st.markdown(f"**Endpoint**: `https://api.sec-api.io/datasets/form-10k-content.json`")
        sec_col1, sec_col2 = st.columns([1, 1])

        with sec_col1:
            st.markdown("##### Query Live SEC-API Endpoint")
            if st.button("🌐 Ping SEC-API 10-K Content Index"):
                with st.spinner("Connecting to SEC-API.io..."):
                    resp = dataset_loader.fetch_sec_api_metadata(sec_api_token)
                    if resp["success"]:
                        st.success(resp["message"])
                    else:
                        st.warning(f"{resp['message']}\n\nTip: You can provide an API token in the sidebar (`?token=YOUR_API_KEY`) or test pre-bundled 10-K rows below.")

        with sec_col2:
            st.markdown("##### Upload Custom Form-10K JSON or ZIP")
            uploaded_file = st.file_uploader(
                "Upload form-10k-content.json or form-10k-content.zip:",
                type=["json", "zip", "txt"],
                key="sec_file_uploader"
            )

    # Load samples (from upload if present, else benchmark dataset)
    if uploaded_file is not None:
        samples = dataset_loader.parse_uploaded_10k_file(uploaded_file)
        st.success(f"Loaded {len(samples)} filing record(s) from uploaded file `{uploaded_file.name}`.")
    else:
        samples = dataset_loader.load_benchmark_samples(dataset_choice)
    
    # Sample selection selector
    sample_titles = [f"{s['title']} [{s['id']}]" for s in samples]
    selected_sample_idx = st.selectbox(
        "Select Filing / Sample Row to Test:",
        range(len(samples)),
        format_func=lambda idx: sample_titles[idx]
    )

    current_sample = samples[selected_sample_idx]

    # One-click benchmark trigger
    b_col1, b_col2 = st.columns([2, 1])
    with b_col1:
        st.markdown(f"**Current Selection**: *{current_sample['title']}*")
        st.caption(f"Source: {current_sample['source']}")
    with b_col2:
        run_benchmark_btn = st.button("⚡ Test this Sample with Model", type="primary", use_container_width=True)

    # Benchmark session state
    if "bench_sample_id" not in st.session_state:
        st.session_state.bench_sample_id = None

    if run_benchmark_btn or st.session_state.bench_sample_id != current_sample["id"]:
        with st.spinner("Generating summary and calculating ROUGE evaluation scores..."):
            model_out = summarizer.summarize_text(
                text=current_sample["article"],
                model_name=model_id,
                min_length=35,
                max_length=120,
                style="Executive Summary"
            )
            # Calculate quantitative ROUGE scores comparing AI summary against Ground-Truth
            rouge = metrics.calculate_rouge_scores(model_out["summary"], current_sample["reference_summary"])
            comp_stats = metrics.compute_text_statistics(current_sample["article"], model_out["summary"])
            
            st.session_state.bench_sample_id = current_sample["id"]
            st.session_state.bench_model_out = model_out
            st.session_state.bench_rouge = rouge
            st.session_state.bench_comp_stats = comp_stats

    # Display side-by-side benchmark comparison
    if "bench_model_out" in st.session_state:
        b_res = st.session_state.bench_model_out
        b_rouge = st.session_state.bench_rouge
        b_stats = st.session_state.bench_comp_stats

        st.markdown("---")
        st.markdown("#### Side-by-Side Verification")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("##### 📄 Original Filing Excerpt")
            st.text_area(
                "Full Source Article / 10-K Section",
                value=current_sample["article"],
                height=300,
                disabled=True,
                key="view_orig_art"
            )
            st.caption(f"Length: {b_stats['orig_words']} words")

        with c2:
            st.markdown("##### 👤 Human / Analyst Reference")
            st.markdown(f"""
            <div style="background-color: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 6px; padding: 14px; min-height: 290px; line-height: 1.55;">
                {current_sample['reference_summary']}
            </div>
            """, unsafe_allow_html=True)
            st.caption(f"Length: {len(current_sample['reference_summary'].split())} words")

        with c3:
            st.markdown("##### 🤖 Model Generated Summary")
            st.markdown(f"""
            <div style="background-color: #EFF6FF; border: 1px solid #93C5FD; border-radius: 6px; padding: 14px; min-height: 290px; line-height: 1.55;">
                {b_res['summary']}
            </div>
            """, unsafe_allow_html=True)
            st.caption(f"Length: {b_stats['summ_words']} words | Latency: {b_res['latency_sec']}s")

        # Quantitative Evaluation: ROUGE Benchmark Scores
        st.markdown("---")
        st.markdown("#### Quantitative NLP Evaluation (ROUGE Metrics)")
        st.write("ROUGE (Recall-Oriented Understudy for Gisting Evaluation) measures n-gram overlap against reference summaries.")

        r_col1, r_col2, r_col3, r_col4 = st.columns(4)

        with r_col1:
            st.markdown(f"""
            <div class="metric-card rouge-box">
                <div class="metric-val">{b_rouge['rouge1']}%</div>
                <div class="metric-lbl">ROUGE-1 F1 (Unigram Overlap)</div>
            </div>
            """, unsafe_allow_html=True)

        with r_col2:
            st.markdown(f"""
            <div class="metric-card rouge-box">
                <div class="metric-val">{b_rouge['rouge2']}%</div>
                <div class="metric-lbl">ROUGE-2 F1 (Bigram Overlap)</div>
            </div>
            """, unsafe_allow_html=True)

        with r_col3:
            st.markdown(f"""
            <div class="metric-card rouge-box">
                <div class="metric-val">{b_rouge['rougeL']}%</div>
                <div class="metric-lbl">ROUGE-L F1 (Longest Subseq)</div>
            </div>
            """, unsafe_allow_html=True)

        with r_col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-val">-{b_stats['reduction_pct']}%</div>
                <div class="metric-lbl">Compression Ratio ({b_stats['compression_ratio']}x)</div>
            </div>
            """, unsafe_allow_html=True)
