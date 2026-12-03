---
title: BAIM 660 SEC Filing and Business Report Summarizer
emoji: 📑
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.30.0
app_file: app.py
pinned: false
---

# BAIM 660: Deep Learning & Natural Language Processing
## Project: SEC Filing and Business Report Summarizer

**Course**: BAIM 660  
**Domain**: Natural Language Processing (NLP) / Financial Deep Learning  
**Task**: Text Summarization (Condense lengthy SEC Form 10-K annual reports, corporate earnings call transcripts, and business reports into concise executive summaries or bullet points)  
**Platform**: Developed with **Antigravity** and **Streamlit**  
**Online Deployment**: 100% Free Public Hosting on **Hugging Face Spaces** or **Streamlit Community Cloud**

---

## 1. Project Overview & Architecture

Corporate annual SEC Form 10-K filings regularly exceed 50 to 100 pages, placing heavy cognitive demand on analysts and portfolio managers. This application integrates state-of-the-art transformer models (e.g. `sshleifer/distilbart-cnn-12-6`, `facebook/bart-large-cnn`) to distill critical insights from core 10-K sections:
* **Item 7: Management's Discussion and Analysis (MD&A)**
* **Item 1A: Risk Factors**
* **Item 1: Business Operations & Segment Performance**

The application features two modes of operation strictly matching project specifications:

### Mode 1: Interactive Demo Mode
* **Direct Text Input**: Type or paste any 10-K section, earnings call transcript, press release, or business review.
* **Pre-bundled Presets**: 1-click presets including:
  * *NVIDIA Form 10-K Item 7 (MD&A - Data Center & AI Acceleration)*
  * *Apple Inc. Form 10-K Item 1A (Risk Factors - TSMC Foundry & App Store Regulations)*
  * *Tech Giant Q3 Earnings Call Excerpt*
  * *Federal Reserve FOMC Policy Statement*
  * *Retail & Supply Chain Annual Strategy Report*
* **Summary Formatting**:
  * **Executive Summary**: Fluent narrative paragraph.
  * **Key Bullet Points**: Synthesized, scannable action items.
  * **TL;DR / Quick Take**: Single-sentence high-level summary.
* **Real-Time Analytics**:
  * Original vs. Summary word and character counts
  * Volume compression percentage (e.g. $-75\%$)
  * Reading time saved (based on 200 WPM)
  * Real-time inference latency (seconds)

### Mode 2: Benchmark & Dataset Mode
* **SEC Form 10-K Content Dataset (`sec-api.io`)**:
  * Direct integration with `https://api.sec-api.io/datasets/form-10k-content.json`
  * Support for bulk download endpoints: `https://api.sec-api.io/datasets/form-10k-content.zip?token=YOUR_API_KEY`
  * Custom file upload: Upload any downloaded `form-10k-content.json` or `.zip` file for instant parsing and summarization.
  * Pre-bundled illustrative 10-K excerpts (NVIDIA, Apple, Tesla, Microsoft) with reference summaries.
* **Hugging Face Public Benchmarks**:
  * `cnn_dailymail`: News and corporate reporting benchmark
  * `billsum`: US Congressional and State business acts benchmark
* **Three-Way Side-by-Side Comparison**:
  1. *Source Document (10-K / HF Row)*
  2. *Ground-Truth Human / Analyst Reference Summary*
  3. *Model-Generated AI Summary*
* **Quantitative NLP Evaluation**:
  * **ROUGE-1 F1**: Unigram word overlap against reference summary
  * **ROUGE-2 F1**: Bigram phrase overlap
  * **ROUGE-L F1**: Longest common subsequence (sentence structure)
  * Compression ratio and latency

---

## 2. Changes Made After Peer Review (December 2026)

| Feedback | Change |
| :--- | :--- |
| Length slider gave the same text | The backup summarizer ignored length and always returned 3 sentences. It now fills a word budget (about 40/80/130 words), and the neural model gets matching token limits. A notice appears when settings change until you click Generate again. |
| Output looked extractive, not neural | The model is now loaded directly (`AutoModelForSeq2SeqLM`), so it works across transformers versions. Any failure is shown in a visible warning with the error and a retry button, instead of a small grey caption. |
| Accept a web link | Mode 1 has a URL box plus a text box. SEC `ix?doc=` viewer links are converted to the direct filing, and you can pull out MD&A, Risk Factors, or Business. See `url_loader.py`. |
| Long filings | Documents are split into chunks that fit the model's 1,024-token limit, summarized, then condensed. |
| Headings copied into summaries | Section headings are removed before summarizing. Sentences with financial figures get extra weight in the backup method. |
| Dataset and row selectors should sit together | They are now side by side. Upload options moved into a collapsed section below them. |
| Pick N random rows | New "Random sample of N rows" option with a seed, a results table, and average ROUGE scores. |
| Hard to read colors | `.streamlit/config.toml` forces a light, high-contrast theme. Custom boxes set dark text explicitly, so dark-mode browsers no longer show white text on light boxes. |
| Wording ("&", long IDs, developer sidebar) | Renamed to "SEC Filing and Business Report Summarizer". "&" replaced with "and". Long dataset IDs moved to a caption. Hardware details moved into a collapsed "Technical details" section, with the hard-coded GTX 1650 label removed. Help text added to controls. |
| What's missing before users trust it | New figure check: confirms every number in the summary appears in the source, and lists key figures the summary left out. A download button was added. ROUGE now has a plain-language explanation and is skipped for uploads with no real reference summary. |

## 3. Free Public Online Deployment (Hugging Face Spaces & Streamlit Cloud)

To make this project publicly accessible online for free without running on your local machine, use either of the two standard free platforms below:

### Option A: Hugging Face Spaces (Recommended for NLP)
* **Cost**: **100% Free**
* **Hardware Tier**: **16 GB RAM + 2 vCPU** (ideal for PyTorch and Transformers)
* **Public URL**: `https://huggingface.co/spaces/<your-username>/baim660-summarizer`
* **How to deploy**:
  1. Go to [huggingface.co](https://huggingface.co) and create a free account (or log in).
  2. Click **New Space** (or go to `huggingface.co/new-space`).
  3. Enter a Space Name (e.g., `baim660-summarizer`), select **License: Apache 2.0**, and choose **Streamlit** as the Space SDK.
  4. Under Space Hardware, leave the default **Free (2 vCPU, 16 GB RAM)** selected.
  5. Click **Files** -> **Add file** -> **Upload files**, and upload the files from this directory (`app.py`, `summarizer.py`, `dataset_loader.py`, `metrics.py`, `sample_data.py`, `url_loader.py`, `about_build.md`, `requirements.txt`, `README.md`, and the `.streamlit/config.toml` file inside a `.streamlit` folder).
  6. Hugging Face will automatically build and launch the app in 1-2 minutes!

### Option B: Streamlit Community Cloud
* **Cost**: **100% Free**
* **Public URL**: `https://<your-app-name>.streamlit.app`
* **How to deploy**:
  1. Upload this folder to a new public repository on [github.com](https://github.com).
  2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
  3. Click **New app**, select your repository, set the main file path to `app.py`, and click **Deploy**!

---

## 4. Developer's Local Machine (not the hosted app)

The hosted Hugging Face Space runs on CPU. The table below describes the laptop used for development only.

| Component | Detected Specification | Assessment & Compatibility |
| :--- | :--- | :--- |
| **Development Platform** | **Antigravity IDE** | Active and verified |
| **Operating System** | Windows 11 (64-bit) | Fully supported |
| **CPU** | Intel Core i7 (8 logical processors) | Fast CPU inference fallback |
| **GPU** | **NVIDIA GeForce GTX 1650 Max-Q (4 GB VRAM)** | **Hardware Accelerated** (CUDA 12.8 compatible) |
| **VRAM Analysis** | 4,096 MiB Dedicated VRAM | **Optimal for DistilBART & T5** |
| **Python Status** | Standard install recommended | Install Python 3.10 or 3.11 |

---

## 5. Local Execution Instructions

### Step 1: Install Python
Download Python 3.10 or 3.11 from [python.org](https://www.python.org/downloads/).  
Make sure to check: `☑ Add python.exe to PATH`

### Step 2: Install Project Dependencies
Run `setup_env.bat` or run in PowerShell:
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### Step 3: Launch the Application
Run `run_app.bat` or run:
```powershell
streamlit run app.py
```
Open `http://localhost:8501` in your web browser.
