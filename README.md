---
title: BAIM 660 Executive & SEC 10-K Summarizer
emoji: 📑
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.30.0
app_file: app.py
pinned: false
---

# BAIM 660: Deep Learning & Natural Language Processing
## Project: Executive Business & SEC Form 10-K Text Summarization System

**Course**: BAIM 660  
**Domain**: Natural Language Processing (NLP) / Financial Deep Learning  
**Task**: Text Summarization (Condense lengthy SEC Form 10-K annual reports, corporate earnings call transcripts, and business reports into concise executive summaries or bullet points)  
**Platform**: Developed with **Antigravity** & **Streamlit**  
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
  * Pre-bundled authentic 10-K filings for NVIDIA, Apple, Tesla, and Microsoft with expert reference summaries.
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

## 2. Free Public Online Deployment (Hugging Face Spaces & Streamlit Cloud)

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
  5. Click **Files** -> **Add file** -> **Upload files**, and upload the files from this directory (`app.py`, `summarizer.py`, `dataset_loader.py`, `metrics.py`, `sample_data.py`, `requirements.txt`, `README.md`).
  6. Hugging Face will automatically build and launch the app in 1-2 minutes!

### Option B: Streamlit Community Cloud
* **Cost**: **100% Free**
* **Public URL**: `https://<your-app-name>.streamlit.app`
* **How to deploy**:
  1. Upload this folder to a new public repository on [github.com](https://github.com).
  2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
  3. Click **New app**, select your repository, set the main file path to `app.py`, and click **Deploy**!

---

## 3. Local System Diagnostics & Environment Assessment

| Component | Detected Specification | Assessment & Compatibility |
| :--- | :--- | :--- |
| **Development Platform** | **Antigravity IDE** | Active and verified |
| **Operating System** | Windows 11 (64-bit) | Fully supported |
| **CPU** | Intel Core i7 (8 logical processors) | Fast CPU inference fallback |
| **GPU** | **NVIDIA GeForce GTX 1650 Max-Q (4 GB VRAM)** | **Hardware Accelerated** (CUDA 12.8 compatible) |
| **VRAM Analysis** | 4,096 MiB Dedicated VRAM | **Optimal for DistilBART & T5** |
| **Python Status** | Standard install recommended | Install Python 3.10 or 3.11 |

---

## 4. Local Execution Instructions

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
