## About This Build

**Team:** Mya Lipscomb and Elizabeth [LAST NAME] · BAIM 660, Western New England University · December 2026

This app summarizes long SEC filings and business reports, then checks its own output against human-written summaries. It was built with AI assistance, mainly the Antigravity agentic IDE. This page explains what we decided, what the AI did, and where we had to step in.

---

### Time investment

About **[XX] hours** in total: roughly [XX] for Mya and [XX] for Elizabeth.

| Phase | Hours |
| :--- | :--- |
| Choosing the problem and planning the two modes | [X] |
| First build with Antigravity | [X] |
| Deploying to Hugging Face Spaces and fixing build errors | [X] |
| Testing, peer review, and the revision round | [X] |

---

### Our best ideas (human judgment, not AI defaults)

- **The domain.** Generic summarizer demos use news articles. We aimed at 10-K and 10-Q filings because analysts actually spend hours on them, and we limited it to the sections that matter (MD&A, Risk Factors, Business) instead of the whole 100-page report.
- **Checking numbers, not just words.** In finance a summary with a wrong number is worse than no summary. We added a figure check that confirms every number in a summary appears in the source and lists key figures that were left out. ROUGE can't catch this.
- **Being honest about which engine ran.** When the neural model fails, the app falls back to copying sentences. Originally the app said so in a small grey caption while the sidebar implied a GPU-powered neural run. We made the fallback a clear warning that shows the actual error.
- **Peer-review changes we chose to act on:** a URL box for SEC EDGAR links, the dataset and row pickers grouped together, random-N batch testing, a high-contrast theme, and plainer wording (no "&", no long technical IDs).
- [EDIT: add or remove items so this list only claims ideas that were really yours.]

---

### Where Antigravity excelled

- **Speed to a working prototype.** It generated a two-mode Streamlit app, dataset loaders, presets, and the evaluation dashboard in [X hours / one session], work that would have taken us days by hand.
- **Built-in resilience.** It added a pure-Python ROUGE implementation and an offline extractive fallback on its own initiative, so the app never shows a blank screen even when a library or model is missing.
- **Clean module structure.** Separate files for the summarizer, metrics, data loading, and sample data made later fixes easy to find and contain.

---

### Where Antigravity struggled (and how we stepped in)

- **Hard-coded hardware claims.** The sidebar always said "GPU Detected: NVIDIA GeForce GTX 1650", copied from our laptop, even on Hugging Face's CPU-only servers. *Fix:* the app now reports the hardware it is actually running on.
- **A silent failure that looked like success.** Model loading errors were swallowed, so the app quietly used the backup method and labeled it "TextRank" even though it isn't TextRank. *Fix:* errors are now shown in a visible warning, and the model is loaded in a way that doesn't depend on a fragile library shortcut.
- **A control that did nothing.** The length slider had no effect in the backup method, which always returned three sentences. Reviewers noticed the summaries were identical at every setting. *Fix:* both engines now follow a word target.
- **Invented or inconsistent facts in the sample data.** One NVIDIA preset said gross margin rose 1,120 basis points and another said 1,580. Only the second matches 56.9% → 72.7%. A Microsoft sample described "300 data center regions" when Microsoft reports 300+ data centers across 60+ regions. *Fix:* we corrected both. We now describe the bundled filings as illustrative excerpts, not verbatim filings.
- **Overclaiming.** Text called four curated rows a "gold-standard" benchmark and scored uploads against placeholder reference text such as "User-supplied 10-K text." *Fix:* the wording is toned down, and ROUGE is skipped when no real human summary exists.
- [EDIT: add any loops you hit in Antigravity, such as the same error being "fixed" repeatedly, deployment build failures, or dependency conflicts.]

---

### Why we claim ownership

The AI wrote most of the first draft of the code. The product is still ours, because the decisions that make it useful were ours:

- **Domain framing.** We chose the audience (analysts and executives), the documents (10-K/10-Q sections), and what "good" means here (correct figures, not just fluent text).
- **Testing.** We tried to break the app with empty input, very short text, long filings, and every slider setting. We compared outputs against human summaries, and that is how we found the dead slider and the silent fallback.
- **Security and reliability review.** Filing text is escaped before it is displayed, so a document can't inject HTML into the page. Web requests have timeouts and identify themselves as the SEC requires. Uploads are capped. We still need to fix one item: the SEC API token is sent in the URL. [EDIT: remove this sentence if you fix it.]
- **Architecture.** We chose to keep an extractive fallback (it can't invent numbers) next to a neural model (it reads better). Long filings are split into pieces sized to the model's 1,024-token limit and then recombined. Benchmarking is a separate mode, so quality claims can be checked.
- **Candor.** We used Antigravity for the build and Claude to help diagnose and implement the peer-review fixes. [EDIT: keep or adjust.] We reviewed, tested, and are accountable for every change.

**Bottom line:** this is a screening tool for a first pass through long filings. It does not replace reading the filing or an analyst's judgment.
