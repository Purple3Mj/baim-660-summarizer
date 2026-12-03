## About This Build

**Team:** Mya Lipscomb and Elizabeth Burnham · BAIM 660, Western New England University · December 2026

This app summarizes long SEC filings and business reports, then checks its own output against human-written summaries. It was built with AI assistance, mainly the Antigravity agentic IDE. This page explains what we decided, what the AI did, and where we had to step in.

---

### Time Investment

About **11 hours** in total: roughly 5 for Mya and 6 for Elizabeth.

| Phase | Hours |
| :--- | :--- |
| Choosing the problem and planning the two modes | 2 |
| First build with Antigravity | 3 |
| Deploying to Hugging Face Spaces and fixing build errors | 3 |
| Testing, peer review, and the revision round | 3 |

---

### Our Best Ideas (Human Judgment, Not AI Defaults)

- **The domain.** We focused on 10-k fillings because this is the information that most people even accountants focus on when reviewing and understanding a company because it provides a holistic review of a companies financial standing. 
- **Peer-review changes we chose to act on:** When going through feedbeck we felt the URL would really improve our app, so we decdied that feedback and implemnt it within our project
- **Design:** We picked certain colors to make sure it's easier to read the summarizer and make the app more aesthetically pleasing. 

---

### Where Antigravity Excelled

- **Speed to a working prototype.** Antigravity worked extremely fast by taking our idea and dataset and turning into a usable app. 
- **Clean module structure:** Antigravity made different files that allowed us to make changes to the app efficiently.
- **Responsiveness:** Antigravity was able to take our comments and implement them within our code. It was very responsive in the changes we wanted to make and had good interpretations. 
---

### Where Antigravity Struggled (And How We Stepped In)

- **Errors:** Errors weren't often but when they did occur, they weren't clear, so it took time to understand the error and fix it. We updated the code to tell when there is an error and also made the error aware to Antigravity so we could the tips to fix it. 
- **A control that did nothing.** The length slider did not have much of an effect on the actual length of the text, and we fixed to make sure it actually worked.
- **Aunthethification Check:** The app would sometime hallucinate figures from the data, so now the app actually verifies the data is actually there. 
---

### Why We Claim Ownership

The AI wrote most of the first draft of the code. The product is still ours, because the decisions that make it useful were ours:

- **Domain framing.** We decided which filling to use, the complexities of the summaries', and how the AI overall functioned within the app.
- **Testing.** We tested the app with good and fulcty data to test the Antigrivaty code and see where the appl fails. Then we fixed any aspects of the app that failed testing.
- **Review and Changes:** We reviewed the peer feedback and determined what should or shouldn't be included based on the feedback we received. We decdied what changes to implement rather than the AI deciding this for us. 


