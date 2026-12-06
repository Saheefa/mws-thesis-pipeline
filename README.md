# Multiple Weak Supervision (MWS) — Interactive 5-Step Pipeline

Faithful implementation of **Chen, Xiu & Ding (2022)** (*"Multiple weak supervision for short text classification"*, Applied Intelligence) with an interactive Fig. 3 flowchart UI across three datasets:
1. **AG News (Base Paper)** — 4 balanced news-title classes (`World`, `Sports`, `Business`, `Sci/Tech`)
2. **Clickbait** — 2 balanced headline classes (`Non-Clickbait`, `Clickbait`)
3. **HuffPost (Dynamic)** — Naturally imbalanced multi-class headlines with configurable category count (`K = 2..15`), train scale (`Small`, `Medium`, `Large`), and `Dev` size

## Features
- **Live Fig. 3 Pipeline Diagram:** Shows real-time state across `Dev + KB` -> `Step 1 (Knowledge Extraction)` -> `Step 2 (Discrete L_{n×m})` -> `Step 3 (Probabilistic L_{n×k})` -> `Step 4 (DLR Classifier c)` -> `Step 5 (Confusion Matrix M1 & M1 >= M0 / Back to Step 1)`.
- **Selectable Knowledge Extractors:** `LDA`, `TF-IDF`, and `TextRank`.
- **Inspectable Intermediate Matrices:** Preview `L_{n×m}`, `L_{n×k}`, learned Conditional Independent reliability weights, and Imbalance Ratio reduction.
- **Live Classifier Tester & Extractor Comparison:** Test arbitrary short texts with full weak-labeler trace and token-level contributions, or benchmark all 3 extractors side-by-side.

## Run Locally
```bash
.venv\Scripts\streamlit.exe run app.py
```
