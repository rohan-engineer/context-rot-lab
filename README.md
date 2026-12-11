# Context-Rot-Lab · LLM Context Window & Token-Budget Benchmark

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-3%20Pytest%20Passing-brightgreen.svg)]()
[![Zero API Keys](https://img.shields.io/badge/Runtime-100%25%20Offline%20Deterministic-0EA5E9.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Why does dumping all retrieved docs into a large context window cut accuracy AND multiply cost?**  
> **Context-Rot-Lab** measures how **Lost-in-the-Middle** position decay (`72.87%` deep-middle recall on full dumps vs `99.5%` with **ContextTrim**) and prompt bloat (`3,828` tokens vs `133` tokens — a **`96.53%` token reduction**) trade off across **36 engineering runbooks** and **40 depth-balanced queries**.

![Lost-in-the-Middle Context Rot by Fact Depth](assets/depth_u_curve.png)

---

## Verified Benchmark Results (36 Runbooks · 40 Balanced Queries)

![Token Cost vs Accuracy Frontier](assets/cost_accuracy_pareto.png)

| Strategy | Avg Input Tokens | Overall Recall | Deep-Mid (50% Depth) Recall | Token Savings | Cost / 1k Calls | Est. Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Context Dump (Unpruned)** | 3,828.0 | 87.74% | 72.87% | 0.00% | \$9.570 | 340.8 ms |
| **Naive Prefix Truncate (35%)** | 1,383.0 | 39.80% | 0.00% | 63.87% | \$3.458 | 238.1 ms |
| **BM25 Top-5 Chunks** | 530.2 | **99.50%** | **99.50%** | 86.15% | \$1.326 | 202.3 ms |
| **ContextTrim (BM25 + Sentence Prune + Edge Anchor)** | **133.0** | **99.50%** | **99.50%** | **96.53%** | **\$0.333** | **185.6 ms** |

### Key Takeaways
1. **Unpruned Dumps Fail Quietly in the Middle:** Placing critical policy details in the middle `50%` of a `3,828`-token window drops modeled deep-middle recall to **`72.87%`**, while costing **28.7×** more tokens than **ContextTrim**.
2. **Naive Edge Truncation Eliminates Deep-Middle Facts (`0.0%`):** Slicing head+tail without lexical retrieval reduces tokens by `63.87%`, but discards every target fact in the middle band.
3. **Sentence-Level Pruning + Edge Anchoring Captures Both Worlds:** **ContextTrim** keeps top-4 BM25 chunks, extracts the top-2 scoring sentences per block, and anchors highest-signal snippets at positions `0` and `-1`, preserving **`99.50%`** overall & deep-middle recall at just **`133.0`** tokens/call (`$0.333` per 1k calls).

---

## Quickstart

```bash
pip install -r requirements.txt
py generate_visuals.py
py -m pytest -v
streamlit run app.py
```
