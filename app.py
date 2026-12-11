"""Interactive Streamlit explorer for Context-Rot-Lab."""

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from context_rot_lab.engine import STRATEGY_LABELS, evaluate_all  # noqa: E402

st.set_page_config(page_title="Context-Rot-Lab", layout="wide")
st.title("Context-Rot-Lab · LLM Context Window & Pruning Benchmark")
st.caption("Measure how Lost-in-the-Middle decay and prompt bloat affect recall, token cost, and latency.")

results = evaluate_all()
budget = st.select_slider("Runbooks in Context Window", options=results["budget_levels_docs"], value=36)

rows = []
for key, label in STRATEGY_LABELS.items():
    m = results["strategies"][key]["budgets"][str(budget)]
    rows.append(
        {
            "Strategy": label,
            "Avg Input Tokens": m["avg_input_tokens"],
            "Overall Accuracy (%)": m["expected_accuracy_pct"],
            "Deep-Middle Accuracy (%)": m["deep_mid_accuracy_pct"],
            "Fact Retention (%)": m["context_fact_retention"],
            "Est. Cost / 1k Calls ($)": m["cost_per_1k_calls_usd"],
            "Est. Latency (ms)": m["est_latency_ms"],
        }
    )

st.dataframe(rows, use_container_width=True, hide_index=True)

col1, col2 = st.columns(2)
with col1:
    if (ROOT / "assets" / "depth_u_curve.png").exists():
        st.image(str(ROOT / "assets" / "depth_u_curve.png"), caption="Depth U-Curve Recall (36 Runbooks)")
with col2:
    if (ROOT / "assets" / "cost_accuracy_pareto.png").exists():
        st.image(str(ROOT / "assets" / "cost_accuracy_pareto.png"), caption="Token Budget vs Accuracy Frontier")
