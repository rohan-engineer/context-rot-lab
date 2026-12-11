"""Run Context-Rot-Lab benchmarks and render dark-mode plots and social preview."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from context_rot_lab.engine import BUDGET_LEVELS, POSITION_BANDS, evaluate_all  # noqa: E402

ASSETS = ROOT / "assets"
REPORTS = ROOT / "reports"

BG = "#0B1120"
PANEL = "#111A2E"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
GRID = "#22304D"
CYAN = "#38BDF8"
EMERALD = "#10B981"
ROSE = "#F43F5E"
AMBER = "#F59E0B"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(color=GRID, linestyle="--", linewidth=0.8, alpha=0.75)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def plot_depth_u_curve(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.6), facecolor=BG)
    _style_ax(ax)

    max_b = str(BUDGET_LEVELS[-1])
    x = np.arange(len(POSITION_BANDS))
    band_labels = ["Start (0%)", "Early-Mid (25%)", "Deep-Mid (50%)", "Late-Mid (75%)", "End (100%)"]

    series = [
        ("full_dump", "Full Context Dump (36 docs)", ROSE, "-o"),
        ("prefix_truncate", "Naive Edge Truncate (35%)", AMBER, "--s"),
        ("bm25_topk", "BM25 Top-5 Chunks", CYAN, "-.^"),
        ("context_trim", "ContextTrim (BM25 + Prune + Edge Anchor)", EMERALD, "-D"),
    ]
    for key, label, color, fmt in series:
        bands = results["strategies"][key]["budgets"][max_b]["band_accuracy_pct"]
        vals = [bands[b] for b in POSITION_BANDS]
        ax.plot(x, vals, fmt, label=label, color=color, linewidth=2.6, markersize=7)

    ax.set_xticks(x, band_labels)
    ax.set_ylim(-6, 108)
    ax.set_ylabel("Modeled Grounded Recall (%)", color=TEXT, fontsize=11, fontweight="bold")
    ax.set_title(
        "Lost-in-the-Middle Context Rot by Fact Depth (36 Runbooks · 3,828 Tokens)",
        color=TEXT,
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    leg = ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9.5, loc="center", bbox_to_anchor=(0.5, 0.36))
    leg.get_frame().set_alpha(0.95)

    fig.tight_layout()
    fig.savefig(ASSETS / "depth_u_curve.png", dpi=180, facecolor=BG)
    plt.close(fig)


def plot_cost_pareto(results: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.2), facecolor=BG)
    _style_ax(ax1)
    _style_ax(ax2)

    keys = ["full_dump", "prefix_truncate", "bm25_topk", "context_trim"]
    names = ["Full Dump", "Naive Truncate", "BM25 Top-5", "ContextTrim"]
    colors = [ROSE, AMBER, CYAN, EMERALD]

    tokens = [results["strategies"][k]["at_max_budget"]["avg_input_tokens"] for k in keys]
    accs = [results["strategies"][k]["at_max_budget"]["expected_accuracy_pct"] for k in keys]
    mid_accs = [results["strategies"][k]["at_max_budget"]["deep_mid_accuracy_pct"] for k in keys]

    for tok, acc, col, name in zip(tokens, accs, colors, names):
        ax1.scatter([tok], [acc], color=col, s=180, edgecolors=TEXT, linewidth=1.2, zorder=4)
        offset_x = -260 if tok > 3000 else 160
        offset_y = -4.5 if name == "BM25 Top-5" else 2.2
        ax1.annotate(
            f"{name}\n({tok:.0f} tok, {acc:.1f}%)",
            (tok, acc),
            xytext=(tok + offset_x, acc + offset_y),
            color=TEXT,
            fontsize=8.8,
            fontweight="bold",
        )

    ax1.set_xlim(-300, max(tokens) * 1.16)
    ax1.set_ylim(25, 108)
    ax1.set_xlabel("Avg Input Tokens per Request", color=TEXT, fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Overall Recall Accuracy (%)", color=TEXT, fontsize=10.5, fontweight="bold")
    ax1.set_title("Token Cost vs Overall Accuracy Frontier", color=TEXT, fontsize=12, fontweight="bold", pad=12)

    x = np.arange(len(names))
    bars = ax2.bar(x, mid_accs, color=colors, edgecolor=GRID, width=0.56)
    for bar, val in zip(bars, mid_accs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=10,
            fontweight="bold",
        )
    ax2.set_xticks(x, names, rotation=15)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Deep-Middle (50% Depth) Recall (%)", color=TEXT, fontsize=10.5, fontweight="bold")
    ax2.set_title("Deep-Middle Fact Survival (Max Window)", color=TEXT, fontsize=12, fontweight="bold", pad=12)

    fig.tight_layout()
    fig.savefig(ASSETS / "cost_accuracy_pareto.png", dpi=180, facecolor=BG)
    plt.close(fig)


def plot_social_preview(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(12.8, 6.4), facecolor=BG)
    ax.set_facecolor(BG)
    ax.axis("off")

    full_max = results["strategies"]["full_dump"]["at_max_budget"]
    trim_max = results["strategies"]["context_trim"]["at_max_budget"]

    fig.text(0.06, 0.86, "CONTEXT-ROT-LAB · LLM CONTEXT BUDGET BENCHMARK", color=CYAN, fontsize=14, fontweight="bold")
    fig.text(
        0.06,
        0.74,
        "Stuffing More Docs Cuts Middle Accuracy & Burns Tokens",
        color=TEXT,
        fontsize=24,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.65,
        "Comparing Full Context Dumps vs Naive Truncation vs BM25 + Edge-Anchor ContextTrim (36 Runbooks · 40 Queries)",
        color=MUTED,
        fontsize=12.5,
    )

    kpis = [
        ("Full Dump Deep-Mid", f"{full_max['deep_mid_accuracy_pct']:.1f}%", ROSE),
        ("ContextTrim Deep-Mid", f"{trim_max['deep_mid_accuracy_pct']:.1f}%", EMERALD),
        ("Avg Tokens / Call", f"{full_max['avg_input_tokens']:.0f} -> {trim_max['avg_input_tokens']:.0f}", CYAN),
        ("Token Savings", f"-{trim_max['token_savings_pct']:.1f}%", AMBER),
    ]
    for idx, (label, val, col) in enumerate(kpis):
        left = 0.06 + idx * 0.23
        rect = plt.Rectangle((left, 0.24), 0.20, 0.30, transform=fig.transFigure, facecolor=PANEL, edgecolor=col, linewidth=2.2)
        fig.add_artist(rect)
        fig.text(left + 0.015, 0.46, label, color=MUTED, fontsize=11, fontweight="bold")
        fig.text(left + 0.015, 0.33, val, color=col, fontsize=20, fontweight="bold")

    fig.text(0.06, 0.11, "github.com/rohan-engineer/context-rot-lab  ·  Offline Deterministic · Streamlit + Pytest Verified", color=MUTED, fontsize=11.5)
    fig.savefig(ASSETS / "social_preview.png", dpi=100, facecolor=BG)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    results = evaluate_all()
    (REPORTS / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_depth_u_curve(results)
    plot_cost_pareto(results)
    plot_social_preview(results)
    for key, sdata in results["strategies"].items():
        m = sdata["at_max_budget"]
        print(
            f"{key}: tokens={m['avg_input_tokens']}, acc={m['expected_accuracy_pct']}%, "
            f"deep_mid={m['deep_mid_accuracy_pct']}%, savings={m['token_savings_pct']}%, "
            f"cost_1k=${m['cost_per_1k_calls_usd']}, latency={m['est_latency_ms']}ms"
        )


if __name__ == "__main__":
    main()
