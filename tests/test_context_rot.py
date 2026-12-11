"""Pytest suite verifying Context-Rot-Lab dataset balance, depth decay, and ContextTrim."""

from context_rot_lab.engine import BUDGET_LEVELS, POSITION_BANDS, build_dataset, evaluate_all


def test_dataset_coverage_and_balance() -> None:
    docs, queries = build_dataset()
    assert len(docs) == 36
    assert len(queries) == 40
    per_band = {b: sum(1 for q in queries if q.position_band == b) for b in POSITION_BANDS}
    assert all(count == 8 for count in per_band.values())


def test_full_dump_suffers_deep_middle_rot_at_max_budget() -> None:
    results = evaluate_all()
    max_b = str(BUDGET_LEVELS[-1])
    bands = results["strategies"]["full_dump"]["budgets"][max_b]["band_accuracy_pct"]
    assert bands["start"] > bands["deep_mid"] + 20.0
    assert bands["end"] > bands["deep_mid"] + 20.0


def test_context_trim_outperforms_alternatives_with_huge_token_savings() -> None:
    results = evaluate_all()
    full_max = results["strategies"]["full_dump"]["at_max_budget"]
    trunc_max = results["strategies"]["prefix_truncate"]["at_max_budget"]
    bm25_max = results["strategies"]["bm25_topk"]["at_max_budget"]
    trim_max = results["strategies"]["context_trim"]["at_max_budget"]

    assert trim_max["expected_accuracy_pct"] > full_max["expected_accuracy_pct"] + 10.0
    assert trim_max["expected_accuracy_pct"] > trunc_max["expected_accuracy_pct"] + 20.0
    assert trim_max["deep_mid_accuracy_pct"] >= 95.0
    assert trim_max["avg_input_tokens"] < bm25_max["avg_input_tokens"]
    assert trim_max["token_savings_pct"] >= 80.0
