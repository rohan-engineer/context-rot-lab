"""Deterministic multi-document benchmark modeling context bloat and edge-anchor pruning.

This offline evaluation harness constructs synthetic engineering runbook sections with
known ground-truth facts embedded at controlled normalized context depths (0% = start,
50% = deep middle, 100% = end) and measures token usage, retrieval accuracy, and modeled
reader recall under empirical U-shaped position attention decay.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from statistics import mean

TOKEN_RE = re.compile(r"[a-z0-9]+")

BUDGET_LEVELS = (8, 16, 24, 36)  # number of context documents (~180 tokens each)
POSITION_BANDS = ("start", "early_mid", "deep_mid", "late_mid", "end")
STRATEGY_LABELS = {
    "full_dump": "Full Context Dump (Unpruned)",
    "prefix_truncate": "Naive Prefix Truncate (35%)",
    "bm25_topk": "BM25 Top-K Chunks",
    "context_trim": "ContextTrim (BM25 + Sentence Prune + Edge Anchor)",
}

# Representative cost & latency anchors for comparison (USD per 1M input tokens)
INPUT_USD_PER_1M = 2.50
MS_PER_1K_TOKENS = 42.0
BASE_OVERHEAD_MS = 180.0


@dataclass(frozen=True)
class DocumentSection:
    """Single runbook section containing core facts plus verbose operational filler."""

    doc_id: str
    topic: str
    sentences: tuple[str, ...]
    fact_sentence_idx: int
    token_count: int


@dataclass(frozen=True)
class QueryCase:
    """Benchmark question targeting a specific section's unique factual parameter."""

    query_id: str
    target_doc_id: str
    question: str
    expected_token: str
    position_band: str


def tokenize(text: str) -> list[str]:
    """Return lowercase alphanumeric tokens."""
    return TOKEN_RE.findall(text.lower())


def build_dataset() -> tuple[list[DocumentSection], list[QueryCase]]:
    """Build 36 distinct runbooks and 40 balanced QA cases across all 5 depth bands."""
    specs = [
        ("auth-gateway", "OAuth token rotation", "refresh lease expires after 900 seconds in vault"),
        ("stripe-billing", "Webhook retry policy", "backoff ceiling pauses at 720 seconds between attempts"),
        ("redis-cluster", "Eviction safeguard", "allkeys-lfu reserve triggers at 82 percent heap"),
        ("kafka-ingest", "Consumer lag budget", "partition rebalance timeout defaults to 45 seconds"),
        ("postgres-primary", "Connection pool cap", "pgbouncer session pool limits at 160 sockets"),
        ("cdn-edge", "Stale-while-revalidate", "surrogate cache header ttl equals 300 seconds"),
        ("grpc-mesh", "Circuit trip ratio", "envoy outlier detector ejects at 15 percent 5xx"),
        ("s3-lifecycle", "Glacier transition rule", "cold parquet objects migrate after 90 days"),
        ("search-index", "Shard merge throttle", "segment compaction limits disk write to 120 mbps"),
        ("ml-feature-store", "Online store TTL", "user velocity counters expire after 48 hours"),
        ("ci-runner", "Ephemeral cache prune", "docker buildkit layer gc keeps 24 gigabytes"),
        ("k8s-scheduler", "Pod disruption budget", "rolling drain preserves minimum 3 replicas"),
        ("vault-kms", "Root key rotation", "transit encryption rewraps keys every 30 days"),
        ("clickhouse-analytics", "Async insert flush", "batch collector flushes buffer every 250 milliseconds"),
        ("dns-resolver", "Negative cache hold", "nxdomain responses cache locally for 60 seconds"),
        ("rate-limiter", "Token bucket burst", "tenant api gateway allows burst 1200 requests"),
        ("email-relay", "DKIM key length", "outbound signer enforces 2048 bit rsa keys"),
        ("otel-collector", "Tail sampling wait", "trace assembler holds spans for 15 seconds"),
        ("alert-router", "Pager escalation delay", "unacked sev1 pages escalate after 5 minutes"),
        ("gpu-inference", "Dynamic batch window", "triton scheduler accumulates requests for 12 milliseconds"),
        ("vector-db", "HNSW index construction", "ef_construction builds graph using 128 neighbors"),
        ("etl-airflow", "Sensor poke interval", "upstream warehouse sensor polls every 180 seconds"),
        ("tls-terminator", "Session ticket lifetime", "nginx ssl ticket rotates every 12 hours"),
        ("webhook-signer", "Replay guard window", "hmac timestamp tolerance rejects drift over 300 seconds"),
        ("blob-uploader", "Multipart part threshold", "chunked upload activates above 64 megabytes"),
        ("audit-trail", "Immutable WORM lock", "compliance bucket retains logs for 7 years"),
        ("feature-flags", "SDK streaming poll", "fallback config polling runs every 45 seconds"),
        ("secret-scanner", "Pre-receive entropy gate", "git hook blocks tokens exceeding 4.2 shannon entropy"),
        ("load-balancer", "Health probe cadence", "alb deregistration drains connections over 30 seconds"),
        ("session-store", "Idle cookie expiry", "sliding browser session expires after 20 minutes"),
        ("dead-letter-queue", "Poison message move", "sqs redrive moves event after 4 failures"),
        ("schema-registry", "Avro compatibility mode", "topic evolution enforces backward transitive checks"),
        ("canary-deploy", "Bake error threshold", "argo rollout aborts if error rate exceeds 2.5 percent"),
        ("backup-cron", "Snapshot retention", "hourly pgbackrest deltas retain for 14 days"),
        ("iam-broker", "STS role duration", "assumed ci deploy session caps at 3600 seconds"),
        ("grafana-dash", "Query downsample point", "metrics older than 60 days downsample to 5m"),
    ]

    filler_a = (
        "Standard maintenance checklists recommend inspecting staging telemetry logs, "
        "verifying team runbook ownership tags, and confirming quarterly audit approvals "
        "before promoting infrastructure defaults across production regions."
    )
    filler_b = (
        "When operators review historical incident timelines, routine health checks, "
        "environment labels, deployment commit hashes, and release sign-off timestamps "
        "are archived alongside monthly operational reviews for compliance traceability."
    )
    filler_c = (
        "Additional background notes describe cross-region failover drills, dashboard "
        "naming conventions, escalation Slack channels, and legacy migration reminders "
        "shared during weekly platform reliability sync meetings."
    )

    docs: list[DocumentSection] = []
    for doc_id, topic, fact in specs:
        s0 = f"[{doc_id}] Runbook scope covers {topic} operations and team change controls."
        s1 = filler_a
        s2 = f"Critical parameter for {doc_id} ({topic}): {fact}."
        s3 = filler_b
        s4 = filler_c
        sents = (s0, s1, s2, s3, s4)
        tokens = sum(len(tokenize(s)) for s in sents)
        docs.append(
            DocumentSection(
                doc_id=doc_id,
                topic=topic,
                sentences=sents,
                fact_sentence_idx=2,
                token_count=tokens,
            )
        )

    # 40 queries evenly distributed across 5 depth bands (8 per band)
    band_targets = [
        ("start", docs[0:8]),
        ("early_mid", docs[8:16]),
        ("deep_mid", docs[14:22]),
        ("late_mid", docs[22:30]),
        ("end", docs[28:36]),
    ]
    queries: list[QueryCase] = []
    q_num = 1
    for band, subset in band_targets:
        for d in subset:
            fact_tokens = tokenize(d.sentences[d.fact_sentence_idx])
            numeric_tokens = [tok for tok in fact_tokens if any(ch.isdigit() for ch in tok)]
            expected = numeric_tokens[-1] if numeric_tokens else fact_tokens[-1]
            queries.append(
                QueryCase(
                    query_id=f"Q{q_num:02d}",
                    target_doc_id=d.doc_id,
                    question=f"What numeric policy parameter is configured for {d.doc_id} {d.topic}?",
                    expected_token=expected,
                    position_band=band,
                )
            )
            q_num += 1

    return docs, queries


def _idf_table(corpus_texts: list[str]) -> dict[str, float]:
    n = len(corpus_texts)
    df: Counter[str] = Counter()
    for text in corpus_texts:
        df.update(set(tokenize(text)))
    return {term: math.log((n + 1.0) / (count + 0.5)) + 1.0 for term, count in df.items()}


def score_bm25(query: str, chunks: list[str], idf: dict[str, float] | None = None) -> list[float]:
    """Compute Okapi BM25 scores for a query against a list of text chunks."""
    if not chunks:
        return []
    q_terms = tokenize(query)
    doc_tokens = [tokenize(c) for c in chunks]
    avgdl = mean(len(t) for t in doc_tokens) or 1.0
    local_idf = idf if idf is not None else _idf_table(chunks)
    k1, b = 1.5, 0.75

    scores: list[float] = []
    for toks in doc_tokens:
        tf = Counter(toks)
        dl = len(toks) or 1
        s = 0.0
        for term in q_terms:
            if term not in tf:
                continue
            f = tf[term]
            w = local_idf.get(term, 1.0)
            s += w * ((f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl)))
        scores.append(s)
    return scores


def _lost_in_middle_attention(norm_pos: float, total_tokens: int) -> float:
    """Empirical U-shaped reader recall probability by normalized position and context bloat.

    At short contexts (~1,200 tokens), middle recall stays high (~0.95). Under heavy context
    bloat (5,000+ tokens), normalized middle positions [0.35..0.65] suffer steep drop-off,
    matching published Lost-in-the-Middle behavior while edge positions stay anchored.
    """
    bloat = max(0.0, min(1.0, (total_tokens - 1100.0) / 5000.0))
    middle_dip = math.exp(-((norm_pos - 0.5) ** 2) / (2.0 * (0.21 ** 2)))
    recency_bias = 0.04 if norm_pos >= 0.8 else (0.02 if norm_pos <= 0.2 else 0.0)
    prob = 0.99 - (0.04 * bloat) - (0.44 * bloat * middle_dip) + recency_bias
    return max(0.35, min(0.995, prob))


def _order_context_window(
    docs: list[DocumentSection],
    target_doc_id: str,
    band: str,
    budget_docs: int,
) -> list[DocumentSection]:
    """Arrange `budget_docs` sections placing target_doc at the requested normalized depth."""
    target = next(d for d in docs if d.doc_id == target_doc_id)
    others = [d for d in docs if d.doc_id != target_doc_id][: max(0, budget_docs - 1)]
    n = len(others) + 1
    band_index = {
        "start": 0,
        "early_mid": max(1, int(round(0.25 * (n - 1)))),
        "deep_mid": max(1, int(round(0.50 * (n - 1)))),
        "late_mid": max(1, int(round(0.75 * (n - 1)))),
        "end": n - 1,
    }[band]
    window = list(others)
    window.insert(min(band_index, len(window)), target)
    return window


def _apply_strategy(
    strategy: str,
    window: list[DocumentSection],
    query: QueryCase,
) -> tuple[list[tuple[str, str]], int]:
    """Package `window` into `(doc_id, text)` items under the chosen context strategy."""
    full_texts = [" ".join(d.sentences) for d in window]
    if strategy == "full_dump":
        items = [(d.doc_id, txt) for d, txt in zip(window, full_texts)]
    elif strategy == "prefix_truncate":
        keep = max(3, int(round(0.35 * len(window))))
        edge_head = max(1, keep // 2)
        selected = window[:edge_head] + window[-(keep - edge_head) :]
        items = [(d.doc_id, " ".join(d.sentences)) for d in selected]
    elif strategy == "bm25_topk":
        scores = score_bm25(query.question, full_texts)
        ranked = sorted(zip(scores, window, full_texts), key=lambda x: x[0], reverse=True)[:5]
        items = [(d.doc_id, txt) for _, d, txt in ranked]
    elif strategy == "context_trim":
        scores = score_bm25(query.question, full_texts)
        top_docs = [d for _, d in sorted(zip(scores, window), key=lambda x: x[0], reverse=True)[:4]]
        # Sentence-level extractive pruning within top-4 chunks + edge-anchor ordering
        q_idf = _idf_table([s for d in top_docs for s in d.sentences])
        kept_blocks: list[tuple[float, str, str]] = []
        for d in top_docs:
            s_scores = score_bm25(query.question, list(d.sentences), idf=q_idf)
            best_indices = sorted(
                sorted(range(len(d.sentences)), key=lambda i: s_scores[i], reverse=True)[:2]
            )
            snippet = " ".join(d.sentences[i] for i in best_indices)
            kept_blocks.append((max(s_scores), d.doc_id, snippet))
        # Edge-Anchor ordering: #1 highest-scoring block at position 0, #2 at end, rest inside
        kept_blocks.sort(key=lambda x: x[0], reverse=True)
        if len(kept_blocks) >= 2:
            reordered = [kept_blocks[0], *kept_blocks[2:], kept_blocks[1]]
        else:
            reordered = kept_blocks
        items = [(doc_id, txt) for _, doc_id, txt in reordered]
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    total_tokens = sum(len(tokenize(txt)) for _, txt in items)
    return items, total_tokens


def evaluate_all() -> dict:
    """Run the full deterministic benchmark across all budgets, depths, and strategies."""
    docs, queries = build_dataset()

    by_strategy: dict[str, dict] = {}
    for strategy in STRATEGY_LABELS:
        budget_results = {}
        for budget in BUDGET_LEVELS:
            band_scores: dict[str, list[float]] = {b: [] for b in POSITION_BANDS}
            token_counts: list[int] = []
            exact_contains: list[float] = []

            for q in queries:
                window = _order_context_window(docs, q.target_doc_id, q.position_band, budget)
                items, tok_count = _apply_strategy(strategy, window, q)
                token_counts.append(tok_count)

                # Check if target fact survived into packaged context and where it landed
                target_idx = None
                for idx, (doc_id, txt) in enumerate(items):
                    if doc_id == q.target_doc_id and q.expected_token in tokenize(txt):
                        target_idx = idx
                        break

                if target_idx is None:
                    recall_prob = 0.0
                    exact_contains.append(0.0)
                else:
                    norm_pos = 0.0 if len(items) <= 1 else target_idx / (len(items) - 1)
                    recall_prob = _lost_in_middle_attention(norm_pos, tok_count)
                    exact_contains.append(1.0)
                band_scores[q.position_band].append(recall_prob)

            avg_tokens = mean(token_counts)
            overall_acc = mean(s for vals in band_scores.values() for s in vals)
            budget_results[str(budget)] = {
                "docs_in_window": budget,
                "avg_input_tokens": round(avg_tokens, 1),
                "context_fact_retention": round(100.0 * mean(exact_contains), 2),
                "expected_accuracy_pct": round(100.0 * overall_acc, 2),
                "deep_mid_accuracy_pct": round(100.0 * mean(band_scores["deep_mid"]), 2),
                "band_accuracy_pct": {
                    b: round(100.0 * mean(vals), 2) for b, vals in band_scores.items()
                },
                "cost_per_1k_calls_usd": round(avg_tokens * 1000.0 * INPUT_USD_PER_1M / 1_000_000.0, 3),
                "est_latency_ms": round(BASE_OVERHEAD_MS + (avg_tokens / 1000.0) * MS_PER_1K_TOKENS, 1),
            }

        max_b = str(BUDGET_LEVELS[-1])
        by_strategy[strategy] = {
            "label": STRATEGY_LABELS[strategy],
            "budgets": budget_results,
            "at_max_budget": budget_results[max_b],
        }

    # Add token savings percentage relative to full_dump at max budget
    full_tokens_max = by_strategy["full_dump"]["at_max_budget"]["avg_input_tokens"]
    for sdata in by_strategy.values():
        cur_tok = sdata["at_max_budget"]["avg_input_tokens"]
        sdata["at_max_budget"]["token_savings_pct"] = round(
            100.0 * (1.0 - (cur_tok / full_tokens_max)), 2
        )

    return {
        "num_docs": len(docs),
        "num_queries": len(queries),
        "budget_levels_docs": list(BUDGET_LEVELS),
        "position_bands": list(POSITION_BANDS),
        "strategies": by_strategy,
    }
