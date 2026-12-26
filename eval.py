"""
Retrieval & latency evaluation script for Fanite.

Compares dense-only (FAISS), lexical-only (BM25), and hybrid (BM25 + FAISS via RRF)
retrieval on a reproducible synthetic query benchmark built from cleaned_arxiv_papers.csv,
plus runs the 5 qualitative benchmark queries from README.md.

Usage:
    python eval.py --data-dir ./data --num-queries 100 --k 5
"""

import argparse
import math
import os
import re
import time
import numpy as np
from src.search import ArxivSearchEngine


SPOT_CHECK_QUERIES = [
    "What are recent transformer architectures for NLP?",
    "Find papers on diffusion models.",
    "Summarize reinforcement learning papers for robotics.",
    "What keywords appear in graph neural network research?",
    "Compare BERT and RoBERTa papers.",
]


def recall_at_k(retrieved_titles, target_title, k):
    """Return 1.0 if target_title appears in the top-k retrieved titles, else 0.0."""
    return 1.0 if target_title in retrieved_titles[:k] else 0.0


def reciprocal_rank(retrieved_titles, target_title, k):
    """Return 1/rank (1-indexed) if target_title is in top-k, else 0.0."""
    for rank, title in enumerate(retrieved_titles[:k], start=1):
        if title == target_title:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_titles, target_title, k):
    """Binary-relevance NDCG@k for a single target paper."""
    for rank, title in enumerate(retrieved_titles[:k], start=1):
        if title == target_title:
            return 1.0 / math.log2(rank + 1)
    return 0.0


def build_eval_pairs(df, num_queries=100, seed=42):
    """
    Create reproducible (query, target_title) pairs from sampled corpus rows.
    Uses key terms from the abstract + partial title keywords to simulate realistic
    keyword/paraphrase retrieval queries without leaking the entire verbatim title.
    """
    rng = np.random.default_rng(seed)
    sample_size = min(num_queries, len(df))
    indices = rng.choice(len(df), size=sample_size, replace=False)

    pairs = []
    for idx in indices:
        row = df.iloc[int(idx)]
        title = str(row["title"]).strip()
        abstract = str(row["abstract"]).strip()

        # Extract informative tokens from title + first sentence of abstract
        title_words = re.findall(r"[A-Za-z0-9\-]{3,}", title)
        first_sentence = abstract.split(".")[0]
        abs_words = re.findall(r"[A-Za-z0-9\-]{4,}", first_sentence)

        # Build a natural partial query combining select title & abstract keywords
        query_tokens = title_words[:3] + abs_words[:5]
        query = " ".join(query_tokens) if query_tokens else title
        pairs.append((query, title))
    return pairs


def evaluate_mode(searcher, eval_pairs, mode, k=5):
    """Evaluate Recall@1, Recall@k, MRR@k, NDCG@k, and average latency for one mode."""
    r1_scores, rk_scores, mrr_scores, ndcg_scores, latencies = [], [], [], [], []

    for query, target_title in eval_pairs:
        t0 = time.perf_counter()
        results = searcher.search(query, k=k, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        titles = [r["title"] for r in results]
        r1_scores.append(recall_at_k(titles, target_title, 1))
        rk_scores.append(recall_at_k(titles, target_title, k))
        mrr_scores.append(reciprocal_rank(titles, target_title, k))
        ndcg_scores.append(ndcg_at_k(titles, target_title, k))

    return {
        "mode": mode,
        "recall@1": float(np.mean(r1_scores)),
        f"recall@{k}": float(np.mean(rk_scores)),
        f"mrr@{k}": float(np.mean(mrr_scores)),
        f"ndcg@{k}": float(np.mean(ndcg_scores)),
        "avg_latency_ms": float(np.mean(latencies)),
    }


def run_spot_checks(searcher, k=1):
    """Compare dense vs. hybrid top results on the 5 README benchmark queries."""
    print("\n=== Spot-Check Comparison (Dense vs. Hybrid RRF) ===")
    for q in SPOT_CHECK_QUERIES:
        dense_res = searcher.search(q, k=k, mode="dense")[0]
        hybrid_res = searcher.search(q, k=k, mode="hybrid")[0]
        print(f"\nQuery: {q}")
        print(
            f"  [Dense]  score={dense_res['score']:.4f} | {dense_res['title']}"
        )
        print(
            f"  [Hybrid] rrf={hybrid_res['score']:.4f} "
            f"(dense={hybrid_res.get('dense_score', 0.0) or 0.0:.4f}, "
            f"bm25={hybrid_res.get('bm25_score', 0.0) or 0.0:.4f}) | {hybrid_res['title']}"
        )


def main():
    parser = argparse.ArgumentParser(description="Evaluate Fanite retrieval modes.")
    parser.add_argument("--data-dir", default="./data", help="Path to cached data folder.")
    parser.add_argument("--num-queries", type=int, default=100, help="Number of eval queries.")
    parser.add_argument("--k", type=int, default=5, help="Cutoff k for Recall@k / MRR@k.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    csv_path = os.path.join(args.data_dir, "cleaned_arxiv_papers.csv")
    idx_path = os.path.join(args.data_dir, "paper_faiss.index")
    if not (os.path.exists(csv_path) and os.path.exists(idx_path)):
        print(
            f"Missing cached data artifacts in '{args.data_dir}'.\n"
            "Run notebooks/EDA.ipynb and notebooks/Search_Engine.ipynb first to generate them."
        )
        return

    searcher = ArxivSearchEngine(data_dir=args.data_dir, use_hybrid=True)
    eval_pairs = build_eval_pairs(searcher.df, num_queries=args.num_queries, seed=args.seed)

    print(f"\n=== Retrieval Evaluation ({len(eval_pairs)} queries, k={args.k}) ===")
    for mode in ("dense", "bm25", "hybrid"):
        metrics = evaluate_mode(searcher, eval_pairs, mode=mode, k=args.k)
        print(
            f"{metrics['mode']:>6} | "
            f"Recall@1: {metrics['recall@1']:.3f} | "
            f"Recall@{args.k}: {metrics[f'recall@{args.k}']:.3f} | "
            f"MRR@{args.k}: {metrics[f'mrr@{args.k}']:.3f} | "
            f"NDCG@{args.k}: {metrics[f'ndcg@{args.k}']:.3f} | "
            f"Avg Latency: {metrics['avg_latency_ms']:.2f} ms"
        )

    run_spot_checks(searcher, k=1)


if __name__ == "__main__":
    main()
