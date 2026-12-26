import os
import re
import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


class ArxivSearchEngine:
    """Semantic + lexical hybrid search engine over cleaned ArXiv papers."""

    def __init__(self, data_dir="../data", use_hybrid=True):
        print("Initializing Search Engine...")

        # 1. Load the cleaned metadata dataset
        self.df = pd.read_csv(f"{data_dir}/cleaned_arxiv_papers.csv")

        # 2. Load the bi-encoder embedding model
        print("Loading Sentence Transformer model...")
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        # 3. Load the FAISS Index
        index_path = f"{data_dir}/paper_faiss.index"
        print("Loading FAISS index...")
        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
        else:
            raise FileNotFoundError(
                f"FAISS index not found at {index_path}. Run your EDA/Search notebook first."
            )

        # 4. Build in-memory BM25 index for exact keyword/acronym matching
        self.use_hybrid = use_hybrid
        self.bm25 = None
        if self.use_hybrid:
            print("Building BM25 lexical index...")
            corpus_texts = (
                self.df["title"].fillna("") + " " + self.df["abstract"].fillna("")
            ).tolist()
            tokenized_corpus = [self._tokenize(text) for text in corpus_texts]
            self.bm25 = BM25Okapi(tokenized_corpus)

        print("Search Engine Ready!")

    @staticmethod
    def _tokenize(text):
        """Lowercase alphanumeric tokenization for BM25 lexical matching."""
        return re.findall(r"\w+", str(text).lower())

    def _dense_search(self, query, k):
        """Return top-k (row_idx, cosine_similarity) pairs from FAISS IndexFlatIP."""
        query_embedding = self.model.encode([query])
        faiss.normalize_L2(query_embedding)
        D, I = self.index.search(query_embedding, k)
        return [
            (int(idx), float(score))
            for score, idx in zip(D[0], I[0])
            if int(idx) >= 0
        ]

    def _bm25_search(self, query, k):
        """Return top-k (row_idx, bm25_score) pairs using BM25Okapi."""
        if self.bm25 is None:
            return []
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        n_docs = len(scores)
        top_k = min(k, n_docs)
        if top_k <= 0:
            return []
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        sorted_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        return [
            (int(idx), float(scores[idx]))
            for idx in sorted_indices
            if float(scores[idx]) > 0.0
        ]

    def _format_result(self, idx, score, dense_score=None, bm25_score=None):
        """Package a DataFrame row and retrieval score(s) into a result dict."""
        row = self.df.iloc[idx]
        result = {
            "score": float(score),
            "title": row["title"],
            "abstract": row["abstract"],
        }
        if dense_score is not None:
            result["dense_score"] = float(dense_score)
        if bm25_score is not None:
            result["bm25_score"] = float(bm25_score)
        return result

    def search(self, query, k=5, mode="hybrid", rrf_k=60):
        """
        Search ArXiv papers using dense semantic search, sparse BM25, or
        Reciprocal Rank Fusion (RRF) hybrid retrieval.

        Args:
            query: Natural-language query string.
            k: Number of top papers to return (clamped to [1, len(df)]).
            mode: 'hybrid' (default), 'dense', or 'bm25'.
            rrf_k: Smoothing constant for Reciprocal Rank Fusion (default 60).
        """
        if len(self.df) == 0:
            return []

        k = max(1, min(int(k), len(self.df)))
        active_mode = mode if mode in {"hybrid", "dense", "bm25"} else "hybrid"
        if active_mode in {"hybrid", "bm25"} and self.bm25 is None:
            active_mode = "dense"

        if active_mode == "dense":
            hits = self._dense_search(query, k)
            return [self._format_result(idx, score, dense_score=score) for idx, score in hits]

        if active_mode == "bm25":
            hits = self._bm25_search(query, k)
            return [self._format_result(idx, score, bm25_score=score) for idx, score in hits]

        # Hybrid mode: retrieve expanded candidate pools and fuse via RRF
        candidate_k = min(len(self.df), max(k * 5, 25))
        dense_hits = self._dense_search(query, candidate_k)
        bm25_hits = self._bm25_search(query, candidate_k)

        dense_score_map = dict(dense_hits)
        bm25_score_map = dict(bm25_hits)
        rrf_scores = {}

        for rank, (idx, _) in enumerate(dense_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        ranked_indices = sorted(
            rrf_scores.keys(), key=lambda idx: rrf_scores[idx], reverse=True
        )[:k]

        return [
            self._format_result(
                idx,
                rrf_scores[idx],
                dense_score=dense_score_map.get(idx),
                bm25_score=bm25_score_map.get(idx),
            )
            for idx in ranked_indices
        ]
