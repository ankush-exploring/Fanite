import os
import tempfile
import unittest
from unittest.mock import patch

import faiss
import numpy as np
import pandas as pd

from eval import build_eval_pairs, ndcg_at_k, recall_at_k, reciprocal_rank
from src.search import ArxivSearchEngine


class FakeSentenceTransformer:
    """Deterministic lightweight embedder for offline unit tests (zero network download)."""

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts):
        vectors = []
        for text in texts:
            t = text.lower()
            vec = np.zeros(384, dtype="float32")
            # Separate synthetic semantic regions cleanly
            if "medical" in t or "mri" in t:
                vec[0] = 1.0
            elif "graph" in t or "gnn" in t:
                vec[1] = 1.0
            elif "robotics" in t or "reinforcement" in t:
                vec[2] = 1.0
            else:
                vec[3] = 1.0
            vectors.append(vec)
        return np.array(vectors, dtype="float32")


class TestArxivSearchEngine(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.data_dir = self.tmpdir.name

        papers = [
            {"title": "Deep Learning for MRI", "abstract": "Medical imaging segmentation with CNNs."},
            {"title": "Graph Neural Networks Survey", "abstract": "Taxonomy of graph representation learning."},
            {"title": "Reinforcement Learning in Robotics", "abstract": "Policy gradient control for legged robots."},
            {"title": "RoBERTa Pretraining Analysis", "abstract": "Robustly optimized BERT approach for NLP tasks."},
            {"title": "BERT Applications Review", "abstract": "Survey of bidirectional transformers in NLP."},
        ]
        df = pd.DataFrame(papers)
        df.to_csv(os.path.join(self.data_dir, "cleaned_arxiv_papers.csv"), index=False)

        embedder = FakeSentenceTransformer()
        vecs = embedder.encode([f"{p['title']} {p['abstract']}" for p in papers])
        faiss.normalize_L2(vecs)
        index = faiss.IndexFlatIP(384)
        index.add(vecs)
        faiss.write_index(index, os.path.join(self.data_dir, "paper_faiss.index"))

    def tearDown(self):
        self.tmpdir.cleanup()

    @patch("src.search.SentenceTransformer", side_effect=FakeSentenceTransformer)
    def test_missing_index_raises_file_not_found(self, _mock_st):
        os.remove(os.path.join(self.data_dir, "paper_faiss.index"))
        with self.assertRaises(FileNotFoundError):
            ArxivSearchEngine(data_dir=self.data_dir)

    @patch("src.search.SentenceTransformer", side_effect=FakeSentenceTransformer)
    def test_dense_search_and_k_clamping(self, _mock_st):
        engine = ArxivSearchEngine(data_dir=self.data_dir, use_hybrid=True)
        res = engine.search("medical mri segmentation", k=2, mode="dense")
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0]["title"], "Deep Learning for MRI")
        self.assertIsInstance(res[0]["score"], float)
        self.assertAlmostEqual(res[0]["score"], 1.0, places=4)

        # Clamping bounds: k=0 -> 1, k=999 -> len(df)=5
        self.assertEqual(len(engine.search("mri", k=0, mode="dense")), 1)
        self.assertEqual(len(engine.search("mri", k=999, mode="dense")), 5)

    @patch("src.search.SentenceTransformer", side_effect=FakeSentenceTransformer)
    def test_hybrid_search_recovers_exact_model_acronym(self, _mock_st):
        engine = ArxivSearchEngine(data_dir=self.data_dir, use_hybrid=True)
        # In FakeSentenceTransformer, both BERT and RoBERTa share vec[3]=1.0 equally,
        # so BM25 + RRF must break the tie and promote the exact 'RoBERTa' match to #1.
        res = engine.search("RoBERTa pretraining", k=2, mode="hybrid")
        self.assertEqual(res[0]["title"], "RoBERTa Pretraining Analysis")
        self.assertIn("dense_score", res[0])
        self.assertIn("bm25_score", res[0])


class TestEvalMetrics(unittest.TestCase):
    def test_retrieval_metrics(self):
        titles = ["Paper A", "Paper B", "Paper C"]
        self.assertEqual(recall_at_k(titles, "Paper B", 1), 0.0)
        self.assertEqual(recall_at_k(titles, "Paper B", 2), 1.0)
        self.assertAlmostEqual(reciprocal_rank(titles, "Paper B", 3), 0.5)
        self.assertAlmostEqual(ndcg_at_k(titles, "Paper A", 3), 1.0)
        self.assertEqual(reciprocal_rank(titles, "Missing", 3), 0.0)

    def test_build_eval_pairs_reproducible(self):
        df = pd.DataFrame(
            [
                {"title": f"Paper Title {i}", "abstract": f"Abstract sentence {i} with tokens."}
                for i in range(10)
            ]
        )
        p1 = build_eval_pairs(df, num_queries=5, seed=42)
        p2 = build_eval_pairs(df, num_queries=5, seed=42)
        self.assertEqual(p1, p2)
        self.assertEqual(len(p1), 5)


if __name__ == "__main__":
    unittest.main()
