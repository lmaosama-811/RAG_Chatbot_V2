"""
eval/utils/metrics.py
=====================
Helpers cho ranx và Semantic Similarity.

Hệ quy chiếu đánh giá đồng nhất:
  - Retriever (trước rerank, top-10): Hit Rate@10, Recall@10 (cùng tập top-10 với RAGAs Context Recall)
  - Reranker  (sau rerank, top-5)   : Hit Rate@5, Recall@5, MRR (cùng tập top-5 với RAGAs Context Precision)

SentenceTransformer dùng cho Semantic Similarity (Tier 2), chạy local, đọc model từ eval.config.SEM_SIM_MODEL.
"""
import numpy as np
from ranx import Qrels, Run


class SemSimilarityScorer:
    """
    Load sentence-transformer model 1 lần cho mỗi model_name, tái sử dụng cho mọi lần gọi.
    """
    _instance = None
    _model = None
    _model_name = None

    def __new__(cls, model_name: str = None):
        if model_name is None:
            from eval.config import SEM_SIM_MODEL
            model_name = SEM_SIM_MODEL

        if cls._instance is None or cls._model_name != model_name:
            cls._instance = super().__new__(cls)
            from sentence_transformers import SentenceTransformer
            print(f'[SemSim] Loading {model_name} ...')
            cls._model = SentenceTransformer(model_name)
            cls._model_name = model_name
            print('[SemSim] Ready.')
        return cls._instance

    def score(self, text1: str, text2: str) -> float:
        """Cosine similarity giữa 2 chuỗi text. Output: float trong [-1, 1]."""
        if not text1 or not text2:
            return 0.0
        emb = self._model.encode([text1, text2])
        return float(
            np.dot(emb[0], emb[1]) /
            (np.linalg.norm(emb[0]) * np.linalg.norm(emb[1]) + 1e-10)
        )

    def batch_score(self, pairs: list) -> list:
        """
        Tính similarity nhiều cặp cùng lúc.
        INPUT : [(text1a, text1b), (text2a, text2b), ...]
        OUTPUT: [score1, score2, ...]
        """
        if not pairs:
            return []
        texts = [t for pair in pairs for t in pair]
        embs = self._model.encode(texts)
        return [
            float(
                np.dot(embs[i], embs[i + 1]) /
                (np.linalg.norm(embs[i]) * np.linalg.norm(embs[i + 1]) + 1e-10)
            )
            for i in range(0, len(embs), 2)
        ]


def build_qrels(qa_pairs: list) -> Qrels:
    """
    Tạo ranx.Qrels từ danh sách qa_pairs.
    """
    data = {}
    for qa in qa_pairs:
        golden = qa.get('golden_chunk_ids', [])
        if golden:
            data[qa['id']] = {cid: 1 for cid in golden}
    return Qrels(data)


def build_run_from_stage(collected_results: list, stage: str = 'retrieval') -> Run:
    """
    Tạo ranx.Run từ collected JSON cho một stage cụ thể ('retrieval' hoặc 'reranking').

    Score mapping:
        retrieval → '_rrf_score' (có fallback 'rrf_score' cho file cũ, và fallback theo thứ hạng nếu = 0)
        reranking → 'cross_encoder_score' dịch chuyển về dương để ranx sort chính xác
    """
    data = {}
    for result in collected_results:
        test_id = result['test_id']

        if stage == 'retrieval':
            chunks = result.get('step_outputs', {}).get('retrieval_final', []) or []
        else:
            chunks = result.get('step_outputs', {}).get('reranking', []) or []

        if not chunks:
            # Ghi dict rỗng để ranx (với make_comparable=True) chấm 0.0 cho query không giữ được chunk nào
            data[test_id] = {}
            continue

        raw_scores = {}
        for idx, c in enumerate(chunks):
            cid = c['chunk_id']
            if stage == 'retrieval':
                val = float(c.get('_rrf_score', c.get('rrf_score', 0.0)))
            else:
                val = float(c.get('cross_encoder_score', 0.0))
            # Nếu chunk_id lặp lại, giữ điểm cao nhất
            if cid not in raw_scores or val > raw_scores[cid]:
                raw_scores[cid] = val

        # Nếu tất cả điểm đều bằng 0.0 (ví dụ file cũ bị thiếu score), gán điểm dương giảm dần theo thứ hạng gốc
        if all(v == 0.0 for v in raw_scores.values()):
            raw_scores = {
                cid: 1.0 / (rank_idx + 1)
                for rank_idx, cid in enumerate(raw_scores.keys())
            }
        else:
            min_score = min(raw_scores.values())
            if min_score <= 0:
                raw_scores = {k: v - min_score + 1e-6 for k, v in raw_scores.items()}

        data[test_id] = raw_scores

    return Run(data)
