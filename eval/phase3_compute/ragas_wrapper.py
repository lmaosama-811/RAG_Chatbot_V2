"""
eval/phase3_compute/ragas_wrapper.py
======================================
Wrap RAGAs evaluate() API cho từng component riêng biệt và cho E2E pipeline.

Tách bạch rõ 3 hàm theo đúng hệ quy chiếu của từng tầng:
  - evaluate_retriever : context_recall trên pre-rerank contexts (top-10)
  - evaluate_reranker  : context_precision trên post-rerank contexts (top-5)
  - evaluate_generator : faithfulness + answer_relevancy trên context thực tế gửi vào Generator
                         (hỗ trợ cả Hybrid Parent-Child khi context của Generator là Parent Chunks)
"""
import sys, os, math
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import logging
from eval.config import RAGAS_RAISE_EXCEPTIONS

logger = logging.getLogger(__name__)


def _build_ragas_llm(llm):
    """Wrap LangChain LLM thành RagasLLM."""
    from ragas.llms import LangchainLLMWrapper
    return LangchainLLMWrapper(llm)


def _build_ragas_embeddings(embeddings):
    """Wrap LangChain Embeddings thành RagasEmbeddings."""
    from ragas.embeddings import LangchainEmbeddingsWrapper
    return LangchainEmbeddingsWrapper(embeddings)


def _safe_float(v):
    """Chuyển kết quả RAGAs về float chuẩn, biến NaN / lỗi thành None."""
    if isinstance(v, list):
        v = v[0] if v else None
    if v is None:
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def evaluate_retriever(
    question: str,
    pre_rerank_contexts: list,
    ground_truth: str,
    llm,
    embeddings,
) -> dict:
    """
    Tính context_recall cho Retriever stage (trên tập pre-rerank top-K).
    """
    if not pre_rerank_contexts:
        return {'context_recall': 0.0 if ground_truth else None}

    from ragas import evaluate
    from ragas.metrics import context_recall
    from datasets import Dataset

    try:
        dataset = Dataset.from_dict({
            'question':     [question],
            'contexts':     [pre_rerank_contexts],
            'ground_truth': [ground_truth],
            'answer':       [''],
        })
        result = evaluate(
            dataset,
            metrics=[context_recall],
            llm=_build_ragas_llm(llm),
            embeddings=_build_ragas_embeddings(embeddings),
            raise_exceptions=RAGAS_RAISE_EXCEPTIONS,
        )
        return {'context_recall': _safe_float(result['context_recall'])}
    except Exception as e:
        logger.warning(f'[RAGAs] context_recall failed: {e}')
        return {'context_recall': None}


def evaluate_reranker(
    question: str,
    post_rerank_contexts: list,
    ground_truth: str,
    llm,
    embeddings,
) -> dict:
    """
    Tính riêng context_precision cho Reranker stage (dùng cho cả Isolated Reranker và Hybrid E2E).
    Không gọi thừa faithfulness hay answer_relevancy.
    """
    if not post_rerank_contexts:
        return {'context_precision': 0.0 if ground_truth else None}

    from ragas import evaluate
    from ragas.metrics import context_precision
    from datasets import Dataset

    try:
        dataset = Dataset.from_dict({
            'question':     [question],
            'contexts':     [post_rerank_contexts],
            'ground_truth': [ground_truth],
            'answer':       [''],
        })
        result = evaluate(
            dataset,
            metrics=[context_precision],
            llm=_build_ragas_llm(llm),
            embeddings=_build_ragas_embeddings(embeddings),
            raise_exceptions=RAGAS_RAISE_EXCEPTIONS,
        )
        return {'context_precision': _safe_float(result['context_precision'])}
    except Exception as e:
        logger.warning(f'[RAGAs] context_precision failed: {e}')
        return {'context_precision': None}


def evaluate_generator(
    question: str,
    generator_contexts: list,
    answer: str,
    llm,
    embeddings,
) -> dict:
    """
    Tính riêng faithfulness và answer_relevancy cho Generator stage.
    generator_contexts là danh sách đoạn văn thực sự được truyền cho Generator
    (ví dụ: golden chunks ở Isolated Generator, hoặc Parent Chunks ở Hybrid strategy).
    """
    if not answer or not generator_contexts:
        return {'faithfulness': None, 'answer_relevancy': None}

    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy
    from datasets import Dataset

    try:
        dataset = Dataset.from_dict({
            'question': [question],
            'contexts': [generator_contexts],
            'answer':   [answer],
        })
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=_build_ragas_llm(llm),
            embeddings=_build_ragas_embeddings(embeddings),
            raise_exceptions=RAGAS_RAISE_EXCEPTIONS,
        )
        return {
            'faithfulness':     _safe_float(result['faithfulness']),
            'answer_relevancy': _safe_float(result['answer_relevancy']),
        }
    except Exception as e:
        logger.warning(f'[RAGAs] generator metrics failed: {e}')
        return {'faithfulness': None, 'answer_relevancy': None}


def evaluate_reranker_and_generator(
    question: str,
    post_rerank_contexts: list,
    answer: str,
    ground_truth: str,
    llm,
    embeddings,
    generator_contexts: list = None,
) -> dict:
    """
    Tính context_precision, faithfulness, answer_relevancy cho E2E pipeline.
    - Nếu generator_contexts khác post_rerank_contexts (như ở strategy 'hybrid', nơi
      Reranker xếp hạng child chunks còn Generator đọc parent chunks), tách riêng 2 lần gọi
      để đảm bảo faithfulness chấm đúng trên parent chunks mà Generator đã đọc.
    - Nếu giống nhau và có answer hợp lệ, gộp chung 1 batch với raise_exceptions=False
      để 1 metric lỗi không làm mất kết quả của 2 metric còn lại.
    """
    effective_gen_contexts = (
        generator_contexts if generator_contexts is not None else post_rerank_contexts
    )

    if not post_rerank_contexts:
        return {
            'context_precision': 0.0 if ground_truth else None,
            'faithfulness':      None,
            'answer_relevancy':  None,
        }

    if not answer or effective_gen_contexts != post_rerank_contexts:
        rerank_scores = evaluate_reranker(
            question=question,
            post_rerank_contexts=post_rerank_contexts,
            ground_truth=ground_truth,
            llm=llm,
            embeddings=embeddings,
        )
        gen_scores = evaluate_generator(
            question=question,
            generator_contexts=effective_gen_contexts,
            answer=answer,
            llm=llm,
            embeddings=embeddings,
        )
        return {**rerank_scores, **gen_scores}

    from ragas import evaluate
    from ragas.metrics import context_precision, faithfulness, answer_relevancy
    from datasets import Dataset

    try:
        dataset = Dataset.from_dict({
            'question':     [question],
            'contexts':     [post_rerank_contexts],
            'answer':       [answer],
            'ground_truth': [ground_truth],
        })
        result = evaluate(
            dataset,
            metrics=[context_precision, faithfulness, answer_relevancy],
            llm=_build_ragas_llm(llm),
            embeddings=_build_ragas_embeddings(embeddings),
            raise_exceptions=RAGAS_RAISE_EXCEPTIONS,
        )
        return {
            'context_precision': _safe_float(result['context_precision']),
            'faithfulness':      _safe_float(result['faithfulness']),
            'answer_relevancy':  _safe_float(result['answer_relevancy']),
        }
    except Exception as e:
        logger.warning(f'[RAGAs] reranker/generator metrics failed: {e}')
        return {
            'context_precision': None,
            'faithfulness':      None,
            'answer_relevancy':  None,
        }
