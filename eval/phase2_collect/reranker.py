"""
eval/phase2_collect/reranker.py
================================
PHASE 2 (Component Isolated): Reranker Eval

Chạy Reranker ở điều kiện isolated:
    Pool = retrieved_chunks (từ collected JSON cùng strategy) ∪ golden_chunks (nếu bị miss)
    → Reranker sắp xếp & lọc theo rerank_threshold của production
    → RAGAs: chỉ chấm riêng context_precision_iso (không chạy thừa faithfulness/answer_relevancy)

Output: eval/results/reranker_collected_<strategy>_<YYYYMMDD_HHMMSS>.json
"""
import sys, os
import argparse
import json
import glob
import time
import random
import logging
from datetime import datetime

EVAL_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(EVAL_DIR, '../..'))
sys.path.insert(0, PROJECT_ROOT)

EVAL_PACKAGE = os.path.dirname(EVAL_DIR)
sys.path.insert(0, EVAL_PACKAGE)

from app.core.env_config import settings
from app.model import embeddings
from app.service.RAG_services.ChunkSplitters import ChunkerRegistry
from langchain_core.documents import Document

from eval.config import QA_PAIRS_PATH, CHUNKS_DUMP_PATH, RESULTS_DIR, RERANK_TOP_K, STRATEGY
from eval.phase3_compute import ragas_wrapper
from eval.phase2_collect.collect import build_judge_llm, JUDGE_MODEL

for _n in ['google.ai.generativelanguage_v1beta', 'google.generativeai',
           'httpx', 'httpcore', 'langchain_core']:
    logging.getLogger(_n).setLevel(logging.ERROR)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)


def find_latest_collected(results_dir: str, strategy: str = STRATEGY) -> str:
    """Ưu tiên tìm collected_<strategy>_*.json mới nhất; fallback về collected_*.json."""
    strat_files = glob.glob(os.path.join(results_dir, f'collected_{strategy}_*.json'))
    if strat_files:
        return max(strat_files, key=os.path.getmtime)

    files = [
        f for f in glob.glob(os.path.join(results_dir, 'collected_*.json'))
        if os.path.basename(f).startswith('collected_')
        and 'generator' not in os.path.basename(f)
        and 'reranker' not in os.path.basename(f)
    ]
    if not files:
        raise FileNotFoundError(
            f'Không tìm thấy collected_*.json trong {results_dir}\n'
            f'Chạy collect.py trước: python -m eval.phase2_collect.collect'
        )
    return max(files, key=os.path.getmtime)


def build_pool(qa: dict, retrieved_chunks: list, chunks_map: dict):
    """
    Pool = retrieved_chunks (E2E) ∪ golden_chunks.
    Đảm bảo golden chunks luôn có mặt trong candidate pool dù Retriever có miss hay không.
    """
    golden_ids    = set(qa.get('golden_chunk_ids', []))
    retrieved_ids = {c['chunk_id'] for c in retrieved_chunks}

    pool_chunks  = list(retrieved_chunks)
    golden_added = False

    for gid in golden_ids:
        if gid not in retrieved_ids and gid in chunks_map:
            pool_chunks.append({
                'chunk_id': gid,
                'content':  chunks_map[gid]['content'],
            })
            golden_added = True

    pool_had_golden = golden_ids.issubset(retrieved_ids) if golden_ids else True

    pool_docs = [
        Document(
            page_content=c['content'],
            metadata={'chunk_id': c['chunk_id']},
        )
        for c in pool_chunks
    ]
    random.shuffle(pool_docs)

    return pool_docs, pool_had_golden, golden_added


def process_one(qa: dict, collected_result: dict, chunks_map: dict,
                chunker, judge_llm) -> dict:
    """
    Isolated Reranker eval cho 1 test case.
    Flow: build pool → chunker.rerank (dùng đúng rerank_threshold production, đọc sẵn rerank_score)
          → RAGAs evaluate_reranker (chỉ context_precision).
    """
    test_id          = qa['id']
    group            = qa.get('group', '')
    question         = qa['question']
    golden_answer    = qa.get('golden_answer', '')
    golden_chunk_ids = qa.get('golden_chunk_ids', [])

    so = collected_result.get('step_outputs', {})
    retrieved_chunks = so.get('retrieval_final', []) or []

    timings     = {}
    base_record = {
        'test_id':              test_id,
        'group':                group,
        'question':             question,
        'golden_answer':        golden_answer,
        'golden_chunk_ids':     golden_chunk_ids,
        'pool_size':            0,
        'pool_had_golden':      False,
        'golden_added_to_pool': False,
        'reranked_isolated':    [],
        'ragas_reranker_isolated': {'context_precision': None},
        'timings_ms':           {},
    }

    if not retrieved_chunks and not golden_chunk_ids:
        logger.warning(f'    [!] {test_id}: không có retrieved chunks và golden_chunk_ids → skip')
        return base_record

    pool_docs, pool_had_golden, golden_added = build_pool(qa, retrieved_chunks, chunks_map)
    base_record['pool_size']            = len(pool_docs)
    base_record['pool_had_golden']      = pool_had_golden
    base_record['golden_added_to_pool'] = golden_added

    logger.info(
        f'    pool: {len(pool_docs)} chunks '
        f'(had_golden={pool_had_golden}, added={golden_added})'
    )

    # Rerank pool — tận dụng trực tiếp metadata['rerank_score'] từ ChunkBase.rerank()
    t0 = time.perf_counter()
    docs_reranked = chunker.rerank(
        question,
        pool_docs,
        top_k=RERANK_TOP_K,
        score_threshold=settings.rerank_threshold,
    )
    timings['reranking'] = round((time.perf_counter() - t0) * 1000, 1)

    reranked_isolated = [
        {
            'chunk_id':            d.metadata.get('chunk_id', '?'),
            'content':             d.page_content,
            'cross_encoder_score': float(d.metadata.get('rerank_score', 0.0)),
            'rank':                i + 1,
        }
        for i, d in enumerate(docs_reranked)
    ]

    top_ids = [r['chunk_id'] for r in reranked_isolated]
    logger.info(f'    rerank ({timings["reranking"]}ms): top={top_ids}')

    # Chỉ chấm context_precision cho Reranker (tiết kiệm 2/3 LLM calls so với trước)
    t0 = time.perf_counter()
    post_rerank_contents = [c['content'] for c in reranked_isolated]
    ragas_result = ragas_wrapper.evaluate_reranker(
        question=question,
        post_rerank_contexts=post_rerank_contents,
        ground_truth=golden_answer,
        llm=judge_llm,
        embeddings=embeddings,
    )
    timings['ragas'] = round((time.perf_counter() - t0) * 1000, 1)

    ctx_pre = ragas_result.get('context_precision')
    _f = lambda v: f'{v:.2f}' if isinstance(v, (int, float)) else 'N/A'
    logger.info(f'    ragas ({timings["ragas"]}ms): ctx_pre_iso={_f(ctx_pre)}')

    return {
        **base_record,
        'reranked_isolated': reranked_isolated,
        'ragas_reranker_isolated': {'context_precision': ctx_pre},
        'timings_ms': timings,
    }


def run(collected_path: str = None, test_ids: list = None):
    logger.info('━' * 60)
    logger.info(f'[reranker] Phase 2 — Component Isolated: Reranker (Strategy: {STRATEGY})')
    logger.info('━' * 60)

    with open(QA_PAIRS_PATH, encoding='utf-8') as f:
        qa_pairs = json.load(f)
    with open(CHUNKS_DUMP_PATH, encoding='utf-8') as f:
        chunks_raw = json.load(f)
    chunks_map = {c['chunk_id']: c for c in chunks_raw}

    if collected_path is None:
        collected_path = find_latest_collected(RESULTS_DIR, STRATEGY)
    with open(collected_path, encoding='utf-8') as f:
        collected_data = json.load(f)
    coll_map = {r['test_id']: r for r in collected_data['results']}

    if test_ids:
        qa_pairs = [qa for qa in qa_pairs if qa['id'] in test_ids]

    logger.info(f'[reranker] Test cases    : {len(qa_pairs)}')
    logger.info(f'[reranker] Corpus chunks : {len(chunks_map)}')
    logger.info(f'[reranker] Based on      : {os.path.basename(collected_path)}')

    # Dùng cố định 1 Judge LLM duy nhất cho RAGAs trên toàn bộ tập test
    judge_llm = build_judge_llm()
    chunker   = ChunkerRegistry.get_registry(STRATEGY)

    run_id   = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = os.path.join(RESULTS_DIR, f'reranker_collected_{STRATEGY}_{run_id}.json')

    results = []
    for i, qa in enumerate(qa_pairs, 1):
        group    = qa.get('group', '')
        q_short  = qa['question'][:72] + ('...' if len(qa['question']) > 72 else '')
        coll_res = coll_map.get(qa['id'], {})

        logger.info('')
        logger.info(f'  ┌─ [{i:>3}/{len(qa_pairs)}] {qa["id"]}  [{group}]')
        logger.info(f'  │  Q: {q_short}')
        logger.info('  │')

        try:
            record = process_one(qa, coll_res, chunks_map, chunker, judge_llm)
            results.append(record)
            ctx_pre = record['ragas_reranker_isolated'].get('context_precision')
            _f = lambda v: f'{v:.2f}' if isinstance(v, (int, float)) else 'N/A'
            logger.info(
                f'  └─ ✓ ctx_pre_iso={_f(ctx_pre)} '
                f'| rerank={record["timings_ms"].get("reranking",0)}ms '
                f'ragas={record["timings_ms"].get("ragas",0)}ms'
            )
        except Exception as e:
            logger.error(f'  └─ ✗ FAILED: {e}', exc_info=True)
            results.append({'test_id': qa['id'], 'group': group, 'error': str(e)})

        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump({
                'run_id':             run_id,
                'mode':               'reranker_isolated',
                'based_on_collected': os.path.basename(collected_path),
                'config': {
                    'strategy':         STRATEGY,
                    'judge_model':      JUDGE_MODEL or 'same_as_generator',
                    'rerank_top_k':     RERANK_TOP_K,
                    'rerank_threshold': settings.rerank_threshold,
                },
                'results': results,
            }, f, ensure_ascii=False, indent=2)

    ok  = sum(1 for r in results if 'error' not in r)
    err = len(results) - ok
    logger.info('')
    logger.info('━' * 60)
    logger.info(f'[reranker] Done! ✓ {ok} / {len(qa_pairs)} | ✗ {err} failed')
    logger.info(f'[reranker] Output: {out_path}')
    logger.info('[reranker] Next: python -m eval.phase3_compute.compute_reranker')
    logger.info('━' * 60)
    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--collected', type=str, default=None,
                        help='Path to collected JSON (default: latest for active strategy)')
    parser.add_argument('--test-ids', type=str, default=None)
    args = parser.parse_args()
    run(
        collected_path=args.collected,
        test_ids=args.test_ids.split(',') if args.test_ids else None,
    )
