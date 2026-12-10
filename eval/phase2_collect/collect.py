"""
eval/phase2_collect/collect.py
================================
PHASE 2: Chạy toàn bộ RAG pipeline (tái sử dụng trực tiếp RAGService & LLMService của production)
và capture mọi intermediate output cho tập đánh giá Luật Đất Đai.

INPUT  : eval/data/faiss_<strategy>_index/  (FAISS index từ phase0a)
         eval/data/qa_pairs.json            (test cases đã label từ phase1)
OUTPUT : eval/results/collected_<strategy>_YYYYMMDD_HHMMSS.json

Chạy lệnh:
    python3 -m eval.phase2_collect.collect
    python3 -m eval.phase2_collect.collect --test-ids q001,q002   # chạy subset
"""
import sys, os
import argparse
import json
import time
import logging
import pickle
import warnings
from datetime import datetime

EVAL_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(EVAL_DIR, '../..'))
sys.path.insert(0, PROJECT_ROOT)

EVAL_PACKAGE = os.path.dirname(EVAL_DIR)
sys.path.insert(0, EVAL_PACKAGE)

# ── App imports (tái sử dụng trực tiếp code production) ─────────────────────
from app.core.env_config import settings
from app.model import embeddings, llm
from app.service.LLM_service import llm_service
from app.service.RAG_services.RAG_service import RAGService
from app.service.RAG_services.ChunkSplitters import ChunkerRegistry
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

# ── Eval imports ─────────────────────────────────────────────────────────────
from eval.config import (
    FAISS_INDEX_DIR, QA_PAIRS_PATH, RESULTS_DIR,
    RETRIEVAL_TOP_K, RERANK_TOP_K,
    JUDGE_MODEL, STRATEGY,
)
from eval.utils.token_counter import count_tokens
from eval.phase3_compute import ragas_wrapper

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)

# ── Tắt log nhiễu từ SDK bên thứ ba ─────────────────────────────────────────
warnings.filterwarnings('ignore', category=UserWarning, module='langchain_google_genai')
warnings.filterwarnings('ignore', message='.*AFC.*')
warnings.filterwarnings('ignore', message='.*automatic function calling.*')
for _noisy_logger in [
    'google.ai.generativelanguage_v1beta',
    'google.generativeai',
    'google.api_core',
    'google.auth',
    'httpx',
    'httpcore',
]:
    logging.getLogger(_noisy_logger).setLevel(logging.ERROR)

logging.getLogger('app.service.LLM_service').setLevel(logging.WARNING)
logging.getLogger('app.service.RAG_services.RAG_service').setLevel(logging.WARNING)


LACK_OF_CONTEXT_ANSWER = (
    "Lack of context. Can not answer this question. Please try another question"
)


# ── Judge LLM ─────────────────────────────────────────────────────────────────
def build_judge_llm():
    """
    Tạo judge LLM độc lập cho RAGAs và Hallucination Check.
    Dùng JUDGE_MODEL qua OpenRouter nếu được cấu hình trong .env;
    nếu không có thì fallback dùng cùng llm với generator.
    """
    if JUDGE_MODEL:
        from langchain_openai import ChatOpenAI
        logger.info(f'[judge] Dùng judge model qua OpenRouter: {JUDGE_MODEL}')
        return ChatOpenAI(
            model=JUDGE_MODEL,
            api_key=settings.api_key,
            base_url='https://openrouter.ai/api/v1',
            temperature=0.0,
            max_tokens=16384,
            request_timeout=120,
        )
    logger.info('[judge] Dùng cùng LLM với generator (self-judge, có self-bias)')
    return llm


def extract_model_name(response) -> str:
    """Extract tên model thực tế từ LangChain AIMessage.response_metadata."""
    if response is None:
        return 'skipped'
    meta = getattr(response, 'response_metadata', {}) or {}
    return (
        meta.get('model_name') or
        meta.get('model') or
        getattr(response, 'model_name', None) or
        'unknown'
    )


# ── Setup retrievers một lần ──────────────────────────────────────────────────
def setup_retrievers():
    """Load FAISS và build BM25 từ eval index theo đúng cách của RAGService."""
    if not os.path.exists(os.path.join(FAISS_INDEX_DIR, 'index.faiss')):
        raise FileNotFoundError(
            f'\n[ERROR] Không tìm thấy FAISS index tại: {FAISS_INDEX_DIR}\n'
            f'Chạy phase0a trước: python3 -m eval.phase0_setup.embed_and_index'
        )

    logger.info(f'[setup] Loading FAISS index ({FAISS_INDEX_DIR})...')
    vectorstore = FAISS.load_local(
        FAISS_INDEX_DIR, embeddings, allow_dangerous_deserialization=True
    )
    faiss_retriever = vectorstore.as_retriever(search_kwargs={'k': RETRIEVAL_TOP_K})

    logger.info('[setup] Building BM25 retriever...')
    with open(os.path.join(FAISS_INDEX_DIR, 'index.pkl'), 'rb') as f:
        raw = pickle.load(f)
    all_docs = list(raw[0]._dict.values())
    bm25_retriever = BM25Retriever.from_documents(all_docs, k=RETRIEVAL_TOP_K)

    logger.info(f'[setup] Ready. {len(all_docs)} chunks loaded.')
    return faiss_retriever, bm25_retriever


def make_retrieved_chunk_list(docs) -> list:
    """Convert List[Document] từ multi_query_hybrid_search → List[dict] serializable."""
    return [
        {
            'chunk_id':   f"chunk_{d.metadata.get('chunk_index', 0):04d}",
            'content':    d.page_content,
            '_rrf_score': float(d.metadata.get('_rrf_score', 0.0)),
        }
        for d in docs
    ]


def make_reranked_chunk_list(docs) -> list:
    """
    Convert List[Document] từ chunker.rerank() → List[dict] serializable.
    Tái sử dụng trực tiếp metadata['rerank_score'] đã được ChunkBase.rerank() gán sẵn,
    không gọi lại CrossEncoder.predict() lần thứ 2.
    """
    return [
        {
            'chunk_id':            f"chunk_{d.metadata.get('chunk_index', 0):04d}",
            'content':             d.page_content,
            'cross_encoder_score': float(d.metadata.get('rerank_score', 0.0)),
            'rank':                idx,
        }
        for idx, d in enumerate(docs, start=1)
    ]


# ── Core: process 1 test case ────────────────────────────────────────────────
def process_one(
    qa: dict,
    faiss_retriever,
    bm25_retriever,
    chunker,
    rag: RAGService,
    ragas_judge_llm,
    hcheck_judge_llm,
    db=None,
) -> dict:
    """
    Chạy toàn bộ production pipeline cho 1 test case và capture mọi step outputs.

    LƯU Ý QUAN TRỌNG VỀ JUDGE:
      - ragas_judge_llm  : CỐ ĐỊNH 1 giám khảo duy nhất cho mọi test case (kể cả nhóm D*)
                           để thang điểm RAGAs đồng nhất trên toàn bộ dataset.
      - hcheck_judge_llm : Nhóm D* dùng cùng model với generator (để đo self-bias của HCheck),
                           các nhóm còn lại dùng judge độc lập.
    """
    question      = qa['question']
    golden_answer = qa.get('golden_answer', '')

    models_used = {}
    tokens      = {}
    timings     = {}

    # ── Bước 1: analyze_query (gọi trực tiếp production LLMService.analyze_query) ──
    logger.info('  ├─[1/8] analyze_query')
    t0 = time.perf_counter()
    analysis, analyze_content, analyze_raw = llm_service.analyze_query(
        llm, question, conversation_history=[], return_raw=True
    )
    timings['analyze_query'] = round((time.perf_counter() - t0) * 1000, 1)

    models_used['analyze_query'] = extract_model_name(analyze_raw)
    tokens['analyze_in']  = count_tokens(analyze_content)
    tokens['analyze_out'] = count_tokens(analyze_raw.content)
    q_type = analysis.get('type', 'simple')

    logger.info(
        f'  │       type={q_type}  queries={len(analysis.get("round1", []))}  '
        f'({timings["analyze_query"]}ms)'
    )

    # ── Nhánh chit_chat (đồng bộ với app/api/chat.py) ────────────────────────
    if q_type == 'chit_chat':
        timings['retrieval_r1'] = 0.0
        timings['reranking']    = 0.0
        timings['retrieval_r2'] = None

        t0 = time.perf_counter()
        direct_content = llm_service.format_user_content('direct_answer', question=question)
        direct_raw     = llm_service.ask_model(llm, 'direct_answer', direct_content)
        timings['generation'] = round((time.perf_counter() - t0) * 1000, 1)
        timings['hallucination_check'] = 0.0
        timings['ragas'] = 0.0
        timings['total_e2e'] = round(timings['analyze_query'] + timings['generation'], 1)

        models_used['generation']          = extract_model_name(direct_raw)
        models_used['hallucination_check'] = 'skipped'
        pipeline_models = [models_used['analyze_query'], models_used['generation']]
        models_used['model_consistent'] = len(set(pipeline_models)) <= 1
        models_used['self_judge']       = None

        tokens['gen_in']     = count_tokens(direct_content)
        tokens['gen_out']    = count_tokens(direct_raw.content)
        tokens['hcheck_in']  = 0
        tokens['hcheck_out'] = 0
        tokens['total']      = sum(v for v in tokens.values() if isinstance(v, (int, float)))

        return {
            'test_id':          qa['id'],
            'group':            qa.get('group', 'unknown'),
            'question':         question,
            'golden_answer':    golden_answer,
            'golden_chunk_ids': qa.get('golden_chunk_ids', []),
            'models_used':      models_used,
            'step_outputs': {
                'analyze_query':             analysis,
                'retrieval_round1':          [],
                'retrieval_round2':          None,
                'retrieval_final':           [],
                'used_round':                'chit_chat',
                'reranking':                 [],
                'insufficient_context':      False,
                'context_sent_to_generator': '',
                'generated_answer':          direct_raw.content,
                'hallucination_check':       {
                    'confidence': 1.0,
                    'reason': 'chit_chat direct_answer (production behavior)',
                    'hcheck_parse_error': False,
                },
                'ragas': {
                    'context_recall':    None,
                    'context_precision': None,
                    'faithfulness':      None,
                    'answer_relevancy':  None,
                },
            },
            'timings_ms':       timings,
            'tokens_estimated': tokens,
        }

    # ── Bước 2: Retrieval Round 1 (gọi trực tiếp RAGService.multi_query_hybrid_search) ──
    logger.info('  ├─[2/8] hybrid retrieval (round 1)')
    filter_dict = analysis.get('filter', {})
    r1_queries  = analysis.get('round1') or [question]

    t0 = time.perf_counter()
    docs_r1 = rag.multi_query_hybrid_search(
        question=question,
        bm25=bm25_retriever,
        faiss=faiss_retriever,
        generated_queries=r1_queries,
        filter_dict=filter_dict,
        top_k=RETRIEVAL_TOP_K,
    )
    timings['retrieval_r1'] = round((time.perf_counter() - t0) * 1000, 1)
    retrieval_r1 = make_retrieved_chunk_list(docs_r1)
    logger.info(f'  │       retrieved {len(retrieval_r1)} chunks  ({timings["retrieval_r1"]}ms)')

    # ── Bước 3: Rerank Round 1 (áp dụng đúng score_threshold của production) ──
    logger.info('  ├─[3/8] rerank')
    t0 = time.perf_counter()
    docs_reranked = chunker.rerank(
        question,
        docs_r1,
        top_k=RERANK_TOP_K,
        score_threshold=settings.rerank_threshold,
    )
    timings['reranking'] = round((time.perf_counter() - t0) * 1000, 1)
    reranking = make_reranked_chunk_list(docs_reranked)
    logger.info(
        f'  │       top-{len(reranking)} chunks kept (threshold={settings.rerank_threshold})  '
        f'({timings["reranking"]}ms)'
    )

    # ── Bước 4: Relevance & Sufficiency Check + Retry Round 2 (giống RAGService._retrieve_and_format) ──
    logger.info('  ├─[4/8] relevance & sufficiency check')
    is_relevant, is_sufficient = rag.relevance_and_sufficiency_check(docs_reranked)
    retrieval_r2 = None
    timings['retrieval_r2'] = None
    used_round      = 'round1'
    final_docs      = docs_r1
    final_retrieved = retrieval_r1

    if not (is_relevant and is_sufficient) and settings.max_retry > 1 and analysis.get('round2'):
        logger.info('  │       → not sufficient, retrying with round2')
        t0 = time.perf_counter()
        docs_r2 = rag.multi_query_hybrid_search(
            question=question,
            bm25=bm25_retriever,
            faiss=faiss_retriever,
            generated_queries=analysis['round2'],
            filter_dict=filter_dict,
            top_k=RETRIEVAL_TOP_K,
        )
        timings['retrieval_r2'] = round((time.perf_counter() - t0) * 1000, 1)
        retrieval_r2 = make_retrieved_chunk_list(docs_r2)

        t_rer2 = time.perf_counter()
        docs_reranked = chunker.rerank(
            question,
            docs_r2,
            top_k=RERANK_TOP_K,
            score_threshold=settings.rerank_threshold,
        )
        timings['reranking'] = round(
            timings['reranking'] + (time.perf_counter() - t_rer2) * 1000, 1
        )
        reranking = make_reranked_chunk_list(docs_reranked)
        is_relevant, is_sufficient = rag.relevance_and_sufficiency_check(docs_reranked)

        used_round      = 'round2'
        final_docs      = docs_r2
        final_retrieved = retrieval_r2

    # ── Bước 5: Build context (hoặc dừng sớm nếu Lack of Context giống production) ──
    insufficient_context = (not final_docs) or (not is_sufficient)

    if insufficient_context:
        logger.info('  ├─[5/8] lack of context (production guard rail triggered)')
        context = None
        generator_contexts = []
        generated_answer = LACK_OF_CONTEXT_ANSWER
        timings['generation'] = 0.0
        timings['hallucination_check'] = 0.0

        models_used['generation']          = 'skipped'
        models_used['hallucination_check'] = 'skipped'
        tokens['gen_in']     = 0
        tokens['gen_out']    = 0
        tokens['hcheck_in']  = 0
        tokens['hcheck_out'] = 0

        hcheck_result = {
            'confidence':         0.0,
            'reason':             'Lack of context (production guard rail returned early)',
            'hcheck_parse_error': False,
        }
    else:
        if STRATEGY == 'hybrid':
            generator_contexts = chunker.get_parent_chunks_from_database(docs_reranked, db)
            context = "\n\n".join(
                f"[{i}] {c}" for i, c in enumerate(generator_contexts, start=1)
            )
        else:
            generator_contexts = [d.page_content for d in docs_reranked]
            context = rag.build_block_context(docs_reranked)

        # ── Bước 6: Generate answer (giống app/api/chat.py) ──────────────────
        logger.info('  ├─[6/8] generate answer')
        t0 = time.perf_counter()
        gen_content = llm_service.format_user_content(
            'question_answer', context=context, question=question
        )
        gen_raw = llm_service.ask_model(llm, 'question_answer', gen_content, [])
        timings['generation'] = round((time.perf_counter() - t0) * 1000, 1)

        models_used['generation'] = extract_model_name(gen_raw)
        tokens['gen_in']  = count_tokens(gen_content)
        tokens['gen_out'] = count_tokens(gen_raw.content)
        generated_answer  = gen_raw.content

        # ── Bước 7: Hallucination check (gọi trực tiếp LLMService.hallucination_check) ──
        logger.info('  ├─[7/8] hallucination check')
        t0 = time.perf_counter()
        hcheck_result, hcheck_content, hcheck_raw = llm_service.hallucination_check(
            hcheck_judge_llm, question, context, generated_answer, return_raw=True
        )
        timings['hallucination_check'] = round((time.perf_counter() - t0) * 1000, 1)

        models_used['hallucination_check'] = extract_model_name(hcheck_raw)
        tokens['hcheck_in']  = count_tokens(hcheck_content)
        tokens['hcheck_out'] = count_tokens(hcheck_raw.content if hcheck_raw else '')
        if hcheck_result.get('hcheck_parse_error'):
            logger.warning(f"  │       [hcheck] JSON parse failed: {hcheck_result.get('reason', '')[:160]!r}")

    # Kiểm tra tính nhất quán model của chính pipeline (analyze_query vs generation),
    # tách riêng cờ self_judge (generation == hallucination_check) để không báo lỗi giả!
    pipeline_models = [
        models_used[k] for k in ('analyze_query', 'generation')
        if models_used.get(k) and models_used[k] != 'skipped'
    ]
    models_used['model_consistent'] = len(set(pipeline_models)) <= 1
    if (
        models_used.get('generation') not in (None, 'skipped')
        and models_used.get('hallucination_check') not in (None, 'skipped')
    ):
        models_used['self_judge'] = (
            models_used['generation'] == models_used['hallucination_check']
        )
    else:
        models_used['self_judge'] = None

    # ── Bước 8: RAGAs (luôn dùng ragas_judge_llm đồng nhất cho 100% test cases) ──
    logger.info('  ├─[8/8] RAGAs evaluation')
    t0 = time.perf_counter()

    pre_rerank_contents = [c['content'] for c in final_retrieved]
    ragas_retriever = ragas_wrapper.evaluate_retriever(
        question=question,
        pre_rerank_contexts=pre_rerank_contents,
        ground_truth=golden_answer,
        llm=ragas_judge_llm,
        embeddings=embeddings,
    )

    post_rerank_contents = [c['content'] for c in reranking]
    ragas_gen = ragas_wrapper.evaluate_reranker_and_generator(
        question=question,
        post_rerank_contexts=post_rerank_contents,
        answer='' if insufficient_context else generated_answer,
        ground_truth=golden_answer,
        llm=ragas_judge_llm,
        embeddings=embeddings,
        generator_contexts=generator_contexts,
    )

    timings['ragas'] = round((time.perf_counter() - t0) * 1000, 1)
    ragas_scores = {**ragas_retriever, **ragas_gen}

    # ── E2E Latency (không tính RAGAs) & Tổng token ───────────────────────────
    timings['total_e2e'] = round(
        timings['analyze_query'] +
        timings['retrieval_r1'] +
        timings['reranking'] +
        (timings['retrieval_r2'] or 0.0) +
        timings['generation'] +
        timings['hallucination_check'],
        1,
    )
    tokens['total'] = sum(
        v for v in tokens.values() if isinstance(v, (int, float))
    )

    return {
        'test_id':          qa['id'],
        'group':            qa.get('group', 'unknown'),
        'question':         question,
        'golden_answer':    golden_answer,
        'golden_chunk_ids': qa.get('golden_chunk_ids', []),
        'models_used':      models_used,
        'step_outputs': {
            'analyze_query':             analysis,
            'retrieval_round1':          retrieval_r1,
            'retrieval_round2':          retrieval_r2,
            'retrieval_final':           final_retrieved,
            'used_round':                used_round,
            'reranking':                 reranking,
            'insufficient_context':      insufficient_context,
            'context_sent_to_generator': context or '',
            'generated_answer':          generated_answer,
            'hallucination_check':       hcheck_result,
            'ragas':                     ragas_scores,
        },
        'timings_ms':       timings,
        'tokens_estimated': tokens,
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def run(test_ids: list = None):
    if not os.path.exists(QA_PAIRS_PATH):
        raise FileNotFoundError(
            f'\n[ERROR] Không tìm thấy: {QA_PAIRS_PATH}\n'
            f'Tạo file này trước (phase1 labeling).'
        )
    with open(QA_PAIRS_PATH, 'r', encoding='utf-8') as f:
        qa_pairs = json.load(f)

    if test_ids:
        qa_pairs = [qa for qa in qa_pairs if qa['id'] in test_ids]
        logger.info(f'[collect] Running subset: {[qa["id"] for qa in qa_pairs]}')
    logger.info(f'[collect] Strategy: {STRATEGY} | Total test cases: {len(qa_pairs)}')

    faiss_retriever, bm25_retriever = setup_retrievers()
    chunker   = ChunkerRegistry.get_registry(STRATEGY)
    rag       = RAGService(load_global=False)
    judge_llm = build_judge_llm()

    db = None
    if STRATEGY == 'hybrid':
        from app.db import engine
        from sqlmodel import Session
        db = Session(engine)
        logger.info('[collect] PostgreSQL session opened for hybrid parent chunk retrieval.')

    run_id   = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = os.path.join(RESULTS_DIR, f'collected_{STRATEGY}_{run_id}.json')

    results = []
    for i, qa in enumerate(qa_pairs, 1):
        group   = qa.get('group', '')
        q_short = qa['question'][:72] + ('...' if len(qa['question']) > 72 else '')
        logger.info('')
        logger.info(f'  ┌─ [{i:>2}/{len(qa_pairs)}] {qa["id"]}  [{group}]')
        logger.info(f'  │  Q: {q_short}')

        # Chỉ bước hallucination_check mới đổi sang self-judge cho nhóm D*;
        # RAGAs luôn dùng judge_llm cố định để không làm méo thang điểm chung!
        if group.startswith('D'):
            hcheck_judge = llm
            logger.info('  │  hcheck_judge: same-as-generator (self-bias group) | ragas_judge: consistent')
        else:
            hcheck_judge = judge_llm
            judge_name = JUDGE_MODEL or 'same_as_generator'
            logger.info(f'  │  judge: {judge_name}')
        logger.info('  │')

        try:
            record = process_one(
                qa=qa,
                faiss_retriever=faiss_retriever,
                bm25_retriever=bm25_retriever,
                chunker=chunker,
                rag=rag,
                ragas_judge_llm=judge_llm,
                hcheck_judge_llm=hcheck_judge,
                db=db,
            )
            results.append(record)
            e2e   = record['timings_ms']['total_e2e']
            toks  = record['tokens_estimated']['total']
            conf  = record['step_outputs']['hallucination_check'].get('confidence')
            ragas = record['step_outputs']['ragas']
            _f = lambda v: f'{v:.2f}' if isinstance(v, (int, float)) else 'N/A'
            logger.info('  │')
            logger.info(f'  │  hallucination confidence : {_f(conf)}')
            logger.info(f'  │  context_recall           : {_f(ragas.get("context_recall"))}')
            logger.info(f'  │  context_precision        : {_f(ragas.get("context_precision"))}')
            logger.info(f'  │  faithfulness             : {_f(ragas.get("faithfulness"))}')
            logger.info(f'  │  answer_relevancy         : {_f(ragas.get("answer_relevancy"))}')
            logger.info(f'  └─ ✓ e2e={e2e}ms  tokens={toks}')
        except Exception as e:
            logger.error(f'  └─ ✗ FAILED: {e}', exc_info=True)
            results.append({
                'test_id': qa['id'],
                'group':   qa.get('group', 'unknown'),
                'error':   str(e),
            })

        output = {
            'run_id': run_id,
            'config': {
                'strategy':         STRATEGY,
                'top_k':            RETRIEVAL_TOP_K,
                'rerank_top_k':     RERANK_TOP_K,
                'rerank_threshold': settings.rerank_threshold,
                'temperature':      settings.temperature,
                'judge_model':      JUDGE_MODEL or 'same_as_generator',
            },
            'results': results,
        }
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

    if db:
        db.close()
    ok  = sum(1 for r in results if 'error' not in r)
    err = len(results) - ok
    logger.info('')
    logger.info('━' * 60)
    logger.info(f'[collect] Hoàn thành!  ✓ {ok} passed  ✗ {err} failed  / {len(qa_pairs)} total')
    logger.info(f'[collect] Output: {out_path}')
    logger.info('[collect] Next: python3 -m eval.phase3_compute.compute_metrics')
    logger.info('━' * 60)
    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Eval Phase 2: Collect')
    parser.add_argument(
        '--test-ids', type=str, default=None,
        help='Comma-separated list of test IDs to run, e.g. q001,q002',
    )
    args = parser.parse_args()
    test_ids = args.test_ids.split(',') if args.test_ids else None
    run(test_ids=test_ids)
