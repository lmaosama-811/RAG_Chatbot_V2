"""
eval/phase3_compute/compute_metrics.py
=========================================
PHASE 3: Tính tất cả metrics từ collected JSON (không gọi LLM hay API).

Hệ quy chiếu đánh giá đã được chuẩn hóa đồng nhất:
    RETRIEVER (cùng đánh giá trên tập Pre-Rerank Top-10 = RETRIEVAL_TOP_K):
        hit_rate@10    (float 0.0/1.0) : có ít nhất 1 golden chunk trong top-10 candidate pool?
        recall@10      (float 0.0–1.0) : tỷ lệ golden chunks lấy được trong top-10 (thang liên tục)
        context_recall (float 0.0–1.0) : RAGAs semantic recall trên cùng tập top-10

    RERANKER (cùng đánh giá trên tập Post-Rerank Top-5 = RERANK_TOP_K):
        hit_rate@5        (float 0.0/1.0) : có ít nhất 1 golden chunk trụ lại trong top-5 sau rerank?
        recall@5          (float 0.0–1.0) : tỷ lệ golden chunks giữ được trong top-5 sau rerank
        mrr               (float 0.0–1.0) : 1/rank của golden chunk đầu tiên sau rerank
        context_precision (float 0.0–1.0) : RAGAs weighted precision trên cùng tập top-5

    GENERATOR:
        faithfulness        (RAGAs) : answer có grounded trong context gửi tới Generator không?
        answer_relevancy    (RAGAs) : answer có trả lời đúng trọng tâm câu hỏi không?
        factual_consistency (HCheck): hallucination_check.confidence

    PIPELINE (Tier 2):
        semantic_similarity : cosine similarity(generated_answer, golden_answer) theo từng test_id
        e2e_latency_ms      : tổng thời gian pipeline (không tính RAGAs)
        tokens              : tổng token ước tính (tiktoken)
"""
import sys, os, json, glob, argparse, math, statistics
from datetime import datetime

EVAL_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(EVAL_DIR, '../..'))
sys.path.insert(0, PROJECT_ROOT)

EVAL_PACKAGE = os.path.dirname(EVAL_DIR)
sys.path.insert(0, EVAL_PACKAGE)

from eval.config import (
    QA_PAIRS_PATH, RESULTS_DIR, STRATEGY,
    RETRIEVAL_TOP_K, RERANK_TOP_K, SEM_SIM_MODEL,
)
from eval.utils.metrics import build_qrels, build_run_from_stage, SemSimilarityScorer
from ranx import evaluate as ranx_evaluate


def find_latest_collected(results_dir: str, strategy: str = STRATEGY) -> str:
    """Ưu tiên tìm file collected_<strategy>_*.json mới nhất; fallback về collected_*.json."""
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
            f'Không tìm thấy file collected_*.json trong: {results_dir}\n'
            f'Chạy phase2 trước: python3 -m eval.phase2_collect.collect'
        )
    return max(files, key=os.path.getmtime)


def _is_valid_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(float(v))


def safe_mean(values: list) -> float | None:
    """Tính mean kiểu float, bỏ qua None và NaN."""
    valid = [float(v) for v in values if _is_valid_num(v)]
    return round(float(statistics.mean(valid)), 4) if valid else None


def safe_variance(values: list) -> float | None:
    """Tính variance kiểu float, cần ít nhất 2 giá trị hợp lệ."""
    valid = [float(v) for v in values if _is_valid_num(v)]
    return round(float(statistics.variance(valid)), 6) if len(valid) >= 2 else None


def compute_per_case_stage_ir_metrics(
    ok_results: list,
    qa_pairs: list,
    stage_key: str,
    k: int,
) -> tuple[dict, dict]:
    """
    Tính đồng thời Hit Rate@k (float 0.0 / 1.0) và Recall@k (float trong [0.0, 1.0])
    cho từng test case trên một stage cụ thể ('retrieval_final' với k=10, hoặc 'reranking' với k=5).

    Luôn trả về kiểu float thống nhất để không bao giờ lẫn int 0/1 với float 0.50.
    """
    golden_by_id = {qa['id']: set(qa.get('golden_chunk_ids', [])) for qa in qa_pairs}
    hit_map = {}
    recall_map = {}

    for r in ok_results:
        tid    = r['test_id']
        golden = golden_by_id.get(tid, set())
        if not golden:
            hit_map[tid]    = None
            recall_map[tid] = None
            continue

        stage_chunks = r.get('step_outputs', {}).get(stage_key, []) or []
        # Giữ thứ tự xuất hiện duy nhất trong top-k
        top_k_ids = []
        for c in stage_chunks:
            cid = c['chunk_id']
            if cid not in top_k_ids:
                top_k_ids.append(cid)
            if len(top_k_ids) >= k:
                break

        matched = len(set(top_k_ids) & golden)
        hit_map[tid]    = 1.0 if matched > 0 else 0.0
        recall_map[tid] = round(float(matched) / float(len(golden)), 4)

    return hit_map, recall_map


def compute_per_case_mrr(ok_results: list, qa_pairs: list, k: int = 5) -> dict:
    """
    Tính MRR@k (float trong [0.0, 1.0]) cho từng query từ reranking stage.
    """
    golden_by_id = {qa['id']: set(qa.get('golden_chunk_ids', [])) for qa in qa_pairs}
    result = {}
    for r in ok_results:
        tid    = r['test_id']
        golden = golden_by_id.get(tid, set())
        if not golden:
            result[tid] = None
            continue
        reranked = [
            c['chunk_id']
            for c in (r.get('step_outputs', {}).get('reranking', []) or [])[:k]
        ]
        mrr = 0.0
        for rank, cid in enumerate(reranked, 1):
            if cid in golden:
                mrr = round(1.0 / rank, 4)
                break
        result[tid] = float(mrr)
    return result


# Ngưỡng classify E1/E2 trên cùng thang đo liên tục [0.0, 1.0]:
COMPONENT_PASS_THRESHOLD = 0.50
PIPELINE_PASS_THRESHOLD  = 0.65


def classify_e_type(per_case_record: dict) -> str | None:
    """
    Phân loại E1/E2 chỉ dựa trên các chỉ số thang liên tục [0.0, 1.0] đồng nhất:
      'E1' : tất cả component metrics đều đạt (>= 0.50) nhưng pipeline fail (SemSim < 0.65)
      'E2' : ít nhất 1 component metric fail (< 0.50) nhưng pipeline vẫn pass (SemSim >= 0.65)
    """
    t1r = per_case_record.get('tier1_retriever', {})
    t1k = per_case_record.get('tier1_reranker', {})
    t1g = per_case_record.get('tier1_generator', {})
    t2  = per_case_record.get('tier2', {})

    semsim = t2.get('semantic_similarity')
    if not _is_valid_num(semsim):
        return None

    rec10 = t1r.get('recall@10')
    cr    = t1r.get('context_recall')
    rec5  = t1k.get('recall@5')
    cp    = t1k.get('context_precision')
    faith = t1g.get('faithfulness')
    rel   = t1g.get('answer_relevancy')

    component_vals = [float(v) for v in (rec10, cr, rec5, cp, faith, rel) if _is_valid_num(v)]
    if not component_vals:
        return None

    all_component_pass = all(v >= COMPONENT_PASS_THRESHOLD for v in component_vals)
    any_component_fail = any(v < COMPONENT_PASS_THRESHOLD for v in component_vals)
    pipeline_pass      = float(semsim) >= PIPELINE_PASS_THRESHOLD

    if all_component_pass and not pipeline_pass:
        return 'E1'
    if any_component_fail and pipeline_pass:
        return 'E2'
    return None


def compute(collected_path: str = None):
    if collected_path is None:
        collected_path = find_latest_collected(RESULTS_DIR, STRATEGY)
    print(f'[compute] Using: {collected_path}')

    with open(collected_path, 'r', encoding='utf-8') as f:
        collected = json.load(f)

    with open(QA_PAIRS_PATH, 'r', encoding='utf-8') as f:
        qa_pairs = json.load(f)

    results    = collected['results']
    ok_results = [r for r in results if 'error' not in r]
    run_id     = collected.get('run_id', 'unknown')
    cfg        = collected.get('config', {})
    ret_k      = int(cfg.get('top_k', RETRIEVAL_TOP_K))
    rer_k      = int(cfg.get('rerank_top_k', RERANK_TOP_K))

    print(f'[compute] {len(ok_results)}/{len(results)} test cases hợp lệ (ret_k={ret_k}, rerank_k={rer_k})')

    # Chỉ lọc qrels trên tập ok_results để hỗ trợ cả chạy subset (--test-ids)
    ok_ids    = {r['test_id'] for r in ok_results}
    qa_subset = [qa for qa in qa_pairs if qa['id'] in ok_ids]
    qrels     = build_qrels(qa_subset)

    # ── Per-case IR metrics (kiểu float đồng nhất) ───────────────────────────
    print(f'[compute] Tính IR metrics cho Retriever (@{ret_k}) và Reranker (@{rer_k})...')
    per_case_hit10, per_case_rec10 = compute_per_case_stage_ir_metrics(
        ok_results, qa_subset, stage_key='retrieval_final', k=ret_k
    )
    per_case_hit5, per_case_rec5 = compute_per_case_stage_ir_metrics(
        ok_results, qa_subset, stage_key='reranking', k=rer_k
    )
    per_case_mrr = compute_per_case_mrr(ok_results, qa_subset, k=rer_k)

    # ── Aggregate ranx validation (make_comparable=True xử lý an toàn tập rỗng sau threshold) ──
    retriever_ranx = {}
    run_retrieval  = build_run_from_stage(ok_results, stage='retrieval')
    if len(qrels.qrels) > 0 and len(run_retrieval.run) > 0:
        try:
            _res = ranx_evaluate(
                qrels, run_retrieval,
                [f'hit_rate@{ret_k}', f'recall@{ret_k}'],
                make_comparable=True,
            )
            retriever_ranx = {k: float(v) for k, v in _res.items()}
        except Exception as e:
            print(f'[WARN] ranx retriever eval failed, dùng safe_mean per-case: {e}')

    reranker_ranx = {}
    run_reranker  = build_run_from_stage(ok_results, stage='reranking')
    if len(qrels.qrels) > 0 and len(run_reranker.run) > 0:
        try:
            _res = ranx_evaluate(
                qrels, run_reranker,
                [f'hit_rate@{rer_k}', f'recall@{rer_k}', f'mrr@{rer_k}'],
                make_comparable=True,
            )
            reranker_ranx = {k: float(v) for k, v in _res.items()}
        except Exception as e:
            print(f'[WARN] ranx reranker eval failed, dùng safe_mean per-case: {e}')

    context_recalls = [
        r['step_outputs']['ragas'].get('context_recall')
        for r in ok_results if 'ragas' in r.get('step_outputs', {})
    ]
    context_precisions = [
        r['step_outputs']['ragas'].get('context_precision')
        for r in ok_results if 'ragas' in r.get('step_outputs', {})
    ]
    faithfulness_scores = [
        r['step_outputs']['ragas'].get('faithfulness')
        for r in ok_results if 'ragas' in r.get('step_outputs', {})
    ]
    answer_relevancy_scores = [
        r['step_outputs']['ragas'].get('answer_relevancy')
        for r in ok_results if 'ragas' in r.get('step_outputs', {})
    ]
    factual_consistency_scores = [
        r['step_outputs']['hallucination_check'].get('confidence')
        for r in ok_results if 'hallucination_check' in r.get('step_outputs', {})
    ]

    # ── Tier 2 — Pipeline Semantic Similarity (map chính xác theo test_id, không ghi đè!) ──
    print(f'[compute] Tính Semantic Similarity ({SEM_SIM_MODEL})...')
    scorer = SemSimilarityScorer(SEM_SIM_MODEL)
    sem_sim_items = [
        (r['test_id'], str(r['step_outputs']['generated_answer']), str(r['golden_answer']))
        for r in ok_results
        if r.get('golden_answer') and r.get('step_outputs', {}).get('generated_answer')
    ]
    sem_sim_scores = (
        scorer.batch_score([(gen, gold) for _, gen, gold in sem_sim_items])
        if sem_sim_items else []
    )
    sem_sim_map = {
        tid: round(float(score), 4)
        for (tid, _, _), score in zip(sem_sim_items, sem_sim_scores)
    }

    e2e_latencies = [r['timings_ms']['total_e2e'] for r in ok_results if 'timings_ms' in r]
    tokens_per_q  = [r['tokens_estimated']['total'] for r in ok_results if 'tokens_estimated' in r]

    # Kiểm tra model consistency từ models_used (tương thích ngược cả file collected cũ)
    model_inconsistent = []
    for r in ok_results:
        mu = r.get('models_used', {})
        if 'self_judge' in mu:
            consistent = mu.get('model_consistent', True)
        else:
            # File cũ: chỉ so sánh analyze_query với generation
            p_models = [mu.get(k) for k in ('analyze_query', 'generation') if mu.get(k)]
            consistent = len(set(p_models)) <= 1
        if not consistent:
            model_inconsistent.append(r['test_id'])

    # ── D* self-bias & D1 self-consistency ───────────────────────────────────
    d_all_results = [r for r in ok_results if r.get('group', '').startswith('D')]
    d_all_fc = [
        r.get('step_outputs', {}).get('hallucination_check', {}).get('confidence')
        for r in d_all_results
    ]
    d1_results = [r for r in ok_results if r.get('group', '').startswith('D1')]
    d1_fc_scores = [
        r.get('step_outputs', {}).get('hallucination_check', {}).get('confidence')
        for r in d1_results
    ]
    d1_gen_answers = [
        r.get('step_outputs', {}).get('generated_answer', '')
        for r in d1_results
    ]

    # ── Build per-test-case metrics ──────────────────────────────────────────
    print('[compute] Building per-test-case metrics...')
    per_case = []
    for r in ok_results:
        tid   = r['test_id']
        ragas = r.get('step_outputs', {}).get('ragas', {})
        hck   = r.get('step_outputs', {}).get('hallucination_check', {})
        mu    = r.get('models_used', {})

        if 'self_judge' in mu:
            m_consistent = mu.get('model_consistent', True)
            self_judge   = mu.get('self_judge')
        else:
            p_models     = [mu.get(k) for k in ('analyze_query', 'generation') if mu.get(k)]
            m_consistent = len(set(p_models)) <= 1
            self_judge   = (
                mu.get('generation') == mu.get('hallucination_check')
                if (mu.get('generation') and mu.get('hallucination_check')) else None
            )

        record = {
            'test_id':              tid,
            'group':                r.get('group', 'unknown'),
            'model_consistent':     m_consistent,
            'self_judge':           self_judge,
            'used_round':           r.get('step_outputs', {}).get('used_round', 'round1'),
            'insufficient_context': r.get('step_outputs', {}).get('insufficient_context', False),
            # Aliases tiện tra cứu (tất cả đều là float)
            'hit_rate_10': per_case_hit10.get(tid),
            'hit_rate_5':  per_case_hit5.get(tid),
            'mrr':         per_case_mrr.get(tid),
            'tier1_retriever': {
                'hit_rate@10':    per_case_hit10.get(tid),
                'recall@10':      per_case_rec10.get(tid),
                'context_recall': ragas.get('context_recall'),
            },
            'tier1_reranker': {
                'hit_rate@5':        per_case_hit5.get(tid),
                'recall@5':          per_case_rec5.get(tid),
                'mrr':               per_case_mrr.get(tid),
                'context_precision': ragas.get('context_precision'),
            },
            'tier1_generator': {
                'faithfulness':        ragas.get('faithfulness'),
                'answer_relevancy':    ragas.get('answer_relevancy'),
                'factual_consistency': hck.get('confidence'),
                'hcheck_parse_error':  bool(hck.get('hcheck_parse_error', False)),
            },
            'tier2': {
                'semantic_similarity': sem_sim_map.get(tid),
                'e2e_latency_ms':      r.get('timings_ms', {}).get('total_e2e'),
                'tokens':              r.get('tokens_estimated', {}).get('total'),
                'latency_analyze_ms':  r.get('timings_ms', {}).get('analyze_query'),
                'latency_gen_ms':      r.get('timings_ms', {}).get('generation'),
                'latency_hcheck_ms':   r.get('timings_ms', {}).get('hallucination_check'),
                'latency_rerank_ms':   r.get('timings_ms', {}).get('reranking'),
                'tok_analyze_in':      r.get('tokens_estimated', {}).get('analyze_in'),
                'tok_analyze_out':     r.get('tokens_estimated', {}).get('analyze_out'),
                'tok_gen_in':          r.get('tokens_estimated', {}).get('gen_in'),
                'tok_gen_out':         r.get('tokens_estimated', {}).get('gen_out'),
                'tok_hcheck_in':       r.get('tokens_estimated', {}).get('hcheck_in'),
                'tok_hcheck_out':      r.get('tokens_estimated', {}).get('hcheck_out'),
            },
        }
        record['detected_e_type'] = classify_e_type(record)
        per_case.append(record)

    # ── Build aggregate ───────────────────────────────────────────────────────
    _d1_valid = [float(v) for v in d1_fc_scores if _is_valid_num(v)]
    _d_valid  = [float(v) for v in d_all_fc if _is_valid_num(v)]

    agg_hit10 = retriever_ranx.get(f'hit_rate@{ret_k}')
    if agg_hit10 is None:
        agg_hit10 = safe_mean(list(per_case_hit10.values()))
    agg_rec10 = retriever_ranx.get(f'recall@{ret_k}')
    if agg_rec10 is None:
        agg_rec10 = safe_mean(list(per_case_rec10.values()))

    agg_hit5 = reranker_ranx.get(f'hit_rate@{rer_k}')
    if agg_hit5 is None:
        agg_hit5 = safe_mean(list(per_case_hit5.values()))
    agg_rec5 = reranker_ranx.get(f'recall@{rer_k}')
    if agg_rec5 is None:
        agg_rec5 = safe_mean(list(per_case_rec5.values()))
    agg_mrr = reranker_ranx.get(f'mrr@{rer_k}')
    if agg_mrr is None:
        agg_mrr = safe_mean(list(per_case_mrr.values()))

    aggregate = {
        'tier1_retriever': {
            'hit_rate@10':    round(float(agg_hit10), 4) if agg_hit10 is not None else None,
            'recall@10':      round(float(agg_rec10), 4) if agg_rec10 is not None else None,
            'context_recall': safe_mean(context_recalls),
        },
        'tier1_reranker': {
            'hit_rate@5':        round(float(agg_hit5), 4) if agg_hit5 is not None else None,
            'recall@5':          round(float(agg_rec5), 4) if agg_rec5 is not None else None,
            'mrr':               round(float(agg_mrr), 4)  if agg_mrr is not None else None,
            'context_precision': safe_mean(context_precisions),
        },
        'tier1_generator': {
            'faithfulness':        safe_mean(faithfulness_scores),
            'answer_relevancy':    safe_mean(answer_relevancy_scores),
            'factual_consistency': safe_mean(factual_consistency_scores),
            'hcheck_parse_errors': sum(
                1 for r in per_case if r['tier1_generator']['hcheck_parse_error']
            ),
        },
        'tier2_pipeline': {
            'semantic_similarity_mean': safe_mean(sem_sim_scores),
            'e2e_latency_mean_ms':      safe_mean(e2e_latencies),
            'tokens_per_query_mean':    safe_mean(tokens_per_q),
            'latency_analyze_mean_ms':  safe_mean([r.get('timings_ms', {}).get('analyze_query')       for r in ok_results]),
            'latency_gen_mean_ms':      safe_mean([r.get('timings_ms', {}).get('generation')          for r in ok_results]),
            'latency_hcheck_mean_ms':   safe_mean([r.get('timings_ms', {}).get('hallucination_check') for r in ok_results]),
            'latency_rerank_mean_ms':   safe_mean([r.get('timings_ms', {}).get('reranking')           for r in ok_results]),
            'tok_analyze_in_mean':      safe_mean([r.get('tokens_estimated', {}).get('analyze_in')    for r in ok_results]),
            'tok_analyze_out_mean':     safe_mean([r.get('tokens_estimated', {}).get('analyze_out')   for r in ok_results]),
            'tok_gen_in_mean':          safe_mean([r.get('tokens_estimated', {}).get('gen_in')        for r in ok_results]),
            'tok_gen_out_mean':         safe_mean([r.get('tokens_estimated', {}).get('gen_out')       for r in ok_results]),
            'tok_hcheck_in_mean':       safe_mean([r.get('tokens_estimated', {}).get('hcheck_in')     for r in ok_results]),
            'tok_hcheck_out_mean':      safe_mean([r.get('tokens_estimated', {}).get('hcheck_out')    for r in ok_results]),
        },
        'model_consistency': {
            'inconsistent_cases': model_inconsistent,
            'total_inconsistent': len(model_inconsistent),
        },
        'd_self_bias_group': {
            'n_cases':                  len(_d_valid),
            'factual_consistency_mean': safe_mean(_d_valid),
            'factual_consistency_stdev': round(statistics.stdev(_d_valid), 4)
                                         if len(_d_valid) >= 2 else None,
        },
        'd1_self_consistency': {
            'n_runs':                       len(_d1_valid),
            'factual_consistency_mean':     safe_mean(_d1_valid),
            'factual_consistency_variance': safe_variance(_d1_valid),
            'factual_consistency_stdev':    round(statistics.stdev(_d1_valid), 4)
                                            if len(_d1_valid) >= 2 else None,
            'generated_answers_unique':     len(set(a for a in d1_gen_answers if a)),
            'scores_per_run':               _d1_valid,
        },
        'e_type_detection': {
            'detected_E1': [r['test_id'] for r in per_case if r.get('detected_e_type') == 'E1'],
            'detected_E2': [r['test_id'] for r in per_case if r.get('detected_e_type') == 'E2'],
            'thresholds':  {
                'component_pass': COMPONENT_PASS_THRESHOLD,
                'pipeline_pass':  PIPELINE_PASS_THRESHOLD,
            },
        },
    }

    # ── Save ──────────────────────────────────────────────────────────────────
    strategy = cfg.get('strategy', STRATEGY)
    metrics_path = os.path.join(
        RESULTS_DIR,
        f'metrics_{strategy}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json',
    )
    output = {
        'run_id':         run_id,
        'collected_from': collected_path,
        'config':         cfg,
        'aggregate':      aggregate,
        'per_test_case':  per_case,
    }
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    # ── Print summary ─────────────────────────────────────────────────────────
    print()
    print('=' * 60)
    print(f'AGGREGATE METRICS (Strategy: {strategy})')
    print('=' * 60)
    print('  RETRIEVER (Pre-Rerank Top-10):')
    print(f"    Hit Rate@10       : {aggregate['tier1_retriever']['hit_rate@10']}")
    print(f"    Recall@10         : {aggregate['tier1_retriever']['recall@10']}")
    print(f"    Context Recall    : {aggregate['tier1_retriever']['context_recall']}")
    print('  RERANKER (Post-Rerank Top-5):')
    print(f"    Hit Rate@5        : {aggregate['tier1_reranker']['hit_rate@5']}")
    print(f"    Recall@5          : {aggregate['tier1_reranker']['recall@5']}")
    print(f"    MRR               : {aggregate['tier1_reranker']['mrr']}")
    print(f"    Context Precision : {aggregate['tier1_reranker']['context_precision']}")
    print('  GENERATOR:')
    print(f"    Faithfulness      : {aggregate['tier1_generator']['faithfulness']}")
    print(f"    Answer Relevancy  : {aggregate['tier1_generator']['answer_relevancy']}")
    print(f"    Factual Consist.  : {aggregate['tier1_generator']['factual_consistency']}")
    print('  PIPELINE:')
    print(f"    Semantic Sim      : {aggregate['tier2_pipeline']['semantic_similarity_mean']}")
    print(f"    Avg E2E (ms)      : {aggregate['tier2_pipeline']['e2e_latency_mean_ms']}")
    print(f"    Avg Tokens/Q      : {aggregate['tier2_pipeline']['tokens_per_query_mean']}")
    if model_inconsistent:
        print(f'\n  ⚠ Pipeline model swap detected in: {model_inconsistent}')
    print('=' * 60)
    print(f'\n[compute] Metrics saved: {metrics_path}')
    print('[compute] Tiếp theo:')
    print('    python3 -m eval.phase4_report.generate_report')
    return metrics_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Eval Phase 3: Compute Metrics')
    parser.add_argument(
        '--collected', type=str, default=None,
        help='Path to specific collected JSON file (default: latest for active strategy)',
    )
    args = parser.parse_args()
    compute(collected_path=args.collected)
