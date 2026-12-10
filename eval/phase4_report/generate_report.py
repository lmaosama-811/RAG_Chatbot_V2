"""
eval/phase4_report/generate_report.py
========================================
PHASE 4: Tạo báo cáo Markdown từ metrics JSON cho tập đánh giá Luật Đất Đai.

INPUT  : eval/results/metrics_<strategy>_YYYYMMDD_HHMMSS.json (mới nhất theo strategy)
         eval/data/qa_pairs.json
OUTPUT : eval/results/report_<strategy>_YYYYMMDD_HHMMSS.md

Chạy lệnh:
    python3 -m eval.phase4_report.generate_report
    python3 -m eval.phase4_report.generate_report --metrics eval/results/metrics_hierarchical_....json
"""
import sys, os, json, glob, math, statistics, argparse
from datetime import datetime

EVAL_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(EVAL_DIR, '../..'))
sys.path.insert(0, PROJECT_ROOT)
EVAL_PACKAGE = os.path.dirname(EVAL_DIR)
sys.path.insert(0, EVAL_PACKAGE)

from eval.config import QA_PAIRS_PATH, RESULTS_DIR, DOCUMENT_DIR, STRATEGY


def find_latest_metrics(strategy: str = STRATEGY) -> str:
    strat_files = glob.glob(os.path.join(RESULTS_DIR, f'metrics_{strategy}_*.json'))
    if strat_files:
        return max(strat_files, key=os.path.getmtime)

    files = [
        f for f in glob.glob(os.path.join(RESULTS_DIR, 'metrics_*.json'))
        if os.path.basename(f).startswith('metrics_')
    ]
    if not files:
        raise FileNotFoundError(
            f'Không tìm thấy metrics_*.json trong: {RESULTS_DIR}\n'
            f'Chạy phase3 trước: python3 -m eval.phase3_compute.compute_metrics'
        )
    return max(files, key=os.path.getmtime)


def load_latest_optional(prefix: str, strategy: str):
    """
    Tìm file isolated metrics mới nhất khớp đúng với strategy của file metrics chính.
    """
    strat_files = glob.glob(os.path.join(RESULTS_DIR, f'{prefix}_{strategy}_*.json'))
    if strat_files:
        path = max(strat_files, key=os.path.getmtime)
        print(f'[report] Optional loaded: {os.path.basename(path)}')
        with open(path, encoding='utf-8') as f:
            return json.load(f)

    # Fallback cho các file cũ chưa có strategy trong tên file
    legacy_files = glob.glob(os.path.join(RESULTS_DIR, f'{prefix}_*.json'))
    for path in sorted(legacy_files, key=os.path.getmtime, reverse=True):
        try:
            with open(path, encoding='utf-8') as f:
                data = json.load(f)
            file_strat = data.get('config', {}).get('strategy')
            if file_strat in (None, strategy):
                print(f'[report] Optional loaded (legacy): {os.path.basename(path)}')
                return data
        except Exception:
            continue
    return None


def _is_valid_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(float(v))


def fmt(v, decimals=4) -> str:
    """
    Format mọi giá trị số đồng nhất về thang số thực (hoặc số nguyên khi decimals=0),
    không bao giờ trộn lẫn kiểu hiển thị nhị phân int 0/1 với float 0.50 trên cùng cột.
    """
    if not _is_valid_num(v):
        return 'N/A'
    if decimals == 0:
        return f'{int(round(float(v)))}'
    return f'{float(v):.{decimals}f}'


def score_badge(v, thresholds=((0.8, '🟢'), (0.5, '🟡'), (0.0, '🔴'))) -> str:
    if not _is_valid_num(v):
        return '⚪'
    fv = float(v)
    for threshold, badge in thresholds:
        if fv >= threshold:
            return badge
    return '🔴'


def ms_to_s(v) -> str:
    if not _is_valid_num(v):
        return 'N/A'
    return f'{float(v) / 1000:.2f}s'


def safe_mean(lst) -> float | None:
    vals = [float(x) for x in lst if _is_valid_num(x)]
    return round(float(statistics.mean(vals)), 4) if vals else None


def detect_corpus_label() -> str:
    """Tự động nhận diện tên bộ tài liệu đánh giá trong eval/data/document/."""
    if os.path.isdir(DOCUMENT_DIR):
        docs = sorted(
            f for f in os.listdir(DOCUMENT_DIR)
            if os.path.isfile(os.path.join(DOCUMENT_DIR, f))
            and f.lower().endswith(('.pdf', '.docx', '.doc', '.txt'))
        )
        if docs:
            if any('đất_đai' in f.lower() or 'dat_dai' in f.lower() for f in docs):
                return f"Luật Đất Đai ({', '.join(docs)})"
            return ', '.join(docs)
    return 'Luật Đất Đai'


def run(metrics_path: str = None):
    if metrics_path is None:
        metrics_path = find_latest_metrics(STRATEGY)
    print(f'[report] Using: {metrics_path}')

    with open(metrics_path, 'r', encoding='utf-8') as f:
        metrics = json.load(f)

    qa_pairs = []
    if os.path.exists(QA_PAIRS_PATH):
        with open(QA_PAIRS_PATH, 'r', encoding='utf-8') as f:
            qa_pairs = json.load(f)

    agg      = metrics['aggregate']
    per      = metrics['per_test_case']
    cfg      = metrics.get('config', {})
    rid      = metrics.get('run_id', 'unknown')
    strategy = cfg.get('strategy', STRATEGY)

    gen_metrics    = load_latest_optional('generator_metrics', strategy)
    rerank_metrics = load_latest_optional('reranker_metrics', strategy)
    gen_per_map    = {r['test_id']: r for r in gen_metrics['per_case']}    if gen_metrics    else {}
    rerank_per_map = {r['test_id']: r for r in rerank_metrics['per_case']} if rerank_metrics else {}

    group_stats: dict = {}
    for r in per:
        g = r.get('group', 'unknown')
        group_stats.setdefault(g, []).append(r)

    lines = []
    def ln(s=''):
        lines.append(s)

    def hr():
        ln('---')
        ln()

    corpus_label = detect_corpus_label()

    # ═══════════════════════════════════════════════════════════════
    # HEADER
    # ═══════════════════════════════════════════════════════════════
    ln('# 📊 RAG Evaluation Report')
    ln()
    ln(f'> Báo cáo tự động từ pipeline đánh giá RAG — **{corpus_label}**')
    ln()
    ln('| | |')
    ln('|---|---|')
    ln(f'| **Run ID** | `{rid}` |')
    ln(f'| **Generated** | {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} |')
    ln(f'| **Strategy** | `{strategy}` |')
    ln(f'| **Top-K / Rerank-K** | {cfg.get("top_k", "?")} / {cfg.get("rerank_top_k", "?")} |')
    ln(f'| **Rerank Threshold** | {cfg.get("rerank_threshold", "—")} |')
    ln(f'| **Temperature** | {cfg.get("temperature", "?")} |')
    ln(f'| **Judge Model** | `{cfg.get("judge_model", "same_as_generator")}` |')
    ln(f'| **Test Cases** | {len(per)} |')
    ln()

    # ── Model consistency & Judge warnings (đã sửa đúng logic) ────
    pipeline_swaps = [
        r['test_id'] for r in per
        if r.get('model_consistent', True) is False
    ]
    configured_independent_judge = cfg.get('judge_model') not in (None, '', 'same_as_generator')
    unexpected_self_judge = [
        r['test_id'] for r in per
        if configured_independent_judge
        and not r.get('group', '').startswith('D')
        and r.get('self_judge') is True
    ]
    bias_test_invalid = [
        r['test_id'] for r in per
        if r.get('group', '').startswith('D')
        and r.get('self_judge') is False
    ]

    if pipeline_swaps:
        ln('> [!WARNING]')
        ln(f'> **Pipeline Model Swap** — Model của `analyze_query` khác `generation` tại: `{", ".join(pipeline_swaps)}`')
        ln()
    if unexpected_self_judge:
        ln('> [!WARNING]')
        ln(f'> **Self-Judge Không Mong Muốn** — Judge trùng với Generator ở nhóm ngoài D* tại: `{", ".join(unexpected_self_judge)}`')
        ln()
    if bias_test_invalid:
        ln('> [!WARNING]')
        ln(f'> **Bias Test Không Hợp Lệ** — Nhóm D* không dùng cùng model với Generator tại: `{", ".join(bias_test_invalid)}`')
        ln()

    hr()

    # ═══════════════════════════════════════════════════════════════
    # SECTION 1: EXECUTIVE SUMMARY — SCORECARD
    # ═══════════════════════════════════════════════════════════════
    ln('## 1. Executive Summary — Scorecard')
    ln()
    ln('> 🟢 ≥ 0.80 · 🟡 ≥ 0.50 · 🔴 < 0.50 · ⚪ N/A')
    ln()

    t1r_agg = agg.get('tier1_retriever', {})
    t1k_agg = agg.get('tier1_reranker', {})
    t1g_agg = agg.get('tier1_generator', {})
    t2_agg  = agg.get('tier2_pipeline', {})

    hr10  = t1r_agg.get('hit_rate@10', t1r_agg.get('hit_rate@5'))
    rec10 = t1r_agg.get('recall@10')
    crc   = t1r_agg.get('context_recall')

    hr5   = t1k_agg.get('hit_rate@5')
    rec5  = t1k_agg.get('recall@5')
    mrr   = t1k_agg.get('mrr')
    cpc   = t1k_agg.get('context_precision')

    fth   = t1g_agg.get('faithfulness')
    anr   = t1g_agg.get('answer_relevancy')
    fct   = t1g_agg.get('factual_consistency')

    sem   = t2_agg.get('semantic_similarity_mean')
    lat   = t2_agg.get('e2e_latency_mean_ms')
    tok   = t2_agg.get('tokens_per_query_mean')

    ln('### 🔍 Retriever *(Pre-Rerank Candidate Pool @10)*')
    ln()
    ln('| Metric | Score | Status |')
    ln('|--------|------:|--------|')
    ln(f'| Hit Rate@10 *(ranx)* | **{fmt(hr10, 3)}** | {score_badge(hr10)} |')
    ln(f'| Recall@10 *(ranx, continuous)* | **{fmt(rec10, 3)}** | {score_badge(rec10)} |')
    ln(f'| Context Recall *(RAGAs @10)* | **{fmt(crc, 3)}** | {score_badge(crc)} |')
    ln()

    ln('### 📐 Reranker *(Post-Rerank Filtered Pool @5)*')
    ln()
    ln('| Metric | Score | Status |')
    ln('|--------|------:|--------|')
    ln(f'| Hit Rate@5 *(ranx)* | **{fmt(hr5, 3)}** | {score_badge(hr5)} |')
    ln(f'| Recall@5 *(ranx, continuous)* | **{fmt(rec5, 3)}** | {score_badge(rec5)} |')
    ln(f'| MRR@5 *(ranx)* | **{fmt(mrr, 3)}** | {score_badge(mrr)} |')
    ln(f'| Context Precision *(RAGAs @5)* | **{fmt(cpc, 3)}** | {score_badge(cpc)} |')
    ln()

    ln('### ✍️ Generator')
    ln()
    ln('| Metric | Score | Status |')
    ln('|--------|------:|--------|')
    ln(f'| Faithfulness *(RAGAs)* | **{fmt(fth, 3)}** | {score_badge(fth)} |')
    ln(f'| Answer Relevancy *(RAGAs)* | **{fmt(anr, 3)}** | {score_badge(anr)} |')
    ln(f'| Factual Consistency *(prod HCheck)* | **{fmt(fct, 3)}** | {score_badge(fct)} |')
    ln()

    ln('### 🌐 End-to-End Pipeline')
    ln()
    ln('| Metric | Value | Status |')
    ln('|--------|------:|--------|')
    ln(f'| Semantic Similarity | **{fmt(sem, 3)}** | {score_badge(sem)} |')
    ln(f'| Avg E2E Latency | **{ms_to_s(lat)}** | — |')
    ln(f'| Avg Tokens / Query | **{fmt(tok, 0)}** | — |')
    ln()

    hr()

    # ═══════════════════════════════════════════════════════════════
    # SECTION 2: PER-GROUP BREAKDOWN
    # ═══════════════════════════════════════════════════════════════
    ln('## 2. Kết Quả Theo Nhóm (Group Breakdown)')
    ln()
    ln('| Group | N | Hit@10 | Rec@10 | CtxRec | Hit@5 | MRR@5 | CtxPre | Faith | AnsRel | SemSim | HCheck |')
    ln('|-------|--:|-------:|-------:|-------:|------:|------:|-------:|------:|-------:|-------:|-------:|')

    for g in sorted(group_stats.keys()):
        rs = group_stats[g]
        n  = len(rs)
        def gavg(fn):
            return safe_mean([fn(r) for r in rs])

        g_hr10  = gavg(lambda r: r['tier1_retriever'].get('hit_rate@10', r.get('hit_rate_10')))
        g_rec10 = gavg(lambda r: r['tier1_retriever'].get('recall@10'))
        g_crc   = gavg(lambda r: r['tier1_retriever'].get('context_recall'))
        g_hr5   = gavg(lambda r: r['tier1_reranker'].get('hit_rate@5', r.get('hit_rate_5')))
        g_mrr   = gavg(lambda r: r['tier1_reranker'].get('mrr', r.get('mrr')))
        g_cpc   = gavg(lambda r: r['tier1_reranker'].get('context_precision'))
        g_fth   = gavg(lambda r: r['tier1_generator'].get('faithfulness'))
        g_anr   = gavg(lambda r: r['tier1_generator'].get('answer_relevancy'))
        g_sem   = gavg(lambda r: r['tier2'].get('semantic_similarity'))
        g_hck   = gavg(lambda r: r['tier1_generator'].get('factual_consistency'))

        def cell(v):
            return f'{score_badge(v)}{fmt(v, 2)}' if _is_valid_num(v) else '—'

        ln(
            f'| `{g}` | {n} '
            f'| {cell(g_hr10)} '
            f'| {cell(g_rec10)} '
            f'| {cell(g_crc)} '
            f'| {cell(g_hr5)} '
            f'| {cell(g_mrr)} '
            f'| {cell(g_cpc)} '
            f'| {cell(g_fth)} '
            f'| {cell(g_anr)} '
            f'| {cell(g_sem)} '
            f'| {cell(g_hck)} |'
        )
    ln()

    hr()

    # ═══════════════════════════════════════════════════════════════
    # SECTION 3: MERGED PER-CASE TABLE
    # ═══════════════════════════════════════════════════════════════
    ln('## 3. Bảng Chi Tiết Từng Test Case')
    ln()
    ln('> **Chú giải metric:** 🟢 ≥ 0.80 · 🟡 ≥ 0.50 · 🔴 < 0.50 · 🔧 HCheck JSON parse error  ')
    ln('> **Hệ quy chiếu:** `Rec@10` / `CtxRec` đánh giá Retriever trên Top-10 trước rerank; '
       '`Hit@5` / `MRR` / `CtxPre` đánh giá Reranker trên Top-5 sau rerank.')
    ln()

    ln('| ID | Group | Rec@10 | CtxRec | Hit@5 | MRR | CtxPre | Faith | AnsRel | HCheck | SemSim '
       '| E2E | Tokens '
       '| Faith_iso | AnsRel_iso | CtxPre_iso | MRR_iso |')
    ln('|----|-------|-------:|-------:|------:|----:|-------:|------:|-------:|-------:|-------:'
       '|----:|-------:'
       '|----------:|-----------:|-----------:|--------:|')

    for r in per:
        tid = r['test_id']
        t1r = r['tier1_retriever']
        t1k = r['tier1_reranker']
        t1g = r['tier1_generator']
        t2  = r['tier2']
        gr  = gen_per_map.get(tid, {})
        rr  = rerank_per_map.get(tid, {})

        def c(v):
            return f'{score_badge(v)}{fmt(v, 2)}' if _is_valid_num(v) else '—'

        hck_val  = t1g.get('factual_consistency')
        hck_perr = t1g.get('hcheck_parse_error', False)
        if hck_perr:
            hck_cell = f'🔧{fmt(hck_val, 2)}' if _is_valid_num(hck_val) else '🔧N/A'
        else:
            hck_cell = c(hck_val)

        rec10_val  = t1r.get('recall@10', t1r.get('hit_rate@10', r.get('hit_rate_10')))
        hit5_val   = t1k.get('hit_rate@5', r.get('hit_rate_5'))
        mrr_val    = t1k.get('mrr', r.get('mrr'))
        faith_iso  = gr.get('faithfulness_iso')
        ansrel_iso = gr.get('answer_rel_iso')
        ctxpre_iso = rr.get('context_precision_iso')
        mrr_iso    = rr.get('mrr_iso')

        ln(
            f'| {tid} | `{r["group"]}` '
            f'| {c(rec10_val)} '
            f'| {c(t1r.get("context_recall"))} '
            f'| {c(hit5_val)} '
            f'| {c(mrr_val)} '
            f'| {c(t1k.get("context_precision"))} '
            f'| {c(t1g.get("faithfulness"))} '
            f'| {c(t1g.get("answer_relevancy"))} '
            f'| {hck_cell} '
            f'| {c(t2.get("semantic_similarity"))} '
            f'| {ms_to_s(t2.get("e2e_latency_ms"))} '
            f'| {fmt(t2.get("tokens"), 0)} '
            f'| {c(faith_iso)} '
            f'| {c(ansrel_iso)} '
            f'| {c(ctxpre_iso)} '
            f'| {c(mrr_iso)} |'
        )
    ln()

    if not (gen_metrics or rerank_metrics):
        ln('> _Cột `_iso` trống vì chưa chạy component isolated eval cho strategy này. Chạy:_')
        ln('> ```bash')
        ln('> python -m eval.phase2_collect.generator')
        ln('> python -m eval.phase2_collect.reranker')
        ln('> python -m eval.phase3_compute.compute_generator')
        ln('> python -m eval.phase3_compute.compute_reranker')
        ln('> ```')
        ln()

    report_path = os.path.join(
        RESULTS_DIR,
        f'report_{strategy}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.md',
    )
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print(f'[report] Report saved: {report_path}')
    return report_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Eval Phase 4: Generate Report')
    parser.add_argument('--metrics', type=str, default=None,
                        help='Path to metrics JSON (default: latest for active strategy)')
    args = parser.parse_args()
    run(metrics_path=args.metrics)
