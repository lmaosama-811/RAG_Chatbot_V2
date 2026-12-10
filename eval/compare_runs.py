"""
eval/compare_runs.py
======================
Đọc các file metrics_*.json trong eval/results/, gom nhóm theo strategy
và xuất bảng tổng hợp kết quả.

Chạy lệnh:
    python3 -m eval.compare_runs
"""
import sys, os, glob, json
from datetime import datetime

EVAL_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(EVAL_DIR, '..'))
sys.path.insert(0, PROJECT_ROOT)

from eval.config import RESULTS_DIR


def _fmt(v, decimals=3) -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f'{float(v):.{decimals}f}'
    return 'N/A'


def run():
    files = [
        f for f in glob.glob(os.path.join(RESULTS_DIR, 'metrics_*.json'))
        if os.path.basename(f).startswith('metrics_')
    ]
    if not files:
        print(f"[compare] Không tìm thấy metrics_*.json trong {RESULTS_DIR}")
        return

    strat_files = {}
    for f in sorted(files, key=os.path.getmtime):
        try:
            with open(f, 'r', encoding='utf-8') as jf:
                data = json.load(jf)
            strat = data.get('config', {}).get('strategy', 'unknown').lower()
            strat_files[strat] = (f, data)
        except Exception:
            continue

    if not strat_files:
        print("[compare] Không thể đọc metrics từ các file tìm thấy.")
        return

    print("=" * 95)
    print(" BẢNG TỔNG HỢP BENCHMARK ĐÁNH GIÁ RAG (LUẬT ĐẤT ĐAI)")
    print("=" * 95)

    strategies = ['hierarchical', 'semantic', 'hybrid']
    for s in strat_files:
        if s not in strategies:
            strategies.append(s)

    rows = []
    for s in strategies:
        if s not in strat_files:
            continue
        filepath, data = strat_files[s]
        agg    = data.get('aggregate', {})
        t1_ret = agg.get('tier1_retriever', {})
        t1_rer = agg.get('tier1_reranker', {})
        t1_gen = agg.get('tier1_generator', {})
        t2_pip = agg.get('tier2_pipeline', {})

        rows.append({
            'strategy':          s,
            'file':              os.path.basename(filepath),
            'hit10':             t1_ret.get('hit_rate@10', t1_ret.get('hit_rate@5')),
            'recall10':          t1_ret.get('recall@10'),
            'context_recall':    t1_ret.get('context_recall'),
            'hit5':              t1_rer.get('hit_rate@5'),
            'mrr':               t1_rer.get('mrr'),
            'context_precision': t1_rer.get('context_precision'),
            'faithfulness':      t1_gen.get('faithfulness'),
            'answer_relevancy':  t1_gen.get('answer_relevancy'),
            'semantic_sim':      t2_pip.get('semantic_similarity_mean'),
            'latency_s':         round((t2_pip.get('e2e_latency_mean_ms') or 0.0) / 1000, 2),
            'tokens':            int(round(t2_pip.get('tokens_per_query_mean') or 0.0)),
        })

    md_table = [
        "| Strategy | Hit@10 | Rec@10 | Ctx Recall | Hit@5 | MRR@5 | Ctx Precision | Faithfulness | Ans Relevancy | SemSim | Latency | Tokens/Q |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in rows:
        md_table.append(
            f"| **{r['strategy'].capitalize()}** | "
            f"{_fmt(r['hit10'])} | "
            f"{_fmt(r['recall10'])} | "
            f"{_fmt(r['context_recall'])} | "
            f"{_fmt(r['hit5'])} | "
            f"{_fmt(r['mrr'])} | "
            f"{_fmt(r['context_precision'])} | "
            f"{_fmt(r['faithfulness'])} | "
            f"{_fmt(r['answer_relevancy'])} | "
            f"{_fmt(r['semantic_sim'])} | "
            f"{r['latency_s']}s | "
            f"{r['tokens']} |"
        )

    table_str = "\n".join(md_table)
    print(table_str)
    print("=" * 95)

    out_md = os.path.join(RESULTS_DIR, 'strategy_comparison.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write("# Báo Cáo Tổng Hợp Đánh Giá RAG (Luật Đất Đai)\n\n")
        f.write(f"Thời gian tạo: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## 1. Bảng Tổng Hợp Kết Quả\n\n")
        f.write(table_str)
        f.write("\n\n## 2. Chi Tiết File Nguồn\n\n")
        for r in rows:
            f.write(f"- **{r['strategy'].capitalize()}**: `{r['file']}`\n")

    print(f"\n[compare] Báo cáo so sánh đã được lưu tại: {out_md}\n")


if __name__ == '__main__':
    run()
