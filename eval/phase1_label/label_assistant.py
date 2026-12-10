"""
eval/phase1_label/label_assistant.py
=======================================
PHASE 1: LLM gợi ý golden_chunk_ids cho từng test case.

INPUT  : eval/data/chunks_dump.json   (từ phase0b)
         eval/data/qa_pairs.json      (template với question + golden_answer đã điền)
OUTPUT : eval/data/qa_pairs.json      (cập nhật thêm field label_suggestions)

Chạy lệnh:
    python3 -m eval.phase1_label.label_assistant

Quy trình:
    1. Đọc toàn bộ chunks từ chunks_dump.json
    2. Với mỗi question trong qa_pairs chưa có golden_chunk_ids:
       a. Gửi LLM danh sách chunk previews + câu hỏi
       b. LLM gợi ý: chunk nào chứa thông tin trả lời câu hỏi?
       c. Lưu suggestions vào field "label_suggestions" trong qa_pairs.json
    3. HUMAN tự đọc suggestions, verify, và điền vào "golden_chunk_ids"

SAU KHI CHẠY:
    Mở eval/data/qa_pairs.json, với mỗi câu hỏi:
    1. Đọc label_suggestions.relevant_chunk_ids
    2. Tra cứu chunk đó trong chunks_dump.json để xem full content
    3. Nếu đúng: copy vào golden_chunk_ids
    4. Nếu sai/thiếu: tự tìm thêm từ chunks_dump.json
    5. Xóa field label_suggestions sau khi đã confirm (optional)
"""
import sys, os, json, re

EVAL_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(EVAL_DIR, '../..'))
sys.path.insert(0, PROJECT_ROOT)

EVAL_PACKAGE = os.path.dirname(EVAL_DIR)
sys.path.insert(0, EVAL_PACKAGE)

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS

from app.model import llm, embeddings
from app.service.RAG_services.RAG_service import RAGService
from eval.config import CHUNKS_DUMP_PATH, FAISS_INDEX_DIR, QA_PAIRS_PATH


LABEL_SYSTEM_PROMPT = (
    'Bạn là chuyên gia phân tích tài liệu pháp lý (Luật Đất Đai). '
    'Nhiệm vụ: xác định chính xác các chunk_id trong danh sách ứng viên chứa thông tin trực tiếp '
    'cần thiết để trả lời câu hỏi (và khớp với golden_answer nếu có). '
    'Chỉ chọn chunk TRỰC TIẾP chứa căn cứ trả lời, không chọn chunk chỉ liên quan gián tiếp.'
)

LABEL_USER_TEMPLATE = """DANH SÁCH CHUNKS ỨNG VIÊN (đã lọc top liên quan nhất từ toàn bộ corpus):
{chunks_text}

CÂU HỎI: {question}
{golden_answer_block}
Trả lời đúng định dạng JSON (không thêm markdown code block):
{{
  "relevant_chunk_ids": ["chunk_XXXX", "chunk_YYYY"],
  "reasoning": "Giải thích ngắn tại sao chọn các chunks này"
}}"""


def build_candidate_retriever(chunks: list):
    """
    Tận dụng hybrid search (BM25 + FAISS RRF của RAGService) để lọc ứng viên từ toàn bộ corpus
    (tránh lỗi cũ chỉ cắt 40 chunks đầu tiên khiến các điều luật phía sau không bao giờ được gán nhãn).
    Nếu chưa có FAISS index thì fallback sang BM25 trên toàn bộ chunks_dump.
    """
    docs = [
        Document(
            page_content=c['content'],
            metadata={**(c.get('metadata') or {}), 'chunk_id': c['chunk_id']},
        )
        for c in chunks
    ]
    bm25_retriever = BM25Retriever.from_documents(docs, k=25)

    faiss_retriever = None
    index_faiss = os.path.join(FAISS_INDEX_DIR, 'index.faiss')
    if os.path.exists(index_faiss):
        try:
            vs = FAISS.load_local(
                FAISS_INDEX_DIR, embeddings, allow_dangerous_deserialization=True
            )
            faiss_retriever = vs.as_retriever(search_kwargs={'k': 25})
        except Exception as e:
            print(f'[label] Không load được FAISS index ({e}), fallback dùng BM25.')

    rag = RAGService(load_global=False) if faiss_retriever is not None else None
    return bm25_retriever, faiss_retriever, rag


def select_candidate_chunks(
    chunks: list,
    chunks_map: dict,
    question: str,
    golden_answer: str,
    bm25_retriever,
    faiss_retriever,
    rag,
    top_n: int = 25,
) -> list:
    """Lọc top_n chunks liên quan nhất từ toàn bộ tập tài liệu cho câu hỏi."""
    if len(chunks) <= top_n:
        return chunks

    queries = [question]
    if golden_answer:
        queries.append(f"{question} {golden_answer[:300]}")

    candidate_ids = []
    if rag is not None and faiss_retriever is not None:
        retrieved_docs = rag.multi_query_hybrid_search(
            question=question,
            bm25=bm25_retriever,
            faiss=faiss_retriever,
            generated_queries=queries,
            top_k=top_n,
        )
        for d in retrieved_docs:
            cid = d.metadata.get('chunk_id')
            if not cid and 'chunk_index' in d.metadata:
                cid = f"chunk_{d.metadata['chunk_index']:04d}"
            if cid and cid in chunks_map and cid not in candidate_ids:
                candidate_ids.append(cid)
    else:
        for q in queries:
            for d in bm25_retriever.invoke(q):
                cid = d.metadata.get('chunk_id')
                if cid and cid in chunks_map and cid not in candidate_ids:
                    candidate_ids.append(cid)

    return [chunks_map[cid] for cid in candidate_ids[:top_n]]


def format_chunks_for_prompt(candidate_chunks: list, max_chars_per_chunk: int = 700) -> str:
    """Format danh sách chunks ứng viên kèm metadata tiêu đề để LLM dễ định vị điều khoản."""
    lines = []
    for c in candidate_chunks:
        meta = c.get('metadata') or {}
        headers = ' > '.join(
            str(meta[h]) for h in ('Header 1', 'Header 2', 'Header 3', 'Header 4') if meta.get(h)
        )
        file_name = meta.get('file_name', '')
        header_info = f" [{file_name} | {headers}]" if (file_name or headers) else ""
        snippet = c['content'][:max_chars_per_chunk].replace('\n', ' ').strip()
        if len(c['content']) > max_chars_per_chunk:
            snippet += ' ...'
        lines.append(f"- {c['chunk_id']}{header_info}: {snippet}")
    return '\n'.join(lines)


def suggest_chunks(
    chunks: list,
    chunks_map: dict,
    question: str,
    golden_answer: str,
    bm25_retriever,
    faiss_retriever,
    rag,
) -> dict:
    """Gửi LLM gợi ý golden chunk IDs cho 1 câu hỏi."""
    candidates = select_candidate_chunks(
        chunks, chunks_map, question, golden_answer, bm25_retriever, faiss_retriever, rag
    )
    chunks_text = format_chunks_for_prompt(candidates)
    golden_block = f"CÂU TRẢ LỜI CHUẨN (THAM CHIẾU): {golden_answer}\n" if golden_answer else ""
    user_content = LABEL_USER_TEMPLATE.format(
        chunks_text=chunks_text,
        question=question,
        golden_answer_block=golden_block,
    )

    prompt = [
        {'role': 'system', 'content': LABEL_SYSTEM_PROMPT},
        {'role': 'user', 'content': user_content},
    ]
    response = llm.invoke(prompt)
    raw = (
        response.content
        if isinstance(response.content, str)
        else str(response.content)
    ).strip()

    # Strip markdown code block nếu LLM thêm vào
    if raw.startswith('```'):
        raw = '\n'.join(raw.split('\n')[1:-1])

    # Parse JSON & chỉ giữ các chunk_id tồn tại thực sự trong corpus
    json_match = re.search(r'\{.*\}', raw, re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group())
            valid_ids = [
                cid for cid in parsed.get('relevant_chunk_ids', [])
                if cid in chunks_map
            ]
            return {
                'relevant_chunk_ids': valid_ids,
                'reasoning': parsed.get('reasoning', ''),
            }
        except json.JSONDecodeError:
            pass

    return {
        'relevant_chunk_ids': [],
        'reasoning': f'Parse lỗi. Raw response: {raw[:300]}'
    }


def run():
    # Load chunks
    if not os.path.exists(CHUNKS_DUMP_PATH):
        raise FileNotFoundError(
            f'Không tìm thấy: {CHUNKS_DUMP_PATH}\n'
            f'Chạy phase0b trước: python3 -m eval.phase0_setup.dump_chunks'
        )
    with open(CHUNKS_DUMP_PATH, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    chunks_map = {c['chunk_id']: c for c in chunks}
    print(f'[label] Loaded {len(chunks)} chunks')
    bm25_retriever, faiss_retriever, rag = build_candidate_retriever(chunks)

    # Load qa_pairs
    if not os.path.exists(QA_PAIRS_PATH):
        raise FileNotFoundError(
            f'Không tìm thấy: {QA_PAIRS_PATH}\n'
            f'Tạo file qa_pairs.json với các test cases trước.'
        )
    with open(QA_PAIRS_PATH, 'r', encoding='utf-8') as f:
        qa_pairs = json.load(f)
    print(f'[label] Loaded {len(qa_pairs)} questions')

    # Label từng câu hỏi chưa có golden_chunk_ids
    updated = False
    for i, qa in enumerate(qa_pairs, 1):
        existing = qa.get('golden_chunk_ids', [])
        # Skip nếu đã có chunk IDs thực (không phải placeholder)
        has_real_ids = existing and not any('FILL' in str(c) or 'TODO' in str(c) for c in existing)
        if has_real_ids:
            print(f'[label] [{i}/{len(qa_pairs)}] {qa["id"]}: skip (đã có golden_chunk_ids)')
            continue

        print(f'[label] [{i}/{len(qa_pairs)}] {qa["id"]}: labeling...')
        suggestion = suggest_chunks(
            chunks,
            chunks_map,
            qa['question'],
            qa.get('golden_answer', ''),
            bm25_retriever,
            faiss_retriever,
            rag,
        )
        qa['label_suggestions'] = suggestion
        updated = True
        print(f'  → Gợi ý: {suggestion.get("relevant_chunk_ids", [])}')
        print(f'  → Lý do: {suggestion.get("reasoning", "")[:100]}')

    if updated:
        with open(QA_PAIRS_PATH, 'w', encoding='utf-8') as f:
            json.dump(qa_pairs, f, ensure_ascii=False, indent=2)
        print(f'\n[label] Đã lưu suggestions vào: {QA_PAIRS_PATH}')
        print()
        print('[label] VIỆC CỦA HUMAN SAU KHI CHẠY:')
        print('  1. Mở eval/data/qa_pairs.json')
        print('  2. Với mỗi câu hỏi, đọc label_suggestions.relevant_chunk_ids')
        print('  3. Tra cứu chunk đó trong chunks_dump.json để xem full content')
        print('  4. Nếu đúng: copy sang golden_chunk_ids')
        print('  5. Nếu sai/thiếu: tự tìm thêm từ chunks_dump.json')
    else:
        print('[label] Không có câu hỏi nào cần label.')


if __name__ == '__main__':
    run()
