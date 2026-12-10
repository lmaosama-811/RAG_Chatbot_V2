"""
eval/phase0_setup/embed_and_index.py
=====================================
Tao FAISS index tu toan bo tai lieu trong eval/data/document/.
Ho tro dong cac strategy: hierarchical, semantic, hybrid.
Tu dong luu vao FAISS_INDEX_DIR tuong ung (vi du: eval/data/faiss_hierarchical_index/).
"""
import sys, os, re

EVAL_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(EVAL_DIR, '../..'))
sys.path.insert(0, PROJECT_ROOT)

from langchain_community.vectorstores import FAISS

import app.service.File_service  # register FileProcessorRegistry
from app.model import embeddings
from app.deps import detect_language
from app.service.DB_service import db_service
from app.service.File_service.FileFactory import FileProcessorRegistry
from app.service.RAG_services.ChunkSplitters import ChunkerRegistry

EVAL_PACKAGE = os.path.dirname(EVAL_DIR)
sys.path.insert(0, EVAL_PACKAGE)
from eval.config import DOCUMENT_DIR, FAISS_INDEX_DIR, STRATEGY


def find_all_documents() -> list:
    supported_exts = ('.pdf', '.docx', '.doc', '.txt')
    all_files = []
    for f in os.listdir(DOCUMENT_DIR):
        full_path = os.path.join(DOCUMENT_DIR, f)
        if os.path.isfile(full_path) and f.lower().endswith(supported_exts):
            all_files.append(full_path)

    all_files.sort()

    if not all_files:
        raise FileNotFoundError(
            f'Khong tim thay file tai lieu nao (.pdf, .docx, .doc, .txt) trong: {DOCUMENT_DIR}'
        )

    print(f'[embed] Tim thay {len(all_files)} file tai lieu trong {DOCUMENT_DIR}:')
    for f in all_files:
        print(f'  ├─ {os.path.basename(f)}')
    return all_files


def run():
    doc_paths = find_all_documents()

    print(f'[embed] Active Strategy: {STRATEGY.upper()}')
    chunker = ChunkerRegistry.get_registry(STRATEGY)
    all_chunks = []

    db_session = None
    if STRATEGY == 'hybrid':
        from app.db import engine
        from sqlmodel import Session, SQLModel, delete
        from app.schemas.request_model import ParentStore
        SQLModel.metadata.create_all(engine)
        db_session = Session(engine)
        print('[embed] PostgreSQL session opened and ParentStore table verified.')

    try:
        print(f'[embed] Bat dau chia chunks bang {type(chunker).__name__} (Strategy: {STRATEGY})...')

        for i, doc_path in enumerate(doc_paths, 1):
            filename = os.path.basename(doc_path)
            print(f'[{i}/{len(doc_paths)}] Dang xu ly: {filename} ...')

            if STRATEGY == 'hybrid' and db_session is not None:
                from sqlmodel import delete
                from app.schemas.request_model import ParentStore
                db_session.exec(delete(ParentStore).where(ParentStore.file_id == filename))
                db_session.commit()

            preloaded_file = None
            if filename.lower().endswith('.txt') and STRATEGY == 'semantic':
                processor = FileProcessorRegistry.get_registry(filename)
                preloaded_file = processor.process_file(filename, upload_file_path=doc_path)

            file_chunks = chunker.do_split(
                file=preloaded_file,
                is_complicated_file=True,
                upload_file_path=doc_path,
                file_id=filename,
                db=db_session,
            )

            if not file_chunks:
                print(f'[WARN] File {filename} khong tao duoc chunk nao. Bo qua.')
                continue

            year_match = re.search(r'\b(20\d{2})\b', filename)
            extracted_year = int(year_match.group(1)) if year_match else None

            for chunk in file_chunks:
                chunk.metadata.update({
                    'file_name': filename,
                    'language': detect_language(db_service.clean_text(chunk.page_content)),
                    'page': chunk.metadata.get('page', None),
                })
                if extracted_year:
                    chunk.metadata['year'] = extracted_year

            all_chunks.extend(file_chunks)
            print(f'  -> Tao duoc {len(file_chunks)} chunks tu {filename}')

        print(f'[embed] Tong so chunks gop tu {len(doc_paths)} file: {len(all_chunks)}')
        if not all_chunks:
            raise ValueError('Khong co chunk nao duoc tao ra tu toan bo tai lieu.')

        for idx, chunk in enumerate(all_chunks):
            chunk.metadata['chunk_index'] = idx
            chunk.metadata['total_chunk'] = len(all_chunks)

        print(f'[embed] Dang tao FAISS index cho strategy "{STRATEGY}" (goi API embedding cho toan bo chunks)...')
        vectorstore = FAISS.from_documents(all_chunks, embeddings)

        os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
        vectorstore.save_local(FAISS_INDEX_DIR)
        print(f'[embed] FAISS index da luu tai: {FAISS_INDEX_DIR}')
        print('[embed] Hoan thanh! Tiep theo chay: python3 -m eval.phase0_setup.dump_chunks')
    finally:
        if db_session:
            db_session.close()


if __name__ == '__main__':
    run()