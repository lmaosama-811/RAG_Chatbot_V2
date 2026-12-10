from abc import ABC, abstractmethod
from sentence_transformers import CrossEncoder 

class ChunkBase(ABC):
    def __init__(self):
        self._reranker = None 

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
        return self._reranker
    def rerank(self, query, documents, top_k=5, score_threshold=None):
        if not documents:
            return []

        pairs = [(query, doc.page_content) for doc in documents]
        scores = self.reranker.predict(pairs)

        # 1. Gán điểm vào metadata của từng Document
        scored_docs = []
        for doc, score in zip(documents, scores):
            doc.metadata["rerank_score"] = float(score)
            scored_docs.append((doc, float(score)))

        # 2. Sắp xếp giảm dần theo điểm liên quan
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # 3. LỌC: Nếu có cài đặt threshold, loại bỏ các chunk điểm quá thấp
        if score_threshold is not None:
            filtered_docs = [doc for doc, score in scored_docs if score >= score_threshold]
        else:
            filtered_docs = [doc for doc, _ in scored_docs]

        # 4. Trả về tối đa top_k (nếu chỉ có 1-2 chunk đạt chuẩn thì chỉ trả về 1-2 chunk)
        return filtered_docs[:top_k]#List[Document]

    def build_section_path(self,metadata):
        return ">".join(v for v in [metadata.get("Header 1",""), metadata.get("Header 2",""), metadata.get("Header 3",""), metadata.get("Header 4","")])
    def format_page_content_to_synthesize(self,chunk): #parent chunk or child chunk
        return f"""Title: {chunk.metadata.get("title","")}
                   Section path: {self.build_section_path(chunk.metadata)}
                   Content: {chunk.page_content} """
    @abstractmethod
    def do_split(self,**kwargs):
        pass