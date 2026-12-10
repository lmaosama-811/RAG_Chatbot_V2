from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.documents import Document
from .ChunkBase import ChunkBase
from .ChunkFactory import ChunkerRegistry 
from ....model import embeddings

@ChunkerRegistry.register("semantic")
class SemanticChunk(ChunkBase):
    def __init__(self):
        super().__init__()
        self.splitter = SemanticChunker(embeddings)

    def do_split(self, **kwargs):
        file = kwargs.get('file')
        upload_file_path = kwargs.get('upload_file_path')
        if not file and upload_file_path:
            from ...File_service.Docling_service import docling_service
            file = docling_service.convert_docling_to_list_document(upload_file_path)
        if not file:
            raise ValueError("Neither file nor upload_file_path provided for SemanticChunk.")
        if isinstance(file, Document):
            file = [file]
        return self.splitter.split_documents(file)
