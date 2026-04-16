"""
Vector Store (Baseline)
=======================

ChromaDB baseline so students can compare Graph RAG against classic
vector RAG side-by-side. Intentionally minimal - the full reranking
pipeline lives in the sibling rag-chromadb workshop.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB-backed baseline index for raw text chunks."""

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_model: Optional[str] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> None:
        self.persist_directory = persist_directory or os.getenv("CHROMA_PATH", "chroma_db")
        self.collection_name = collection_name or os.getenv("CHROMA_COLLECTION", "graph_rag_baseline")
        self.embedding_model_name = embedding_model or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

        self._client = chromadb.PersistentClient(path=self.persist_directory)
        self._collection = self._client.get_or_create_collection(name=self.collection_name)
        self._embedder = SentenceTransformer(self.embedding_model_name)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def index_text(self, text: str, source: Optional[str] = None) -> int:
        chunks = self._splitter.split_text(text)
        if not chunks:
            return 0
        embeddings = self._embedder.encode(chunks, convert_to_tensor=False).tolist()
        base = f"{source or 'doc'}"
        # make ids unique per insert using collection count
        offset = self._collection.count()
        ids = [f"{base}_{offset + i}" for i in range(len(chunks))]
        metadatas = [{"source": source or "", "chunk_index": i} for i in range(len(chunks))]
        self._collection.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        return len(chunks)

    def query(self, question: str, top_k: int = 5) -> List[str]:
        if self._collection.count() == 0:
            return []
        query_embedding = self._embedder.encode([question], convert_to_tensor=False).tolist()[0]
        results = self._collection.query(query_embeddings=[query_embedding], n_results=top_k)
        docs = results.get("documents") or [[]]
        return docs[0] if docs else []

    def reset(self) -> None:
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(name=self.collection_name)

    def count(self) -> int:
        return self._collection.count()
