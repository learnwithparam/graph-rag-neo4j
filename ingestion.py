"""
Ingestion Pipeline
==================

Takes unstructured text, runs it through LangChain's
LLMGraphTransformer to extract (entity) -[relationship]-> (entity)
triples, and persists them as a knowledge graph in Neo4j.

LEARNING FLOW:
1. Split text into documents.
2. Ask the LLM to extract entities + relationships (LLMGraphTransformer).
3. Write the resulting GraphDocuments into Neo4j via our GraphStore.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from graph_store import GraphStore

logger = logging.getLogger(__name__)


def _build_transformer():
    """Build an LLMGraphTransformer using a LangChain-compatible chat model."""
    from langchain_experimental.graph_transformers import LLMGraphTransformer
    from langchain_openai import ChatOpenAI

    # LLMGraphTransformer requires a LangChain chat model (supports tool / structured output).
    # We default to an OpenAI-compatible endpoint. OpenRouter is OpenAI-compatible so it also
    # works here by setting OPENAI_API_KEY + OPENAI_BASE_URL.
    model = os.getenv("INGESTION_MODEL") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if os.getenv("LLM_PROVIDER", "").lower() == "openrouter" and not base_url:
        base_url = "https://openrouter.ai/api/v1"
        if not api_key:
            api_key = os.getenv("OPENROUTER_API_KEY")

    llm = ChatOpenAI(
        model=model,
        temperature=0,
        api_key=api_key,
        base_url=base_url,
    )
    return LLMGraphTransformer(llm=llm)


class IngestionPipeline:
    def __init__(self, graph_store: GraphStore, chunk_size: int = 1500, chunk_overlap: int = 150):
        self.graph_store = graph_store
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def _to_documents(self, text: str, source: Optional[str]) -> List[Document]:
        metadata = {"source": source} if source else {}
        return [Document(page_content=chunk, metadata=metadata) for chunk in self.splitter.split_text(text)]

    def ingest_text(self, text: str, source: Optional[str] = None):
        """Extract entities + relationships and persist them to Neo4j."""
        docs = self._to_documents(text, source)
        if not docs:
            return {"nodes_created": 0, "relationships_created": 0}

        transformer = _build_transformer()
        logger.info("Running LLMGraphTransformer on %d chunks", len(docs))
        graph_documents = transformer.convert_to_graph_documents(docs)

        return self.graph_store.add_graph_documents(graph_documents, include_source=True)
