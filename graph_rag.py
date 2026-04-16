"""
Graph RAG
=========

Two flavours:

1. Graph-only:   question -> Cypher -> Neo4j -> natural-language answer
                 (via GraphCypherQAChain from langchain-neo4j).

2. Hybrid:       combines graph context (structured) with vector context
                 (unstructured chunks) into a single grounded answer.

The chain is built lazily so `import graph_rag` succeeds even when
Neo4j or API keys are not configured.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from graph_store import GraphStore, GraphStoreUnavailable
from vector_store import VectorStore

logger = logging.getLogger(__name__)


def _build_chat_model():
    """LangChain chat model for Cypher generation and answer synthesis."""
    from langchain_openai import ChatOpenAI

    model = os.getenv("CYPHER_MODEL") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if os.getenv("LLM_PROVIDER", "").lower() == "openrouter" and not base_url:
        base_url = "https://openrouter.ai/api/v1"
    return ChatOpenAI(model=model, temperature=0, api_key=api_key, base_url=base_url)


class GraphRAG:
    """Wraps GraphCypherQAChain and adds a hybrid combiner."""

    def __init__(self, graph_store: GraphStore, vector_store: Optional[VectorStore] = None):
        self.graph_store = graph_store
        self.vector_store = vector_store
        self._chain = None  # lazy GraphCypherQAChain

    def _chain_or_raise(self):
        if self._chain is not None:
            return self._chain
        # Will raise GraphStoreUnavailable if Neo4j is down.
        graph = self.graph_store.connect()

        from langchain_neo4j import GraphCypherQAChain

        self._chain = GraphCypherQAChain.from_llm(
            graph=graph,
            llm=_build_chat_model(),
            verbose=False,
            return_intermediate_steps=True,
            allow_dangerous_requests=True,
        )
        return self._chain

    # ------------------------------------------------------------------
    # Graph-only answering
    # ------------------------------------------------------------------
    def ask(self, question: str) -> Dict[str, Any]:
        chain = self._chain_or_raise()
        result = chain.invoke({"query": question})
        cypher, graph_context = self._extract_steps(result)
        return {
            "question": question,
            "answer": result.get("result", ""),
            "cypher": cypher,
            "graph_context": graph_context,
        }

    def _extract_steps(self, chain_result: Dict[str, Any]):
        cypher = None
        graph_context: Any = None
        for step in chain_result.get("intermediate_steps", []) or []:
            if not isinstance(step, dict):
                continue
            if "query" in step and cypher is None:
                cypher = step["query"]
            if "context" in step:
                graph_context = step["context"]
        return cypher, graph_context

    # ------------------------------------------------------------------
    # Hybrid (graph + vector) answering
    # ------------------------------------------------------------------
    def ask_hybrid(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        graph_answer = self.ask(question)

        vector_context: List[str] = []
        if self.vector_store is not None:
            try:
                vector_context = self.vector_store.query(question, top_k=top_k)
            except Exception as e:
                logger.warning("Vector lookup failed: %s", e)

        synthesized = self._synthesize(
            question=question,
            graph_answer=graph_answer.get("answer", ""),
            graph_context=graph_answer.get("graph_context"),
            vector_context=vector_context,
        )
        return {
            "question": question,
            "answer": synthesized,
            "cypher": graph_answer.get("cypher"),
            "graph_context": graph_answer.get("graph_context"),
            "vector_context": vector_context,
        }

    def _synthesize(self, question: str, graph_answer: str, graph_context: Any, vector_context: List[str]) -> str:
        """Combine graph + vector evidence into one grounded answer."""
        llm = _build_chat_model()
        vector_block = "\n---\n".join(vector_context) if vector_context else "(no vector context)"
        prompt = (
            "You are answering using two complementary evidence sources.\n"
            "Prefer facts that appear in BOTH sources. If they conflict, trust the knowledge graph.\n"
            "If the answer is not supported, say you do not know.\n\n"
            f"Question: {question}\n\n"
            f"Knowledge graph answer:\n{graph_answer}\n\n"
            f"Knowledge graph context:\n{graph_context}\n\n"
            f"Vector context:\n{vector_block}\n\n"
            "Final answer:"
        )
        return llm.invoke(prompt).content

    # ------------------------------------------------------------------
    # Side-by-side comparison
    # ------------------------------------------------------------------
    def compare(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        graph_answer = self.ask(question)
        vector_chunks: List[str] = []
        vector_answer = ""
        if self.vector_store is not None:
            vector_chunks = self.vector_store.query(question, top_k=top_k)
            if vector_chunks:
                llm = _build_chat_model()
                joined = "\n---\n".join(vector_chunks)
                prompt = (
                    "Answer the question using ONLY the context below. "
                    "If the answer is not in the context, say you do not know.\n\n"
                    f"Context:\n{joined}\n\nQuestion: {question}\nAnswer:"
                )
                vector_answer = llm.invoke(prompt).content
        return {
            "question": question,
            "graph_rag": graph_answer,
            "vector_rag": {"answer": vector_answer, "context": vector_chunks},
        }
