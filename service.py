"""
Service Layer
=============

Wires together GraphStore + IngestionPipeline + VectorStore + GraphRAG.

All singletons here are lazy: the app must boot even when Neo4j is not
running. Routes call into these helpers and translate
GraphStoreUnavailable into HTTP 503 responses.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from graph_store import GraphStore
from vector_store import VectorStore
from ingestion import IngestionPipeline
from graph_rag import GraphRAG

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@lru_cache(maxsize=1)
def get_graph_store() -> GraphStore:
    return GraphStore()


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    return VectorStore()


@lru_cache(maxsize=1)
def get_ingestion_pipeline() -> IngestionPipeline:
    return IngestionPipeline(graph_store=get_graph_store())


@lru_cache(maxsize=1)
def get_graph_rag() -> GraphRAG:
    return GraphRAG(graph_store=get_graph_store(), vector_store=get_vector_store())
