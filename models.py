from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

"""
Request & Response Models for Graph RAG
========================================

- IngestRequest: unstructured text in, Neo4j triples out.
- AskRequest: natural-language question -> Cypher -> answer.
- CompareRequest: same question answered by Graph RAG and Vector RAG.
- GraphSchema: labels and relationship types discovered in Neo4j.
"""


class IngestRequest(BaseModel):
    """Ingest unstructured text into the knowledge graph."""
    text: str = Field(..., description="Unstructured text to extract entities/relationships from")
    source: Optional[str] = Field(None, description="Optional source label (e.g. document id, URL)")
    also_index_vector: bool = Field(True, description="Also index the raw text into ChromaDB for vector baseline")


class AskRequest(BaseModel):
    """Ask a natural-language question over the knowledge graph."""
    question: str
    top_k: int = 5


class CompareRequest(BaseModel):
    """Ask the same question against Graph RAG and Vector RAG."""
    question: str
    top_k: int = 5


class IngestResponse(BaseModel):
    nodes_created: int
    relationships_created: int
    source: Optional[str] = None
    vector_chunks_indexed: int = 0
    vector_warning: Optional[str] = None


class GraphContext(BaseModel):
    cypher: Optional[str] = None
    result: Any = None


class AskResponse(BaseModel):
    question: str
    answer: str
    cypher: Optional[str] = None
    graph_context: Any = None


class HybridAskResponse(BaseModel):
    question: str
    answer: str
    cypher: Optional[str] = None
    graph_context: Any = None
    vector_context: List[str] = []


class CompareResponse(BaseModel):
    question: str
    graph_rag: AskResponse
    vector_rag: Dict[str, Any]


class GraphSchema(BaseModel):
    """Schema snapshot of the current Neo4j database."""
    labels: List[str]
    relationship_types: List[str]
    property_keys: List[str] = []
    node_count: int = 0
    relationship_count: int = 0
