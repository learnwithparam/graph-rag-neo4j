from typing import Optional

from fastapi import APIRouter, HTTPException

from models import (
    AskRequest,
    AskResponse,
    CompareRequest,
    CompareResponse,
    GraphSchema,
    HybridAskResponse,
    IngestRequest,
    IngestResponse,
)
from graph_store import GraphStoreUnavailable
from service import (
    get_graph_rag,
    get_graph_store,
    get_ingestion_pipeline,
    get_vector_store,
)

router = APIRouter(prefix="/graph-rag", tags=["graph-rag"])


def _neo4j_unreachable(e: GraphStoreUnavailable) -> HTTPException:
    return HTTPException(status_code=503, detail=f"Neo4j unreachable: {e}")


@router.get("/health")
async def health():
    """Quick readiness check for the API and Neo4j."""
    store = get_graph_store()
    return {
        "service": "graph-rag-neo4j",
        "api": "ok",
        "neo4j": "ok" if store.is_ready() else "unreachable",
        "vector_chunks": get_vector_store().count(),
    }


@router.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest):
    """Extract entities + relationships and write them to Neo4j."""
    try:
        counts = get_ingestion_pipeline().ingest_text(request.text, source=request.source)
    except GraphStoreUnavailable as e:
        raise _neo4j_unreachable(e)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    vector_chunks = 0
    vector_error: Optional[str] = None
    if request.also_index_vector:
        try:
            vector_chunks = get_vector_store().index_text(request.text, source=request.source)
        except Exception as e:
            # Vector indexing is best-effort for the baseline comparison.
            # The graph side already succeeded, so we surface a warning instead
            # of failing the whole ingest.
            vector_error = str(e)

    return IngestResponse(
        nodes_created=counts.get("nodes_created", 0),
        relationships_created=counts.get("relationships_created", 0),
        source=request.source,
        vector_chunks_indexed=vector_chunks,
        vector_warning=vector_error,
    )


@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    """Natural-language question -> Cypher -> answer."""
    try:
        result = get_graph_rag().ask(request.question)
    except GraphStoreUnavailable as e:
        raise _neo4j_unreachable(e)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph RAG failed: {e}")
    return AskResponse(**result)


@router.post("/ask/hybrid", response_model=HybridAskResponse)
async def ask_hybrid(request: AskRequest):
    """Combine graph context (Cypher result) with vector context."""
    try:
        result = get_graph_rag().ask_hybrid(request.question, top_k=request.top_k)
    except GraphStoreUnavailable as e:
        raise _neo4j_unreachable(e)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Hybrid RAG failed: {e}")
    return HybridAskResponse(**result)


@router.post("/compare", response_model=CompareResponse)
async def compare(request: CompareRequest):
    """Answer the same question with Graph RAG and Vector RAG side-by-side."""
    try:
        result = get_graph_rag().compare(request.question, top_k=request.top_k)
    except GraphStoreUnavailable as e:
        raise _neo4j_unreachable(e)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comparison failed: {e}")
    return CompareResponse(
        question=result["question"],
        graph_rag=AskResponse(**result["graph_rag"]),
        vector_rag=result["vector_rag"],
    )


@router.get("/schema", response_model=GraphSchema)
async def schema():
    """Inspect labels and relationship types in the running Neo4j instance."""
    try:
        data = get_graph_store().schema()
    except GraphStoreUnavailable as e:
        raise _neo4j_unreachable(e)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Schema inspection failed: {e}")
    return GraphSchema(**data)


@router.post("/reset")
async def reset():
    """Wipe the knowledge graph and the vector baseline."""
    try:
        get_graph_store().reset()
    except GraphStoreUnavailable as e:
        raise _neo4j_unreachable(e)
    get_vector_store().reset()
    return {"status": "reset"}
