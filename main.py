from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from router import router

app = FastAPI(
    title="Graph RAG with LangChain and Neo4j",
    description="Extract entities and relationships with an LLM, build a Neo4j knowledge graph, and compare Graph RAG against vector RAG.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(router)


@app.get("/")
async def root():
    return {"service": "graph-rag-neo4j", "docs": "/docs"}
