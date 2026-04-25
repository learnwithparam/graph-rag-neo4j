# Graph RAG with LangChain and Neo4j

![learnwithparam.com](https://www.learnwithparam.com/ai-bootcamp/opengraph-image)

Extract entities and relationships from unstructured text with an LLM, build a Neo4j knowledge graph, and answer multi-hop questions by translating natural language to Cypher. Compare Graph RAG against vector RAG side-by-side.

> Start learning at [learnwithparam.com](https://learnwithparam.com). Regional pricing available with discounts of up to 60%.

## What You'll Learn

- Entity and relationship extraction with LangChain's LLMGraphTransformer
- Cypher query generation from natural language with GraphCypherQAChain
- Hybrid Graph RAG that combines structured graph context with unstructured vector context
- Multi-hop reasoning over a knowledge graph
- A side-by-side comparison of Graph RAG versus vector RAG
- Bootstrapping and inspecting a Neo4j schema from a running container

## Tech Stack

- **FastAPI** - High-performance async Python web framework
- **Neo4j** - Graph database for the knowledge graph
- **LangChain + langchain-neo4j** - Cypher chain and graph integration
- **LLMGraphTransformer** - LLM-powered entity/relationship extraction
- **ChromaDB** - Vector baseline for the side-by-side comparison
- **Sentence Transformers** - Local embeddings for the vector baseline
- **LLM Provider Pattern** - Supports OpenRouter, Fireworks, Gemini, OpenAI
- **Docker Compose** - FastAPI and Neo4j in one command

## Getting Started

### Prerequisites

- Python 3.11+
- Docker (for the Neo4j container)
- [uv](https://docs.astral.sh/uv/) (installed automatically by `make setup`)
- An API key from any supported LLM provider

### Running Neo4j

The workshop ships with a `docker-compose.yml` that starts a Neo4j 5.20 Community container alongside the API. To start Neo4j on its own:

```bash
make neo4j-up
```

Then open the Neo4j browser at [http://localhost:7474](http://localhost:7474) and sign in with user `neo4j` and password `learnwithparam`. The Bolt endpoint the FastAPI app talks to is `bolt://localhost:7687`.

The FastAPI server boots even when Neo4j is not running. Endpoints that need the graph respond with HTTP 503 and a clear "Neo4j unreachable" message.

### Quick Start

```bash
# One command to set up, start Neo4j, and run the API
make dev

# Or step by step:
make setup          # Create .env and install dependencies
# Edit .env with your API key
make neo4j-up       # Start the Neo4j container
make run            # Start the FastAPI server
```

### With Docker

```bash
make build          # Build the Docker image
make up             # Start both containers (api + neo4j)
make logs           # View logs
make down           # Stop the containers
```

### API Documentation

Once running, open [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive Swagger UI.

Key endpoints under the `/graph-rag` prefix:

- `POST /graph-rag/ingest` - Extract entities and relationships from text into Neo4j.
- `POST /graph-rag/ask` - Natural-language question to Cypher to grounded answer.
- `POST /graph-rag/ask/hybrid` - Combine graph context with vector context.
- `POST /graph-rag/compare` - Side-by-side Graph RAG vs vector RAG.
- `GET /graph-rag/schema` - Inspect labels and relationship types.
- `GET /graph-rag/health` - Readiness check for API and Neo4j.
- `POST /graph-rag/reset` - Wipe the graph and the vector baseline.

## Challenges

Work through these incrementally to build the full application:

1. **Boot Neo4j** - Start the Neo4j container with `docker compose up -d neo4j` and verify the Bolt connection.
2. **Ingest Knowledge** - Pipe raw text through `LLMGraphTransformer` and persist the extracted triples into Neo4j.
3. **Vector Baseline** - Index the same text into ChromaDB so you can compare retrieval strategies.
4. **Cypher Answers** - Wire up `POST /graph-rag/ask` so a natural-language question becomes a Cypher query and a grounded answer.
5. **Hybrid RAG** - Implement `POST /graph-rag/ask/hybrid` that fuses the graph's structured context with the vector store's unstructured chunks.
6. **Side-by-side Comparison** - Implement `POST /graph-rag/compare` so you can observe when graphs beat vectors and vice versa.
7. **Schema Inspection** - Implement `GET /graph-rag/schema` so the graph you built is discoverable from the API.

## Makefile Targets

```
make help           Show all available commands
make setup          Initial setup (create .env, install deps)
make dev            Setup, start Neo4j, and run the API
make run            Start FastAPI server
make neo4j-up       Start Neo4j only
make build          Build Docker image
make up             Start containers (api + neo4j)
make down           Stop containers
make clean          Remove venv and cache
make clean-all      Clean everything including Docker volumes
```

## Learn more

- Start the course: [learnwithparam.com/courses/graph-rag-neo4j](https://www.learnwithparam.com/courses/graph-rag-neo4j)
- AI Bootcamp for Software Engineers: [learnwithparam.com/ai-bootcamp](https://www.learnwithparam.com/ai-bootcamp)
- All courses: [learnwithparam.com/courses](https://www.learnwithparam.com/courses)
