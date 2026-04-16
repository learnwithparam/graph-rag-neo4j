"""
Graph Store
===========

Thin wrapper around the Neo4j driver via langchain-neo4j.

Design goals:
- Lazy connection: the FastAPI app must boot even if Neo4j is not running.
- Raise a clear `GraphStoreUnavailable` error when endpoints that need
  Neo4j are hit without a live connection.
- Provide a minimal `schema()` helper so students can introspect the
  graph that was bootstrapped from their ingested text.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class GraphStoreUnavailable(RuntimeError):
    """Raised when Neo4j is unreachable or not yet connected."""


class GraphStore:
    """Lazy Neo4j wrapper backed by langchain-neo4j Neo4jGraph."""

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
    ) -> None:
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "learnwithparam")
        self.database = database or os.getenv("NEO4J_DATABASE", "neo4j")
        self._graph = None  # langchain_neo4j.Neo4jGraph instance

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------
    def connect(self):
        """Connect lazily. Raises GraphStoreUnavailable if Neo4j is down."""
        if self._graph is not None:
            return self._graph
        try:
            from langchain_neo4j import Neo4jGraph

            self._graph = Neo4jGraph(
                url=self.uri,
                username=self.user,
                password=self.password,
                database=self.database,
            )
            # Touch the connection so failures surface now, not later.
            self._graph.query("RETURN 1 AS ok")
            logger.info("Connected to Neo4j at %s", self.uri)
            return self._graph
        except Exception as e:
            self._graph = None
            raise GraphStoreUnavailable(
                f"Neo4j unreachable at {self.uri}. "
                f"Start it with `make neo4j-up`. Underlying error: {e}"
            ) from e

    @property
    def graph(self):
        return self.connect()

    def is_ready(self) -> bool:
        try:
            self.connect()
            return True
        except GraphStoreUnavailable:
            return False

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------
    def add_graph_documents(self, graph_documents, include_source: bool = True) -> Dict[str, int]:
        """Persist LangChain GraphDocuments into Neo4j and report counts."""
        graph = self.connect()
        nodes = sum(len(gd.nodes) for gd in graph_documents)
        rels = sum(len(gd.relationships) for gd in graph_documents)
        graph.add_graph_documents(graph_documents, include_source=include_source)
        try:
            graph.refresh_schema()
        except Exception:  # schema refresh is best-effort
            pass
        return {"nodes_created": nodes, "relationships_created": rels}

    def run_cypher(self, cypher: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Execute raw Cypher and return rows as list of dicts."""
        return self.connect().query(cypher, params or {})

    def reset(self) -> None:
        """Drop every node and relationship. Destructive - use for demos."""
        self.connect().query("MATCH (n) DETACH DELETE n")

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def schema(self) -> Dict[str, Any]:
        graph = self.connect()
        labels = [row["label"] for row in graph.query("CALL db.labels() YIELD label RETURN label")]
        rel_types = [row["relationshipType"] for row in graph.query(
            "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
        )]
        prop_keys = [row["propertyKey"] for row in graph.query(
            "CALL db.propertyKeys() YIELD propertyKey RETURN propertyKey"
        )]
        node_count = graph.query("MATCH (n) RETURN count(n) AS c")[0]["c"]
        rel_count = graph.query("MATCH ()-[r]->() RETURN count(r) AS c")[0]["c"]
        return {
            "labels": labels,
            "relationship_types": rel_types,
            "property_keys": prop_keys,
            "node_count": node_count,
            "relationship_count": rel_count,
        }

    def schema_string(self) -> str:
        """Text description of the graph schema for LLM prompts."""
        try:
            return self.connect().schema
        except Exception:
            return ""
