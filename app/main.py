from __future__ import annotations

from collections import Counter
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from app.db import (
    get_active_provider_config,
    get_provider_config,
    load_kg,
    update_provider_models,
)
from app.graph_rag import build_graph, extract_subgraph, synthesize_fallback_recipe
from app.llm_router import generate_recipe_with_llm, verify_and_fetch_models
from app.security import verify_internal_key

load_dotenv()

app = FastAPI(title="PantryChef Culinary GraphRAG AI Backend", version="1.0.0")


class GenerateRequest(BaseModel):
    selectedItems: list[dict[str, Any]] = Field(default_factory=list)
    availablePantry: list[dict[str, Any]] = Field(default_factory=list)
    preferences: dict[str, Any] = Field(default_factory=dict)


class VerifyProviderRequest(BaseModel):
    provider: str
    apiKey: str | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    """Health check reporting DB connectivity, KG counts, and active provider status."""
    try:
        nodes, edges = load_kg()
        provider_cfg = get_active_provider_config()
        return {
            "status": "ok",
            "db": True,
            "kgNodes": len(nodes),
            "kgEdges": len(edges),
            "activeProvider": provider_cfg.get("provider") if provider_cfg else None,
            "activeModel": provider_cfg.get("selected_model") if provider_cfg else None,
            "hasActiveKey": bool(provider_cfg and provider_cfg.get("api_key")),
        }
    except Exception as exc:
        return {
            "status": "degraded",
            "db": False,
            "error": str(exc),
            "kgNodes": 0,
            "kgEdges": 0,
            "activeProvider": None,
            "activeModel": None,
            "hasActiveKey": False,
        }


@app.post("/api/v1/graph-rag/generate", dependencies=[Depends(verify_internal_key)])
async def generate_recipe(req: GenerateRequest) -> dict[str, Any]:
    """Extract a Culinary GraphRAG subgraph and synthesize a recipe."""
    nodes, edges = load_kg()
    graph = build_graph(nodes, edges)
    subgraph = extract_subgraph(
        graph=graph,
        selected_items=req.selectedItems,
        available_pantry=req.availablePantry,
        preferences=req.preferences,
    )

    provider_cfg = get_active_provider_config()
    if provider_cfg and provider_cfg.get("api_key"):
        try:
            recipe = await generate_recipe_with_llm(
                provider=provider_cfg["provider"],
                api_key=provider_cfg["api_key"],
                selected_model=provider_cfg.get("selected_model"),
                selected_items=req.selectedItems,
                subgraph=subgraph,
                preferences=req.preferences,
            )
            return {"recipe": recipe, "subgraph": subgraph}
        except Exception as exc:
            fallback = synthesize_fallback_recipe(req.selectedItems, subgraph, req.preferences)
            fallback["fallbackReason"] = str(exc)
            return {"recipe": fallback, "subgraph": subgraph}

    fallback = synthesize_fallback_recipe(req.selectedItems, subgraph, req.preferences)
    return {"recipe": fallback, "subgraph": subgraph}


@app.post("/api/v1/providers/verify", dependencies=[Depends(verify_internal_key)])
async def verify_provider(req: VerifyProviderRequest) -> dict[str, Any]:
    """Verify an AI provider API key, fetch models, and persist status in Neon."""
    api_key = req.apiKey
    if not api_key:
        cfg = get_provider_config(req.provider)
        api_key = cfg.get("api_key") if cfg else None

    result = await verify_and_fetch_models(req.provider, api_key or "")
    status_str = "verified" if result["valid"] else "error"
    try:
        update_provider_models(
            provider=req.provider,
            models=result["models"],
            status=status_str,
            message=result["message"],
        )
    except Exception:
        pass
    return result


@app.get("/api/v1/graph/overview", dependencies=[Depends(verify_internal_key)])
def graph_overview() -> dict[str, Any]:
    """Return summary counts of nodes and edges in the Culinary Knowledge Graph."""
    nodes, edges = load_kg()
    node_types = Counter(
        str(n.get("type") or n.get("node_type") or "unknown") for n in nodes
    )
    edge_types = Counter(
        str(e.get("relation") or e.get("edge_type") or e.get("type") or "unknown")
        for e in edges
    )
    return {
        "totalNodes": len(nodes),
        "totalEdges": len(edges),
        "nodeTypes": dict(node_types),
        "edgeTypes": dict(edge_types),
    }
