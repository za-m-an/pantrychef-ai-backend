from __future__ import annotations

from typing import Any

import networkx as nx


FUNCTIONAL_ROLES = ("protein", "fat", "acid", "aromatic", "umami", "base_carb")


def _node_name(attrs: dict[str, Any]) -> str:
    return str(attrs.get("name") or attrs.get("label") or attrs.get("id") or "").strip()


def _node_type(attrs: dict[str, Any]) -> str:
    return str(attrs.get("type") or attrs.get("node_type") or "").strip()


def _node_props(attrs: dict[str, Any]) -> dict[str, Any]:
    props = attrs.get("properties") or attrs.get("metadata") or {}
    return props if isinstance(props, dict) else {}


def build_graph(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> nx.MultiDiGraph:
    """Build a NetworkX MultiDiGraph from kg_nodes and kg_edges rows."""
    graph = nx.MultiDiGraph()
    for node in nodes:
        node_id = str(node.get("id") or _node_name(node))
        if not node_id:
            continue
        graph.add_node(node_id, **node)

    for edge in edges:
        src = str(edge.get("source_id") or edge.get("source") or "")
        dst = str(edge.get("target_id") or edge.get("target") or "")
        if not src or not dst:
            continue
        rel = str(edge.get("relation") or edge.get("edge_type") or edge.get("type") or "RELATED_TO")
        weight = float(edge.get("weight") or 1.0)
        graph.add_edge(src, dst, relation=rel, weight=weight, **edge)

    return graph


def _index_ingredients(graph: nx.MultiDiGraph) -> dict[str, str]:
    """Map lowercase ingredient names and IDs to graph node IDs."""
    index: dict[str, str] = {}
    for node_id, attrs in graph.nodes(data=True):
        ntype = _node_type(attrs).lower()
        if ntype and ntype != "ingredient":
            continue
        name = _node_name(attrs).lower()
        if name:
            index[name] = node_id
        index[str(node_id).lower()] = node_id
    return index


def _match_node_id(name: str, index: dict[str, str]) -> str | None:
    key = name.strip().lower()
    if not key:
        return None
    if key in index:
        return index[key]
    for candidate_name, node_id in index.items():
        if key in candidate_name or candidate_name in key:
            return node_id
    return None


def extract_subgraph(
    graph: nx.MultiDiGraph,
    selected_items: list[dict[str, Any]],
    available_pantry: list[dict[str, Any]] | None = None,
    preferences: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract a culinary GraphRAG subgraph for the selected ingredients and pantry."""
    available_pantry = available_pantry or []
    preferences = preferences or {}
    ingredient_index = _index_ingredients(graph)

    matched_nodes: list[dict[str, Any]] = []
    node_boosts: dict[str, float] = {}
    covered_roles: set[str] = set()

    for item in selected_items:
        item_name = str(item.get("name") or item.get("ingredient") or "").strip()
        if not item_name:
            continue
        days_until_expiry = item.get("daysUntilExpiry")
        is_urgent = isinstance(days_until_expiry, (int, float)) and days_until_expiry <= 3
        boost = 1.5 if is_urgent else 1.0

        node_id = _match_node_id(item_name, ingredient_index)
        if node_id:
            attrs = graph.nodes[node_id]
            props = _node_props(attrs)
            role = str(props.get("role") or attrs.get("role") or item.get("role") or "").lower()
            if role in FUNCTIONAL_ROLES:
                covered_roles.add(role)
            node_boosts[node_id] = max(node_boosts.get(node_id, 1.0), boost)
            matched_nodes.append(
                {
                    "id": node_id,
                    "name": _node_name(attrs) or item_name,
                    "role": role or None,
                    "urgent": is_urgent,
                    "boost": boost,
                }
            )
        else:
            role = str(item.get("role") or "").lower()
            if role in FUNCTIONAL_ROLES:
                covered_roles.add(role)
            matched_nodes.append(
                {
                    "id": item_name.lower().replace(" ", "_"),
                    "name": item_name,
                    "role": role or None,
                    "urgent": is_urgent,
                    "boost": boost,
                }
            )

    pantry_names = {
        str(p.get("name") or p.get("ingredient") or "").strip().lower()
        for p in available_pantry
        if str(p.get("name") or p.get("ingredient") or "").strip()
    }

    # 1-2 hop PAIRS_WITH traversal
    synergy_scores: dict[tuple[str, str], float] = {}
    for m in matched_nodes:
        nid = m["id"]
        if nid not in graph:
            continue
        boost = m["boost"]
        for _, neighbor, edata in graph.out_edges(nid, data=True):
            if edata.get("relation") == "PAIRS_WITH":
                score = float(edata.get("weight", 1.0)) * boost
                pair = (nid, neighbor)
                synergy_scores[pair] = max(synergy_scores.get(pair, 0.0), score)
                # 2-hop
                for _, hop2, edata2 in graph.out_edges(neighbor, data=True):
                    if edata2.get("relation") == "PAIRS_WITH" and hop2 != nid:
                        score2 = score * float(edata2.get("weight", 1.0)) * 0.7
                        pair2 = (nid, hop2)
                        synergy_scores[pair2] = max(synergy_scores.get(pair2, 0.0), score2)

    synergy_pairs = [
        {
            "source": _node_name(graph.nodes[src]) if src in graph else src,
            "target": _node_name(graph.nodes[dst]) if dst in graph else dst,
            "score": round(score, 3),
        }
        for (src, dst), score in sorted(
            synergy_scores.items(), key=lambda x: x[1], reverse=True
        )[:8]
    ]

    # Functional role coverage & SUBSTITUTES_FOR against available_pantry
    missing_roles = [r for r in FUNCTIONAL_ROLES if r not in covered_roles]
    substitutions: list[dict[str, Any]] = []
    for nid, attrs in graph.nodes(data=True):
        props = _node_props(attrs)
        role = str(props.get("role") or attrs.get("role") or "").lower()
        if role in missing_roles:
            for _, sub_target, edata in graph.out_edges(nid, data=True):
                if edata.get("relation") == "SUBSTITUTES_FOR":
                    target_name = _node_name(graph.nodes[sub_target]) if sub_target in graph else sub_target
                    if not pantry_names or target_name.lower() in pantry_names:
                        substitutions.append(
                            {
                                "missingRole": role,
                                "needed": _node_name(attrs),
                                "pantrySubstitute": target_name,
                            }
                        )

    # Top Technique (BEST_COOKED_WITH) & CuisineArchetype (FITS_ARCHETYPE)
    technique_scores: dict[str, float] = {}
    archetype_scores: dict[str, float] = {}
    for m in matched_nodes:
        nid = m["id"]
        if nid not in graph:
            continue
        boost = m["boost"]
        for _, dst, edata in graph.out_edges(nid, data=True):
            rel = edata.get("relation")
            weight = float(edata.get("weight", 1.0)) * boost
            if rel == "BEST_COOKED_WITH":
                tname = _node_name(graph.nodes[dst]) if dst in graph else dst
                technique_scores[tname] = technique_scores.get(tname, 0.0) + weight
            elif rel == "FITS_ARCHETYPE":
                aname = _node_name(graph.nodes[dst]) if dst in graph else dst
                archetype_scores[aname] = archetype_scores.get(aname, 0.0) + weight

    recommended_techniques = [
        {"name": name, "score": round(score, 3)}
        for name, score in sorted(technique_scores.items(), key=lambda x: x[1], reverse=True)[:3]
    ]
    recommended_archetypes = [
        {"name": name, "score": round(score, 3)}
        for name, score in sorted(archetype_scores.items(), key=lambda x: x[1], reverse=True)[:3]
    ]

    return {
        "matchedNodes": matched_nodes,
        "synergyPairs": synergy_pairs,
        "coveredRoles": sorted(covered_roles),
        "missingRoles": missing_roles,
        "substitutions": substitutions[:6],
        "recommendedTechniques": recommended_techniques,
        "recommendedArchetypes": recommended_archetypes,
        "preferences": preferences,
    }


def synthesize_fallback_recipe(
    selected_items: list[dict[str, Any]],
    subgraph: dict[str, Any],
    preferences: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic GraphRAG Culinary Synthesizer when no external LLM is available."""
    preferences = preferences or {}
    item_names = [
        str(i.get("name") or i.get("ingredient") or "").strip()
        for i in selected_items
        if str(i.get("name") or i.get("ingredient") or "").strip()
    ]
    if not item_names:
        item_names = ["Seasonal Vegetables", "Olive Oil", "Garlic"]

    techniques = subgraph.get("recommendedTechniques") or []
    archetypes = subgraph.get("recommendedArchetypes") or []
    primary_technique = techniques[0]["name"] if techniques else "Pan-Searing"
    primary_archetype = archetypes[0]["name"] if archetypes else "Rustic Skillet"

    hero = item_names[0]
    secondary = item_names[1] if len(item_names) > 1 else "Herbs"
    title = f"{primary_archetype} {primary_technique} {hero} with {secondary}"

    ingredients = [
        {
            "name": name,
            "quantity": "1 cup" if idx > 0 else "250 g",
            "notes": "use first (expiring soon)"
            if any(m.get("name", "").lower() == name.lower() and m.get("urgent") for m in subgraph.get("matchedNodes", []))
            else "prepped",
        }
        for idx, name in enumerate(item_names)
    ]

    for sub in subgraph.get("substitutions", [])[:2]:
        ingredients.append(
            {
                "name": sub["pantrySubstitute"],
                "quantity": "1 tbsp",
                "notes": f"pantry substitute for {sub['needed']} ({sub['missingRole']})",
            }
        )

    steps = [
        f"Prep {', '.join(item_names)} into even, bite-sized pieces for uniform cooking.",
        f"Heat a wide skillet over medium-high heat and begin {primary_technique.lower()} with aromatics first.",
        f"Add {hero} and sear until golden, then fold in {', '.join(item_names[1:]) or 'remaining ingredients'}.",
        "Season to taste, finish with a bright acid or fresh herbs if available, and serve warm.",
    ]

    return {
        "title": title,
        "description": (
            f"A {primary_archetype.lower()} dish built deterministically from your pantry "
            f"using {primary_technique.lower()} to highlight {hero}."
        ),
        "prepTimeMinutes": 10,
        "cookTimeMinutes": 20,
        "servings": int(preferences.get("servings") or 2),
        "cuisine": primary_archetype,
        "technique": primary_technique,
        "ingredients": ingredients,
        "steps": steps,
        "graphInsights": {
            "synergyPairs": subgraph.get("synergyPairs", []),
            "substitutions": subgraph.get("substitutions", []),
            "missingRoles": subgraph.get("missingRoles", []),
        },
        "source": "graphrag-deterministic-fallback",
    }
