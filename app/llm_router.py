from __future__ import annotations

import json
from typing import Any

import httpx


DEFAULT_MODELS: dict[str, str] = {
    "google": "gemini-2.5-flash",
    "anthropic": "claude-3-5-sonnet-latest",
    "openai": "gpt-4o-mini",
    "deepseek": "deepseek-chat",
    "openrouter": "openai/gpt-4o-mini",
}


def _build_prompt(
    selected_items: list[dict[str, Any]],
    subgraph: dict[str, Any],
    preferences: dict[str, Any] | None,
) -> str:
    return (
        "You are PantryChef's Culinary GraphRAG Chef. Generate a single cohesive, "
        "delicious recipe as valid JSON with keys: title, description, prepTimeMinutes, "
        "cookTimeMinutes, servings, cuisine, technique, ingredients (array of {name, quantity, notes}), "
        "and steps (array of strings).\n\n"
        f"Selected Items: {json.dumps(selected_items)}\n"
        f"GraphRAG Subgraph: {json.dumps(subgraph)}\n"
        f"Preferences: {json.dumps(preferences or {})}\n\n"
        "Return ONLY raw JSON without markdown fences."
    )


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return json.loads(cleaned)


async def generate_recipe_with_llm(
    provider: str,
    api_key: str,
    selected_model: str | None,
    selected_items: list[dict[str, Any]],
    subgraph: dict[str, Any],
    preferences: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call the configured LLM provider to synthesize a structured recipe."""
    provider = provider.lower().strip()
    model = (selected_model or DEFAULT_MODELS.get(provider, "")).strip()
    prompt = _build_prompt(selected_items, subgraph, preferences)

    async with httpx.AsyncClient(timeout=45.0) as client:
        if provider == "google":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            }
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            recipe = _extract_json(text)

        elif provider == "anthropic":
            url = "https://api.anthropic.com/v1/messages"
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            payload = {
                "model": model,
                "max_tokens": 1500,
                "messages": [{"role": "user", "content": prompt}],
            }
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = data["content"][0]["text"]
            recipe = _extract_json(text)

        elif provider in ("openai", "deepseek", "openrouter"):
            urls = {
                "openai": "https://api.openai.com/v1/chat/completions",
                "deepseek": "https://api.deepseek.com/v1/chat/completions",
                "openrouter": "https://openrouter.ai/api/v1/chat/completions",
            }
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": "Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.7,
            }
            resp = await client.post(urls[provider], headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            recipe = _extract_json(text)

        else:
            raise ValueError(f"Unsupported provider: {provider}")

    recipe["source"] = f"{provider}:{model}"
    recipe.setdefault(
        "graphInsights",
        {
            "synergyPairs": subgraph.get("synergyPairs", []),
            "substitutions": subgraph.get("substitutions", []),
            "missingRoles": subgraph.get("missingRoles", []),
        },
    )
    return recipe


async def verify_and_fetch_models(provider: str, api_key: str) -> dict[str, Any]:
    """Verify an API key and fetch available models for the given provider."""
    provider = provider.lower().strip()
    if not api_key:
        return {"valid": False, "models": [], "message": "API key is required"}

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            if provider == "google":
                resp = await client.get(
                    f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
                )
                resp.raise_for_status()
                models = [
                    m["name"].replace("models/", "")
                    for m in resp.json().get("models", [])
                    if "generateContent" in m.get("supportedGenerationMethods", [])
                ]
                return {"valid": True, "models": models[:30], "message": "Google Gemini key verified"}

            if provider == "anthropic":
                resp = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": DEFAULT_MODELS["anthropic"],
                        "max_tokens": 1,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                resp.raise_for_status()
                return {
                    "valid": True,
                    "models": [
                        "claude-3-5-sonnet-latest",
                        "claude-3-5-haiku-latest",
                        "claude-3-7-sonnet-latest",
                    ],
                    "message": "Anthropic key verified",
                }

            if provider in ("openai", "deepseek", "openrouter"):
                urls = {
                    "openai": "https://api.openai.com/v1/models",
                    "deepseek": "https://api.deepseek.com/v1/models",
                    "openrouter": "https://openrouter.ai/api/v1/models",
                }
                resp = await client.get(
                    urls[provider],
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                resp.raise_for_status()
                models = [m["id"] for m in resp.json().get("data", []) if m.get("id")]
                return {
                    "valid": True,
                    "models": models[:40],
                    "message": f"{provider.capitalize()} key verified",
                }

            return {"valid": False, "models": [], "message": f"Unsupported provider: {provider}"}

    except httpx.HTTPStatusError as exc:
        return {
            "valid": False,
            "models": [],
            "message": f"Verification failed ({exc.response.status_code})",
        }
    except Exception as exc:
        return {"valid": False, "models": [], "message": str(exc)}
