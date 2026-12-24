from __future__ import annotations

"""Gemini API Function Calling Araç Tanımları ve AI Şef Ajanı.

Sahip: Muhammad Hamza İqbal
Çapraz İnceleme: İbrahim Gündoğmuş
Girdi: src/engine.py içindeki 4 deterministik sorgu fonksiyonu, GEMINI_API_KEY
Çıktı: src/contracts.py zarf şemalarına (JSON object) dayalı halüsinasyonsuz AI Şef yanıtları
"""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src import engine

load_dotenv()

MODEL_NAME: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def get_gemini_tool_declarations() -> list[dict]:
    """Returns the four engine functions as Gemini tool declarations."""

    ingredients = {
        "type": "ARRAY",
        "items": {"type": "STRING"},
    }

    def declare(name, description, properties, required):
        return {
            "name": name,
            "description": description,
            "parameters": {
                "type": "OBJECT",
                "properties": properties,
                "required": required,
            },
        }

    return [
        declare(
            "recommend_recipes",
            "Recommend recipes using graph-based PageRank scores.",
            {
                "ingredients": ingredients,
                "top_k": {"type": "INTEGER"},
            },
            ["ingredients"],
        ),
        declare(
            "find_contextual_substitutes",
            "Find contextual ingredient substitutes.",
            {
                "target_ingredient": {"type": "STRING"},
                "context_ingredients": ingredients,
                "top_k": {"type": "INTEGER"},
            },
            ["target_ingredient", "context_ingredients"],
        ),
        declare(
            "predict_recipe_profile",
            "Predict the cuisine of a recipe from its ingredients.",
            {"ingredients": ingredients},
            ["ingredients"],
        ),
        declare(
            "build_recipe_blueprint",
            "Build a graph-based recipe blueprint.",
            {
                "ingredients": ingredients,
                "target_cuisine": {"type": "STRING"},
            },
            ["ingredients"],
        ),
    ]


def dispatch_tool_call(tool_name: str, tool_args: dict) -> dict:
    """Routes Gemini tool calls to the corresponding engine functions."""

    tools = {
        "recommend_recipes": engine.recommend_recipes,
        "find_contextual_substitutes": engine.find_contextual_substitutes,
        "predict_recipe_profile": engine.predict_recipe_profile,
        "build_recipe_blueprint": engine.build_recipe_blueprint,
    }

    if tool_name not in tools:
        return {"error": "Unknown tool."}

    if not isinstance(tool_args, dict):
        return {"error": "Invalid tool arguments."}

    coerced_args = dict(tool_args)
    # Gemini / Protobuf INTEGER parametreleri float (ör. 3.0) olarak gelebilir.
    if "top_k" in coerced_args and coerced_args["top_k"] is not None:
        raw_k = coerced_args["top_k"]
        if isinstance(raw_k, bool):
            return {"error": "Invalid tool arguments."}
        if isinstance(raw_k, float):
            if not raw_k.is_integer():
                return {"error": "Invalid tool arguments."}
            coerced_args["top_k"] = int(raw_k)
        elif not isinstance(raw_k, int):
            return {"error": "Invalid tool arguments."}

    try:
        return tools[tool_name](**coerced_args)

    except NotImplementedError:
        return {"error": "This feature is not implemented yet."}

    except FileNotFoundError:
        return {"error": "Required graph files are missing."}

    except (TypeError, ValueError):
        return {"error": "Invalid tool arguments."}


def run_chef_agent_with_trace(
    user_message: str,
    chat_history: list[dict] | None = None,
) -> tuple[str, list[dict]]:
    """Runs Gemini Function Calling and returns (response_text, invoked_tool_trace)."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return "Gemini API key is missing.", []

    if not user_message.strip():
        return "Please enter a question.", []

    client = genai.Client(api_key=api_key)

    config = types.GenerateContentConfig(
        temperature=0.2,
        tools=[
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(**tool)
                    for tool in get_gemini_tool_declarations()
                ]
            )
        ],
        system_instruction=(
            "You are an AI Chef for a Social Network Analysis project. "
            "Use the available tools for recipe recommendations, "
            "ingredient substitutions, cuisine predictions and recipe creation. "
            "Base graph-related answers on actual tool results. "
            "Never invent graph scores or recipe IDs. "
            "Graph similarity does not guarantee culinary suitability. "
            "Distinguish creative suggestions from graph-based results. "
            "Explain unavailable features honestly. "
            "Respond in the same language as the user's message (Turkish or English)."
        ),
    )

    contents = []

    for message in chat_history or []:
        role = message.get("role", "user")
        contents.append(
            types.Content(
                role="model" if role in ("assistant", "model") else "user",
                parts=[
                    types.Part.from_text(
                        text=str(message.get("content", ""))
                    )
                ],
            )
        )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)],
        )
    )

    tool_trace: list[dict] = []

    try:
        for _ in range(5):
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=config,
            )

            if not response.candidates:
                return "Gemini returned no response.", tool_trace

            calls = response.function_calls or []

            if not calls:
                return (response.text or "No answer generated."), tool_trace

            contents.append(response.candidates[0].content)

            results = []
            for call in calls:
                call_args = dict(call.args or {})
                result = dispatch_tool_call(call.name, call_args)
                tool_trace.append(
                    {
                        "name": call.name,
                        "args": call_args,
                        "result": result,
                    }
                )
                results.append(
                    types.Part.from_function_response(
                        name=call.name,
                        response=result,
                    )
                )

            contents.append(
                types.Content(role="user", parts=results)
            )

        return "Maximum tool calls reached. Please try again.", tool_trace

    except Exception as exc:
        return f"Gemini request failed: {str(exc)}", tool_trace


def run_chef_agent(
    user_message: str,
    chat_history: list[dict] | None = None,
) -> str:
    """Runs Gemini Function Calling to generate graph-based AI Chef responses."""
    answer, _ = run_chef_agent_with_trace(user_message, chat_history)
    return answer
