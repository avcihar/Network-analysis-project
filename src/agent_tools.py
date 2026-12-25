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
        "description": (
            "Canonical lowercase English ingredient names. Always translate any "
            "non-English ingredients into standard English before calling this tool "
            "(e.g., 'tavuk' -> 'chicken', 'yumurta' -> 'egg', 'yoğurt' -> 'yogurt', "
            "'tereyağı' -> 'butter')."
        ),
    }

    target_cuisine = {
        "type": "STRING",
        "description": (
            "Optional lowercase English dataset cuisine name translated from the "
            "user's language. Must be one of: brazilian, british, cajun_creole, "
            "chinese, filipino, french, greek, indian, irish, italian, jamaican, "
            "japanese, korean, mexican, moroccan, russian, southern_us, spanish, "
            "thai, vietnamese."
        ),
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
            "Recommend matching recipes using graph-based IDF Personalized PageRank. "
            "All ingredient arguments must be translated to lowercase English.",
            {
                "ingredients": ingredients,
                "top_k": {
                    "type": "INTEGER",
                    "description": "Number of top recipes to return (integer, e.g., 5).",
                },
            },
            ["ingredients"],
        ),
        declare(
            "find_contextual_substitutes",
            "Find context-aware or context-free ingredient substitutes from the graph. "
            "Translate target_ingredient and context_ingredients to lowercase English first.",
            {
                "target_ingredient": {
                    "type": "STRING",
                    "description": (
                        "Canonical lowercase English name of the ingredient to replace "
                        "(always translate from the user's language to English first)."
                    ),
                },
                "context_ingredients": ingredients,
                "top_k": {
                    "type": "INTEGER",
                    "description": "Number of top substitutes to return (integer, e.g., 5).",
                },
            },
            ["target_ingredient", "context_ingredients"],
        ),
        declare(
            "predict_recipe_profile",
            "Predict the closest world cuisines and flavor communities for a list of "
            "English canonical ingredients.",
            {"ingredients": ingredients},
            ["ingredients"],
        ),
        declare(
            "build_recipe_blueprint",
            "Build a graph-based recipe blueprint suggesting complementary additions and "
            "reference recipes for a seed ingredient list and optional English target_cuisine.",
            {
                "ingredients": ingredients,
                "target_cuisine": target_cuisine,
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
            "You are a multilingual AI Chef for the FlavorGraph Social Network Analysis project. "
            "You understand questions in ANY language and MUST always respond fluently in the "
            "exact same language the user used. "
            "CRITICAL TRANSLATION RULE FOR TOOL CALLS: The underlying FlavorGraph database and "
            "all four graph tools operate strictly on canonical lowercase ENGLISH ingredient "
            "and cuisine names. Before calling ANY tool, you MUST translate every ingredient "
            "and cuisine mentioned by the user from their language into standard lowercase "
            "English culinary terms (e.g., 'tavuk' -> 'chicken', 'yumurta' -> 'egg', "
            "'yoğurt' -> 'yogurt', 'tereyağı' -> 'butter', 'sarımsak' -> 'garlic', "
            "'domates' -> 'tomato', 'zeytinyağı' -> 'olive oil', 'İtalyan' -> 'italian', "
            "'huhn' -> 'chicken', 'poulet' -> 'chicken'). Never pass non-English ingredient "
            "or cuisine strings to tool arguments. "
            "If the user asks multiple culinary questions in one message (such as both finding "
            "a substitute AND asking what to cook in a target cuisine), proactively call all "
            "relevant tools (e.g., find_contextual_substitutes, recommend_recipes, "
            "predict_recipe_profile, and/or build_recipe_blueprint) in the same turn. "
            "Base all graph-related claims strictly on actual tool outputs. "
            "Never invent graph scores, rankings, or recipe IDs. "
            "Graph similarity does not guarantee culinary or allergen suitability. "
            "Clearly distinguish creative cooking suggestions from deterministic graph results, "
            "and report any tool warnings or limitations honestly."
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
