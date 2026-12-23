import json
import streamlit as st
import pandas as pd

from src.config import CLEAN_TEST_PATH

from src.engine import (
    recommend_recipes,
    find_contextual_substitutes,
    predict_recipe_profile
)

from src.agent_tools import run_chef_agent
from src.ui.analytics_tab import render_analytics_tab


def parse_ingredients(text: str) -> list[str]:
    """Converts comma-separated text into an ingredient list."""

    return [
        item.strip().lower()
        for item in text.split(",")
        if item.strip()
    ]


def show_warnings(result: dict) -> None:
    """Displays warnings without unnecessary duplication."""

    unknown = result.get("unknown_ingredients", [])
    displayed = set()

    for warning in result.get("warnings", []):

        warning = str(warning).strip()
        normalized = warning.lower()

        if not warning:
            continue

        if normalized in displayed:
            continue

        if unknown and "unknown ingredient" in normalized:
            continue

        st.warning(warning)
        displayed.add(normalized)

    if unknown:
        st.warning(
            "Unknown ingredients: "
            + ", ".join(dict.fromkeys(unknown))
        )


@st.cache_data
def load_test_recipes() -> list[dict]:
    """Loads recipes from the cleaned test dataset."""

    with open(CLEAN_TEST_PATH, "r", encoding="utf-8") as file:
        recipes = json.load(file)

    if not isinstance(recipes, list):
        raise ValueError("Invalid test dataset format.")

    return recipes


def render_recommendation_tab() -> None:
    """Displays graph-based recipe recommendations."""

    st.header("Recipe Recommendation")

    st.write(
        "Enter your available ingredients to discover recipes "
        "using the Personalized PageRank algorithm."
    )

    ingredients = st.text_input(
        "Available ingredients",
        placeholder="chicken, rice, onion",
        key="recommendation_input"
    )

    top_k = st.slider(
        "Number of recommendations",
        1,
        20,
        5
    )

    if st.button("Find Recipes"):

        items = parse_ingredients(ingredients)

        if not items:
            st.warning("Please enter at least one ingredient.")
            return

        try:

            with st.spinner("Analyzing the recipe network..."):

                result = recommend_recipes(
                    items,
                    top_k=top_k
                )

            show_warnings(result)

            recommendations = result.get(
                "recommendations",
                []
            )

            if not recommendations:
                st.info("No matching recipes found.")
                return

            for recipe in recommendations:

                with st.container(border=True):

                    st.subheader(
                        f"Recipe #{recipe['recipe_id']} - "
                        f"{recipe['cuisine'].replace('_', ' ').title()}"
                    )

                    col1, col2 = st.columns(2)

                    # Scientific notation preserves small score differences.
                    col1.metric(
                        "Graph Score",
                        f"{recipe['score']:.8e}"
                    )

                    col1.caption(
                        "Personalized PageRank score"
                    )

                    col2.metric(
                        "Ingredient Coverage",
                        f"{recipe['coverage_ratio']:.1%}"
                    )

                    st.progress(
                        float(recipe["coverage_ratio"])
                    )

                    st.write(
                        "**Matched ingredients:**",
                        ", ".join(
                            recipe["matched_ingredients"]
                        ) or "None"
                    )

                    st.write(
                        "**Missing ingredients:**",
                        ", ".join(
                            recipe["missing_ingredients"]
                        ) or "None"
                    )

        except Exception as exc:
            st.error(f"Recommendation failed: {exc}")


def render_substitute_tab() -> None:
    """Displays context-aware ingredient substitutes."""

    st.header("Ingredient Substitution")

    st.write(
        "Find statistically related ingredient alternatives "
        "using the ingredient network."
    )

    target = st.text_input(
        "Ingredient to replace",
        placeholder="butter"
    )

    context = st.text_input(
        "Other ingredients in your recipe",
        placeholder="flour, milk"
    )

    top_k = st.slider(
        "Number of alternatives",
        1,
        15,
        5
    )

    if st.button("Find Substitutes"):

        if not target.strip():
            st.warning(
                "Please enter an ingredient to replace."
            )
            return

        try:

            with st.spinner(
                "Analyzing ingredient relationships..."
            ):

                result = find_contextual_substitutes(
                    target.strip().lower(),
                    parse_ingredients(context),
                    top_k=top_k
                )

            show_warnings(result)

            substitutes = result.get(
                "substitutes",
                []
            )

            if not substitutes:
                st.info("No substitutes found.")
                return

            df = pd.DataFrame(substitutes)

            st.dataframe(
                df,
                hide_index=True,
                use_container_width=True
            )

            st.bar_chart(
                df.set_index("ingredient")["score"]
            )

            st.caption(
                "Graph similarity does not guarantee that an "
                "ingredient is a suitable culinary replacement."
            )

        except Exception as exc:
            st.error(f"Substitution failed: {exc}")


def render_cuisine_proximity_tab() -> None:
    """Displays cuisine predictions from manual or test recipes."""

    st.header("Cuisine Proximity")

    st.write(
        "Predict the cuisine of a recipe using Personalized "
        "PageRank, Louvain and Node2Vec signals."
    )

    input_mode = st.radio(
        "Choose input method",
        [
            "Enter ingredients manually",
            "Select recipe from test dataset"
        ],
        key="cuisine_input_mode"
    )

    items = []

    if input_mode == "Enter ingredients manually":

        ingredients = st.text_input(
            "Recipe ingredients",
            placeholder="soy sauce, rice, ginger",
            key="cuisine_input"
        )

        items = parse_ingredients(ingredients)

    else:

        try:

            recipes = load_test_recipes()

            if not recipes:
                st.warning("The test dataset is empty.")
                return

            selected_index = st.selectbox(
                "Select a test recipe",
                options=range(len(recipes)),
                format_func=lambda index: (
                    f"Recipe #{recipes[index]['id']}"
                ),
                key="test_recipe_selection"
            )

            selected_recipe = recipes[selected_index]

            items = selected_recipe["ingredients"]

            st.write(
                "**Recipe ID:**",
                selected_recipe["id"]
            )

            st.write(
                "**Ingredients:**",
                ", ".join(items)
            )

            st.caption(
                f"Available test recipes: {len(recipes):,}"
            )

        except FileNotFoundError:

            st.warning(
                "The clean_test.json dataset is missing."
            )
            return

        except Exception as exc:

            st.error(
                f"Could not load test recipes: {exc}"
            )
            return

    if st.button("Predict Cuisine"):

        if not items:
            st.warning("Please enter some ingredients.")
            return

        try:

            with st.spinner("Predicting cuisine..."):

                result = predict_recipe_profile(items)

            show_warnings(result)

            cuisine = result.get("predicted_cuisine")

            if cuisine:

                st.success(
                    "Predicted cuisine: "
                    + cuisine.replace("_", " ").title()
                )

            scores = result.get("top_cuisines", [])

            if scores:

                df = pd.DataFrame(scores)

                st.subheader("Cuisine Proximity Scores")

                st.dataframe(
                    df,
                    hide_index=True,
                    use_container_width=True
                )

                st.subheader("Combined Cuisine Scores")

                st.bar_chart(
                    df.set_index("cuisine")["combined_score"]
                )

                signal_columns = [
                    "ppr_score",
                    "louvain_score",
                    "node2vec_score"
                ]

                if all(
                    column in df.columns
                    for column in signal_columns
                ):

                    st.subheader("Three-Signal Comparison")

                    st.write(
                        "Comparison of PPR, Louvain and "
                        "Node2Vec cuisine scores."
                    )

                    st.bar_chart(
                        df.set_index("cuisine")[signal_columns]
                    )

            communities = result.get(
                "dominant_communities",
                []
            )

            st.write(
                "**Dominant communities:**",
                communities
            )

        except NotImplementedError:

            st.info(
                "Cuisine prediction is currently "
                "under development."
            )

        except FileNotFoundError:

            st.warning(
                "Required model files are missing."
            )

        except Exception as exc:

            st.error(
                f"Cuisine prediction failed: {exc}"
            )


def render_ai_chef_tab() -> None:
    """Displays the Gemini-powered AI Chef chatbot."""

    st.header("AI Chef")

    st.write(
        "Ask questions about recipes, ingredients, "
        "substitutions and cuisines."
    )

    if "chef_messages" not in st.session_state:

        st.session_state.chef_messages = []

    if st.button("Clear Conversation"):

        st.session_state.chef_messages = []

        st.rerun()

    for message in st.session_state.chef_messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    prompt = st.chat_input("Ask your AI Chef...")

    if prompt:

        history = st.session_state.chef_messages.copy()

        st.session_state.chef_messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):

            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner("AI Chef is thinking..."):

                answer = run_chef_agent(
                    prompt,
                    history
                )

            st.markdown(answer)

        st.session_state.chef_messages.append({
            "role": "assistant",
            "content": answer
        })


def main() -> None:
    """Combines all application tabs."""

    st.set_page_config(
        page_title="SNA AI Chef",
        page_icon="🍳",
        layout="wide"
    )

    st.title(
        "Recipe and Ingredient Network Analysis"
    )

    st.caption(
        "Social Network Analysis | Graph-Based Recommendations "
        "| Gemini AI Chef"
    )

    tabs = st.tabs([
        "Recipe Recommendation",
        "Ingredient Substitution",
        "Cuisine Proximity",
        "AI Chef",
        "Network Analytics"
    ])

    with tabs[0]:

        render_recommendation_tab()

    with tabs[1]:

        render_substitute_tab()

    with tabs[2]:

        render_cuisine_proximity_tab()

    with tabs[3]:

        render_ai_chef_tab()

    with tabs[4]:

        try:

            render_analytics_tab()

        except NotImplementedError:

            st.info(
                "Network analytics is currently "
                "under development."
            )

        except FileNotFoundError:

            st.warning(
                "Required analytics files are missing."
            )

        except Exception as exc:

            st.error(
                f"Analytics failed: {exc}"
            )


if __name__ == "__main__":
    main()
