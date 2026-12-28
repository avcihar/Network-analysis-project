from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.agent_tools import run_chef_agent_with_trace
from src.config import CLEAN_TEST_PATH
from src.engine import (
    find_contextual_substitutes,
    predict_recipe_profile,
    recommend_recipes,
)
from src.ui.analytics_tab import render_analytics_tab
from src.ui.full_graph_explorer import render_full_graph_explorer_tab
from src.ui.network_viz import (
    BRIDGE_COLOR,
    CUISINE_PALETTE,
    INGREDIENT_COLOR,
    SHOWCASE_PRESETS,
    build_bipartite_overview_figure,
    build_cuisine_pca_figure,
    build_cuisine_proximity_bar_chart,
    build_projection_overview_figure,
    build_recommendation_subgraph,
    build_substitution_bar_chart,
    build_substitution_ego_graph,
    load_overview_artifacts,
    select_showcase_recipes,
)

PROJECTOR_CSS = """
<style>
#MainMenu, footer, [data-testid="stDeployButton"] {
    visibility: hidden;
    display: none;
}
html, body, [class*="css"] {
    color: #0F172A;
    font-size: 16px;
}
h1 {
    font-size: 2.3rem !important;
    font-weight: 800 !important;
    color: #0F172A !important;
    letter-spacing: -0.02em;
}
h2 {
    font-size: 1.65rem !important;
    font-weight: 700 !important;
    color: #0F172A !important;
}
h3 {
    font-size: 1.3rem !important;
    font-weight: 700 !important;
    color: #0F172A !important;
}
button[data-baseweb="tab"] {
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    padding: 0.65rem 1.1rem !important;
}
.stTextInput label, .stSelectbox label, .stMultiSelect label, .stSlider label, .stRadio label {
    font-size: 1.02rem !important;
    font-weight: 600 !important;
    color: #0F172A !important;
}
.stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
    border: 1.5px solid #94A3B8 !important;
    border-radius: 8px !important;
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    font-size: 1.02rem !important;
}
.stButton > button, .stFormSubmitButton > button {
    font-size: 1.0rem !important;
    font-weight: 700 !important;
    border-radius: 8px !important;
    padding: 0.45rem 1.1rem !important;
}
[data-testid="stMetric"] {
    background-color: #F8FAFC;
    border: 1.5px solid #CBD5E1;
    border-radius: 10px;
    padding: 0.85rem 1rem;
}
[data-testid="stMetricValue"] {
    font-size: 1.85rem !important;
    font-weight: 800 !important;
    color: #0F172A !important;
}
[data-testid="stChatMessage"] {
    background-color: #F8FAFC !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 10px !important;
    padding: 0.9rem 1.1rem !important;
    margin-bottom: 0.75rem !important;
}
.legend-pill {
    display: inline-block;
    padding: 4px 12px;
    margin: 4px 6px 4px 0;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.92rem;
    color: #FFFFFF;
    border: 1.5px solid #0F172A;
}
</style>
"""


def parse_ingredients(text: str) -> list[str]:
    """Converts comma-separated text into an ingredient list."""
    return [item.strip().lower() for item in text.split(",") if item.strip()]


def show_warnings(result: dict) -> None:
    """Displays warnings without unnecessary duplication."""
    unknown = list(dict.fromkeys(result.get("unknown_ingredients", [])))
    displayed: set[str] = set()
    unknown_already_shown = False

    for warning in result.get("warnings", []):
        warning = str(warning).strip()
        normalized = warning.lower()
        if not warning or normalized in displayed:
            continue
        if unknown and (
            "unknown ingredient" in normalized
            or "grafta bulunmayan" in normalized
        ):
            unknown_already_shown = True
        st.warning(warning)
        displayed.add(normalized)

    if unknown and not unknown_already_shown:
        st.warning("Unknown ingredients: " + ", ".join(unknown))


@st.cache_data
def load_test_recipes() -> list[dict]:
    """Loads recipes from the cleaned test dataset."""
    with open(CLEAN_TEST_PATH, "r", encoding="utf-8") as file:
        recipes = json.load(file)
    if not isinstance(recipes, list):
        raise ValueError("Invalid test dataset format.")
    return recipes


@st.cache_resource
def _cached_overview_data() -> dict:
    return load_overview_artifacts()


def render_overview_tab() -> None:
    """Tab 1: Projector-ready Network Overview & Side-by-Side Architecture Demo."""
    st.header("Network Overview & Bipartite-to-Projection Architecture")
    st.write(
        "Live demonstration of how the primary **Recipe ↔ Ingredient Bipartite Network** "
        "projects into the **PMI-Weighted Ingredient Co-Occurrence Network**."
    )

    try:
        data = _cached_overview_data()
    except FileNotFoundError:
        st.warning("Graph artifacts are missing. Run `python -m src.build_graphs` first.")
        return

    kpis = [
        ("Total Recipes", f"{data['total_recipes']:,}"),
        ("Canonical Ingredients", f"{data['canonical_ingredients']:,}"),
        ("Bipartite Edges", f"{data['bipartite_edges']:,}"),
        ("PMI Projection Edges", f"{data['projection_edges']:,}"),
        ("Cuisines", f"{data['num_cuisines']}"),
    ]
    for col, (label, val) in zip(st.columns(5), kpis):
        col.metric(label, val)

    st.divider()

    if "overview_seed" not in st.session_state:
        st.session_state.overview_seed = 42

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2.4, 2.2, 1.0, 1.0])
        preset_names = list(SHOWCASE_PRESETS.keys())
        preset = c1.selectbox(
            "Showcase Preset",
            options=preset_names,
            key="overview_preset",
        )
        default_cuisines = SHOWCASE_PRESETS[preset]
        chosen_cuisines = c2.multiselect(
            "Cuisines (3–4 recommended)",
            options=data["cuisines"],
            default=default_cuisines,
            max_selections=4,
            key=f"overview_cuisines_{preset}",
        )
        n_recipes = c3.slider("Recipes", 3, 6, 4, key="overview_n_recipes")
        with c4:
            st.write("")
            st.write("")
            if st.button("Resample", type="primary", key="overview_resample"):
                st.session_state.overview_seed += 7

    active_cuisines = chosen_cuisines or default_cuisines
    cuisine_colors = {
        c: CUISINE_PALETTE[idx % len(CUISINE_PALETTE)]
        for idx, c in enumerate(active_cuisines)
    }

    recipes, ingredients, bridges = select_showcase_recipes(
        data["recipe_sets"],
        data["g_proj"],
        active_cuisines,
        n_recipes=n_recipes,
        seed=st.session_state.overview_seed,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            fig_bi = build_bipartite_overview_figure(recipes, ingredients, bridges, cuisine_colors)
            st.plotly_chart(fig_bi, width="stretch")
            st.caption(
                f"Showing {len(recipes)} representative recipes and {len(ingredients)} ingredients "
                f"({len(bridges)} cross-cuisine bridge ingredients highlighted in blue)."
            )

    with col_right:
        with st.container(border=True):
            fig_proj = build_projection_overview_figure(data["g_proj"], ingredients, bridges)
            st.plotly_chart(fig_proj, width="stretch")
            st.caption(
                "Induced one-mode PMI projection from `projection_pmi.pkl`: node size scales by "
                "degree, edge thickness scales by PPMI weight, and triadic closures emerge."
            )

    # Shared high-contrast color legend
    pills = [
        f'<span class="legend-pill" style="background:{cuisine_colors[c]};">■ Recipe: {c.replace("_", " ").title()}</span>'
        for c in active_cuisines
    ]
    pills.append(
        f'<span class="legend-pill" style="background:{BRIDGE_COLOR};">● Cross-Cuisine Bridge Ingredient</span>'
    )
    pills.append(
        f'<span class="legend-pill" style="background:{INGREDIENT_COLOR};">● Cuisine-Specific Ingredient</span>'
    )
    pills.append(
        '<span class="legend-pill" style="background:#0D9488;">● Projected Ingredient Node</span>'
    )
    st.markdown(" ".join(pills), unsafe_allow_html=True)


def render_recommendation_tab() -> None:
    """Tab 2: Graph-based recipe recommendations + Bipartite Recommendation Subgraph."""
    st.header("Recipe Recommendation")
    st.write(
        "Enter your available ingredients to discover recipes "
        "using the IDF-weighted Personalized PageRank algorithm."
    )

    if "recommendation_input" not in st.session_state:
        st.session_state.recommendation_input = ""

    with st.container(border=True):
        st.caption("Quick-fill demo presets:")
        chip_cols = st.columns(3)
        demos = [
            ("Chicken, Rice, Onion", "chicken, rice, onion"),
            ("Tomato, Basil, Garlic, Olive Oil", "tomato, basil, garlic, olive oil"),
            ("Soy Sauce, Ginger, Sesame Oil", "soy sauce, ginger, sesame oil"),
        ]
        for col, (label, val) in zip(chip_cols, demos):
            if col.button(label, key=f"rec_demo_{label}"):
                st.session_state.recommendation_input = val

        ingredients = st.text_input(
            "Available ingredients",
            placeholder="chicken, rice, onion",
            key="recommendation_input",
        )
        top_k = st.slider("Number of recommendations", 1, 20, 5)
        run_clicked = st.button("Find Recipes", type="primary")

    if run_clicked:
        items = parse_ingredients(ingredients)
        if not items:
            st.warning("Please enter at least one ingredient.")
            return

        try:
            with st.spinner("Analyzing the recipe network..."):
                result = recommend_recipes(items, top_k=top_k)

            show_warnings(result)
            recommendations = result.get("recommendations", [])
            if not recommendations:
                st.info("No matching recipes found.")
                return

            with st.container(border=True):
                fig_rec = build_recommendation_subgraph(
                    result.get("query_ingredients", items),
                    recommendations,
                )
                st.plotly_chart(fig_rec, width="stretch")
                st.caption(
                    "Solid red edges connect your input ingredients to Top-K recipes (teal squares); "
                    "dashed slate edges show frequently missing complementary ingredients."
                )

            for recipe in recommendations:
                with st.container(border=True):
                    st.subheader(
                        f"Recipe #{recipe['recipe_id']} - "
                        f"{recipe['cuisine'].replace('_', ' ').title()}"
                    )
                    col1, col2 = st.columns(2)
                    col1.metric("Graph Score", f"{recipe['score']:.8e}")
                    col1.caption("Personalized PageRank score")
                    col2.metric("Ingredient Coverage", f"{recipe['coverage_ratio']:.1%}")
                    st.progress(float(recipe["coverage_ratio"]))
                    st.write(
                        "**Matched ingredients:**",
                        ", ".join(recipe["matched_ingredients"]) or "None",
                    )
                    st.write(
                        "**Missing ingredients:**",
                        ", ".join(recipe["missing_ingredients"]) or "None",
                    )

        except Exception as exc:
            st.error(f"Recommendation failed: {exc}")


def render_substitute_tab() -> None:
    """Tab 3: Context-aware ingredient substitutes + One-Mode Substitution Ego Graph."""
    st.header("Ingredient Substitution")
    st.write(
        "Find context-aware ingredient substitutes with co-occurrence penalty "
        "to avoid complement traps (e.g. butter → all-purpose flour)."
    )

    if "sub_target_input" not in st.session_state:
        st.session_state.sub_target_input = ""
    if "sub_context_input" not in st.session_state:
        st.session_state.sub_context_input = ""

    with st.container(border=True):
        st.caption("Quick-fill demo presets:")
        d1, d2, d3, d4 = st.columns(4)
        if d1.button("Edge Case: Butter (Savory)", key="sub_demo_edge"):
            st.session_state.sub_target_input = "butter"
            st.session_state.sub_context_input = "chicken, tomato paste, tomato"
        if d2.button("Baking: Butter (Flour + Sugar + Egg)", key="sub_demo_baking"):
            st.session_state.sub_target_input = "butter"
            st.session_state.sub_context_input = "all-purpose flour, sugar, egg"
        if d3.button("Context-Free: Butter (No Context)", key="sub_demo_context_free"):
            st.session_state.sub_target_input = "butter"
            st.session_state.sub_context_input = ""
        if d4.button("Asian: Soy Sauce (Ginger + Garlic)", key="sub_demo_asian"):
            st.session_state.sub_target_input = "soy sauce"
            st.session_state.sub_context_input = "ginger, garlic, sesame oil"

        target = st.text_input(
            "Ingredient to replace",
            placeholder="butter",
            key="sub_target_input",
        )
        context = st.text_input(
            "Other ingredients in your recipe",
            placeholder="flour, milk",
            key="sub_context_input",
        )
        top_k = st.slider("Number of alternatives", 1, 15, 5)
        run_clicked = st.button("Find Substitutes", type="primary")

    if run_clicked:
        if not target.strip():
            st.warning("Please enter an ingredient to replace.")
            return

        try:
            with st.spinner("Analyzing ingredient relationships..."):
                result = find_contextual_substitutes(
                    target.strip().lower(),
                    parse_ingredients(context),
                    top_k=top_k,
                )

            show_warnings(result)
            substitutes = result.get("substitutes", [])
            if not substitutes:
                st.info("No substitutes found.")
                return

            col_g, col_b = st.columns([1.25, 1.0])
            with col_g:
                with st.container(border=True):
                    fig_ego = build_substitution_ego_graph(
                        result.get("target_ingredient", target.strip().lower()),
                        result.get("context_ingredients", []),
                        substitutes,
                    )
                    st.plotly_chart(fig_ego, width="stretch")
            with col_b:
                with st.container(border=True):
                    fig_bar = build_substitution_bar_chart(substitutes)
                    st.plotly_chart(fig_bar, width="stretch")

            df = pd.DataFrame(substitutes)
            st.dataframe(df, hide_index=True, width="stretch")
            st.caption(
                "Graph similarity does not guarantee that an "
                "ingredient is a suitable culinary replacement."
            )

        except Exception as exc:
            st.error(f"Substitution failed: {exc}")


def render_cuisine_proximity_tab() -> None:
    """Tab 4: Cuisine predictions from manual or test recipes + 3-Signal & 2D PCA visuals."""
    st.header("Cuisine Proximity")
    st.write(
        "Predict the cuisine of a recipe using Personalized "
        "PageRank, Louvain and Node2Vec signals."
    )

    with st.container(border=True):
        input_mode = st.radio(
            "Choose input method",
            [
                "Enter ingredients manually",
                "Select recipe from test dataset",
            ],
            key="cuisine_input_mode",
            horizontal=True,
        )

        items: list[str] = []
        if input_mode == "Enter ingredients manually":
            ingredients = st.text_input(
                "Recipe ingredients",
                placeholder="soy sauce, rice, ginger",
                key="cuisine_input",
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
                    format_func=lambda index: f"Recipe #{recipes[index]['id']}",
                    key="test_recipe_selection",
                )
                selected_recipe = recipes[selected_index]
                items = selected_recipe["ingredients"]
                st.write("**Recipe ID:**", selected_recipe["id"])
                st.write("**Ingredients:**", ", ".join(items))
                st.caption(f"Available test recipes: {len(recipes):,}")

            except FileNotFoundError:
                st.warning("The clean_test.json dataset is missing.")
                return
            except Exception as exc:
                st.error(f"Could not load test recipes: {exc}")
                return

        run_clicked = st.button("Predict Cuisine", type="primary")

    if run_clicked:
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
                    "Predicted cuisine: " + cuisine.replace("_", " ").title()
                )

            scores = result.get("top_cuisines", [])
            if scores:
                col_bar, col_pca = st.columns(2)
                with col_bar:
                    with st.container(border=True):
                        fig_bar = build_cuisine_proximity_bar_chart(scores)
                        st.plotly_chart(fig_bar, width="stretch")
                with col_pca:
                    with st.container(border=True):
                        fig_pca = build_cuisine_pca_figure(
                            result.get("query_ingredients", items),
                            cuisine,
                        )
                        if fig_pca is not None:
                            st.plotly_chart(fig_pca, width="stretch")
                        else:
                            st.info("Node2Vec centroids not found for 2D PCA plot.")

                df = pd.DataFrame(scores)
                st.subheader("Cuisine Proximity Scores")
                st.dataframe(df, hide_index=True, width="stretch")

            communities = result.get("dominant_communities", [])
            st.write("**Dominant communities:**", communities)

        except NotImplementedError:
            st.info("Cuisine prediction is currently under development.")
        except FileNotFoundError:
            st.warning("Required model files are missing.")
        except Exception as exc:
            st.error(f"Cuisine prediction failed: {exc}")


def _render_tool_trace(tools_used: list[dict]) -> None:
    """Renders collapsible Graph Tools Used badge for transparency."""
    if not tools_used:
        return
    names = ", ".join(dict.fromkeys(t["name"] for t in tools_used))
    with st.expander(f"Graph Tools Used ({len(tools_used)}: {names})", expanded=False):
        for idx, entry in enumerate(tools_used, start=1):
            st.markdown(f"**{idx}. `{entry['name']}`**")
            st.caption(f"Arguments: `{json.dumps(entry['args'], ensure_ascii=False)}`")
            st.json(entry["result"])


def render_ai_chef_tab() -> None:
    """Tab 5: Gemini-powered AI Chef chatbot with collapsible Graph Tools trace."""
    st.header("AI Chef")
    st.write(
        "Ask questions about recipes, ingredients, "
        "substitutions, cuisines, and graph-grounded recipe blueprints."
    )

    if "chef_messages" not in st.session_state:
        st.session_state.chef_messages = []

    if st.button("Clear Conversation"):
        st.session_state.chef_messages = []
        st.rerun()

    for message in st.session_state.chef_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_tool_trace(message.get("tools", []))

    with st.container(border=True):
        with st.form("ai_chef_form", clear_on_submit=True):
            prompt = st.text_input(
                "Ask your AI Chef...",
                placeholder="What can I make with chicken, garlic and tomato?",
                key="ai_chef_prompt",
            )
            submitted = st.form_submit_button("Send", type="primary")

    if submitted and prompt.strip():
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chef_messages
        ]
        st.session_state.chef_messages.append({
            "role": "user",
            "content": prompt.strip(),
        })

        with st.chat_message("user"):
            st.markdown(prompt.strip())

        with st.chat_message("assistant"):
            with st.spinner("AI Chef is querying the recipe graph..."):
                answer, tool_trace = run_chef_agent_with_trace(prompt.strip(), history)
            st.markdown(answer)
            _render_tool_trace(tool_trace)

        st.session_state.chef_messages.append({
            "role": "assistant",
            "content": answer,
            "tools": tool_trace,
        })


def main() -> None:
    """Combines all 6 projector-ready application tabs."""
    st.set_page_config(
        page_title="SNA AI Chef",
        page_icon="🍳",
        layout="wide",
    )
    st.markdown(PROJECTOR_CSS, unsafe_allow_html=True)

    st.title("Recipe and Ingredient Network Analysis")
    st.caption(
        "Social Network Analysis | Bipartite & PMI Graphs | "
        "Graph-Based Recommendations | Gemini AI Chef"
    )

    tabs = st.tabs([
        "Network Overview",
        "Full Graph Explorer",
        "Recipe Recommendation",
        "Ingredient Substitution",
        "Cuisine Proximity",
        "AI Chef",
        "Network Analytics",
    ])

    with tabs[0]:
        render_overview_tab()

    with tabs[1]:
        render_full_graph_explorer_tab()

    with tabs[2]:
        render_recommendation_tab()

    with tabs[3]:
        render_substitute_tab()

    with tabs[4]:
        render_cuisine_proximity_tab()

    with tabs[5]:
        render_ai_chef_tab()

    with tabs[6]:
        try:
            render_analytics_tab()
        except NotImplementedError:
            st.info("Network analytics is currently under development.")
        except FileNotFoundError:
            st.warning("Required analytics files are missing.")
        except Exception as exc:
            st.error(f"Analytics failed: {exc}")


if __name__ == "__main__":
    main()
