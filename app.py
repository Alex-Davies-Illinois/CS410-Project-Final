import json
from pathlib import Path

import streamlit as st
from src.search import search_players

def format_rate(value):
    return f"{value:.1%}" if value is not None else "N/A"

st.set_page_config(
    page_title="ScoutPhrase",
    layout="wide"
)

# Load player data for filter options
data_path = Path(__file__).parent / "data/processed/players.json"

with open(data_path, encoding="utf-8-sig") as file:
    players = json.load(file)

positions = sorted({
    p["position"] for p in players if p.get("position")
})

leagues = sorted({
    p["league"] for p in players if p.get("league")
})

# Page heading
st.title("ScoutPhrase: Explainable Soccer Player Search")

st.write(
    "Describe the abilities you're looking for and "
    "explore players with supporting match statistics."
)

st.caption(
    "Example searches: dominant in the air, accurate passer "
    "with reliable distribution, intercepts opposition passes."
)

# Search controls
with st.form("player_search"):
    query = st.text_input(
        "Describe your ideal player",
        placeholder="Dominant in the air and good at winning headers"
    )

    method = st.radio(
        "Search method",
        ["TF-IDF", "Semantic"],
        horizontal=True
    )

    st.caption(
        "TF-IDF matches keywords and phrases. "
        "Semantic search matches descriptions based on their meaning."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        position = st.selectbox(
            "Position",
            ["Any"] + positions
        )

    with col2:
        max_age = st.selectbox(
            "Maximum age",
            ["Any"] + list(range(15, 41))
        )

    with col3:
        league = st.selectbox(
            "League",
            ["Any"] + leagues
        )

    st.caption(
        "Select age, position, and league filters separately. "
        "Age is measured at the start of the 2017 season."
    )

    submitted = st.form_submit_button("Search players")

# Retrieve and display results
if submitted:
    if not query.strip():
        st.warning("Please enter a player description.")

    else:
        with st.spinner("Searching for players..."):
            results = search_players(
                query=query,
                method="tfidf" if method == "TF-IDF" else "semantic",
                position=None if position == "Any" else position,
                max_age=None if max_age == "Any" else max_age,
                league=None if league == "Any" else league,
                top_k=5
            )

        st.subheader("Search results")

        st.caption(
            f'Showing {len(results)} results for "{query}" '
            f'using {method} search.'
        )

        if not results:
            st.info(
                "No matching players found. Try a different description, "
                "another search method, or fewer filters."
            )

        for rank, player in enumerate(results, start=1):
            with st.container(border=True):
                st.subheader(f"{rank}. {player['name']}")

                st.write(
                    f"{player['position']} | "
                    f"Age: {player['age_at_season_start']} | "
                    f"{player['league']}"
                )

                st.metric(
                    "Search similarity",
                    f"{player['search_score']:.3f}"
                )

                st.write(player["profile"])

                with st.expander("View supporting statistics"):
                    stats = player["stats"]

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Pass completion",
                        format_rate(stats.get("pass_completion"))
                    )

                    col2.metric(
                        "Aerial duel success",
                        format_rate(stats.get("aerial_duel_win_rate"))
                    )

                    col3.metric(
                        "Matches sampled",
                        stats.get("matches_with_events", 0)
                    )

                    st.table([
                        {
                            "Statistic": "Passes completed",
                            "Value": f"{stats['passes_completed']} / {stats['passes_attempted']}"
                        },
                        {
                            "Statistic": "Aerial duels won",
                            "Value": f"{stats['aerial_duels_won']} / {stats['aerial_duels_attempted']}"
                        },
                        {
                            "Statistic": "Defensive ground duels won",
                            "Value": f"{stats['ground_defending_duels_won']} / {stats['ground_defending_duels_attempted']}"
                        },
                        {
                            "Statistic": "Crosses completed",
                            "Value": str(stats["crosses_completed"])
                        },
                        {
                            "Statistic": "Smart / through passes completed",
                            "Value": str(stats["smart_passes_completed"])
                        },
                        {
                            "Statistic": "Shots on target",
                            "Value": str(stats["shots_on_target"])
                        },
                        {
                            "Statistic": "Goals",
                            "Value": str(stats["goals"])
                        },
                        {
                            "Statistic": "Interceptions",
                            "Value": str(stats["interceptions"])
                        },
                        {
                            "Statistic": "Ball recoveries",
                            "Value": str(stats["recoveries"])
                        },
                        {
                            "Statistic": "Clearances",
                            "Value": str(stats["clearances"])
                        }
                    ])

        st.caption(
            "Search scores represent text similarity, not player "
            "ability. Statistics are based on sampled matches."
        )
