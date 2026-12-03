import json
from functools import lru_cache
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "players.json"


def _strengths(stats):
    rules = [
        (
            "passes_completed",
            "passes_attempted",
            30,
            0.85,
            "Accurate passer with reliable distribution.",
        ),
        (
            "aerial_duels_won",
            "aerial_duels_attempted",
            10,
            0.60,
            "Strong aerial duel success; wins headers in the air.",
        ),
        (
            "ground_defending_duels_won",
            "ground_defending_duels_attempted",
            10,
            0.60,
            "Strong defensive ground duel success; wins ground challenges.",
        ),
    ]

    descriptions = []

    for won_key, attempted_key, minimum, threshold, text in rules:
        attempted = stats.get(attempted_key, 0)
        won = stats.get(won_key, 0)

        if attempted >= minimum and won / attempted >= threshold:
            descriptions.append(text)

    return descriptions


def _build_search_text(player):
    stats = player.get("stats") or {}
    parts = [player.get("position") or "Player"]
    parts.extend(_strengths(stats))

    actions = [
        (
            "smart_passes_completed",
            "Completes smart passes and through balls.",
        ),
        ("crosses_completed", "Completes crosses."),
        (
            "shots_on_target",
            "Takes shots and records shots on target.",
        ),
        ("interceptions", "Makes interceptions."),
        ("recoveries", "Recovers the ball."),
        ("clearances", "Makes clearances."),
        ("goalkeeper_actions", "Performs goalkeeper actions."),
    ]

    for key, text in actions:
        if stats.get(key, 0) > 0:
            parts.append(text)

    return " ".join(parts)


def _build_profile(player):
    stats = player.get("stats") or {}
    name = player.get("name") or "Player"
    position = player.get("position") or "Unknown position"
    matches = stats.get("matches_with_events", 0)

    parts = [
        f"{name}. Position: {position}.",
        f"Matches with recorded events: {matches}.",
    ]

    rate_fields = [
        ("passes_completed", "passes_attempted", "Passes completed"),
        (
            "aerial_duels_won",
            "aerial_duels_attempted",
            "Aerial duels won",
        ),
        (
            "ground_defending_duels_won",
            "ground_defending_duels_attempted",
            "Defensive ground duels won",
        ),
        (
            "ground_attacking_duels_won",
            "ground_attacking_duels_attempted",
            "Attacking ground duels won",
        ),
        ("crosses_completed", "crosses_attempted", "Crosses completed"),
        (
            "smart_passes_completed",
            "smart_passes_attempted",
            "Smart or through passes completed",
        ),
    ]

    for completed_key, attempted_key, label in rate_fields:
        attempted = stats.get(attempted_key, 0)
        completed = stats.get(completed_key, 0)

        if attempted:
            percentage = completed / attempted * 100
            parts.append(
                f"{label}: {completed} of {attempted} "
                f"({percentage:.1f}%)."
            )

    for description in _strengths(stats):
        parts.append(
            f"{description.rstrip('.')} in the recorded sample."
        )

    shots = stats.get("shots", 0)

    if shots:
        on_target = stats.get("shots_on_target", 0)
        goals = stats.get("goals", 0)

        parts.append(
            f"Shooting: {on_target} shots on target from "
            f"{shots} attempts, with {goals} goals."
        )

    count_fields = [
        ("interceptions", "interceptions"),
        ("recoveries", "ball recoveries"),
        ("clearances", "clearances"),
        ("goalkeeper_actions", "goalkeeper actions"),
    ]

    for key, label in count_fields:
        count = stats.get(key, 0)

        if count:
            parts.append(f"Recorded {count} {label}.")

    return " ".join(parts)


@lru_cache(maxsize=4)
def _load_index(file_path, modified_time):
    with open(file_path, encoding="utf-8-sig") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Player data must be a JSON list.")

    if not records:
        return [], None, None

    players = []
    search_texts = []

    for record in records:
        player = dict(record)
        profile = player.get("profile")

        if profile is None or (
            isinstance(profile, str) and not profile.strip()
        ):
            player["profile"] = _build_profile(player)
            search_text = _build_search_text(player)

        else:
            if not isinstance(profile, str):
                raise ValueError("Profile text must be a string or null.")

            search_text = profile

        players.append(player)
        search_texts.append(search_text)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
    )

    vectors = vectorizer.fit_transform(search_texts)

    return players, vectorizer, vectors


@lru_cache(maxsize=1)
def _get_semantic_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
    )


@lru_cache(maxsize=4)
def _load_semantic_index(file_path, modified_time):
    players, _, _ = _load_index(file_path, modified_time)

    if not players:
        return None

    with open(file_path, encoding="utf-8-sig") as file:
        records = json.load(file)

    search_texts = []

    for player in records:
        profile = player.get("profile")

        if isinstance(profile, str) and profile.strip():
            search_texts.append(profile)
        else:
            search_texts.append(_build_search_text(player))

    return _get_semantic_model().encode(
        search_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def search_players(
    query,
    method="tfidf",
    position=None,
    max_age=None,
    league=None,
    top_k=5,
    *,
    data_path=None,
):
    if method not in {"tfidf", "semantic"}:
        raise ValueError("method must be 'tfidf' or 'semantic'.")

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    if not query.strip():
        return []

    path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path = path.resolve()
    modified_time = path.stat().st_mtime_ns

    players, vectorizer, profile_vectors = _load_index(
        str(path), modified_time
    )

    if not players:
        return []

    eligible_indices = []

    for index, player in enumerate(players):
        if position is not None:
            player_position = str(player.get("position") or "")

            if player_position.casefold() != position.casefold():
                continue

        if league is not None:
            player_league = str(player.get("league") or "")

            if player_league.casefold() != league.casefold():
                continue

        if max_age is not None:
            age = player.get("age_at_season_start")

            if age is None or age > max_age:
                continue

        eligible_indices.append(index)

    if not eligible_indices:
        return []

    if method == "tfidf":
        query_vector = vectorizer.transform([query])
        candidate_vectors = profile_vectors[eligible_indices]

    else:
        embeddings = _load_semantic_index(str(path), modified_time)
        candidate_vectors = embeddings[eligible_indices]

        query_vector = _get_semantic_model().encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    scores = cosine_similarity(query_vector, candidate_vectors).ravel()

    ranked_matches = sorted(
        zip(eligible_indices, scores),
        key=lambda match: match[1],
        reverse=True,
    )

    results = []

    for index, score in ranked_matches:
        if score <= 0:
            continue

        result = dict(players[index])
        result["search_score"] = float(score)
        results.append(result)

        if len(results) == top_k:
            break

    return results