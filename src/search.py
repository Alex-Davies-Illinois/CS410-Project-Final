import json
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "players.json"


@lru_cache(maxsize=4)
def _load_index(file_path, modified_time):
    with open(file_path, encoding="utf-8") as file:
        players = json.load(file)

    if not isinstance(players, list):
        raise ValueError("Player data must be a JSON list.")

    if not players:
        return players, None, None

    profiles = []

    for player in players:
        profile = player.get("profile")

        if not isinstance(profile, str) or not profile.strip():
            raise ValueError("Each player needs nonempty profile text.")

        profiles.append(profile)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
    )
    vectors = vectorizer.fit_transform(profiles)

    return players, vectorizer, vectors


@lru_cache(maxsize=1)
def _get_semantic_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
    )


@lru_cache(maxsize=4)
def _load_semantic_index(file_path, modified_time):
    players, _, _ = _load_index(file_path, modified_time)

    if not players:
        return None

    profiles = [player["profile"] for player in players]

    return _get_semantic_model().encode(
        profiles,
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