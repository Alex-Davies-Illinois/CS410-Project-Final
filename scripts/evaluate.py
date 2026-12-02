import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.search import search_players


TOP_K = 5
METHODS = ("tfidf", "semantic")


def resolve_path(value):
    path = Path(value)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


def load_queries(path):
    with open(path, encoding="utf-8-sig") as file:
        queries = json.load(file)

    if not isinstance(queries, list) or not queries:
        raise ValueError("Queries must be a nonempty JSON list.")

    seen_ids = set()

    for query in queries:
        query_id = str(query["query_id"])

        if query_id in seen_ids:
            raise ValueError(f"Duplicate query ID: {query_id}")

        if not isinstance(query.get("query"), str):
            raise ValueError(f"Query text must be a string: {query_id}")

        if not query["query"].strip():
            raise ValueError(f"Query text is empty: {query_id}")

        query["query_id"] = query_id
        seen_ids.add(query_id)

    return queries


def load_relevance(path):
    judgments = {}

    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"query_id", "player_id", "relevance"}

        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                "Relevance CSV needs query_id, player_id, relevance columns."
            )

        for row in reader:
            key = (
                row["query_id"].strip(),
                row["player_id"].strip(),
            )

            if key in judgments:
                raise ValueError(f"Duplicate relevance judgment: {key}")

            relevance = int(row["relevance"])

            if relevance not in (0, 1):
                raise ValueError("Relevance must be 0 or 1.")

            judgments[key] = relevance

    return judgments


def count_relevant(query_id, results, judgments):
    relevant_count = 0
    seen_players = set()

    for player in results[:TOP_K]:
        player_id = str(player["player_id"])

        if player_id in seen_players:
            raise ValueError(f"Duplicate retrieved player: {player_id}")

        seen_players.add(player_id)
        key = (query_id, player_id)

        if key not in judgments:
            raise ValueError(
                f"Missing relevance judgment for query {query_id}, "
                f"player {player_id}. Review this player before scoring."
            )

        relevant_count += judgments[key]

    return relevant_count


def evaluate(queries, judgments, data_path):
    rows = []

    for method in METHODS:
        print(f"\nWarming up {method}...")

        search_players(
            queries[0]["query"],
            method=method,
            top_k=TOP_K,
            data_path=str(data_path),
        )

        for query in queries:
            start = perf_counter()

            results = search_players(
                query=query["query"],
                method=method,
                position=query.get("position"),
                max_age=query.get("max_age"),
                league=query.get("league"),
                top_k=TOP_K,
                data_path=str(data_path),
            )

            elapsed_ms = (perf_counter() - start) * 1000
            relevant_count = count_relevant(
                query["query_id"], results, judgments
            )

            precision = relevant_count / TOP_K

            rows.append({
                "query_id": query["query_id"],
                "query": query["query"],
                "method": method,
                "position": query.get("position"),
                "max_age": query.get("max_age"),
                "league": query.get("league"),
                "precision_at_5": precision,
                "response_time_ms": elapsed_ms,
                "returned_count": len(results),
                "relevant_count": relevant_count,
                "retrieved_player_ids": json.dumps(
                    [str(player["player_id"]) for player in results]
                ),
                "data_file": str(data_path),
            })

            print(
                f"{query['query_id']} | {method} | "
                f"P@5: {precision:.3f} | {elapsed_ms:.2f} ms"
            )

    return rows


def save_results(rows, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Compare TF-IDF and semantic player retrieval."
    )
    parser.add_argument("--data", default="data/processed/players.json")
    parser.add_argument("--queries", default="evaluation/queries.json")
    parser.add_argument("--relevance", default="evaluation/relevance.csv")
    parser.add_argument("--output", default="evaluation/results.csv")
    args = parser.parse_args()

    data_path = resolve_path(args.data)
    queries = load_queries(resolve_path(args.queries))
    judgments = load_relevance(resolve_path(args.relevance))
    output_path = resolve_path(args.output)

    if any(query["query_id"].startswith("sample_") for query in queries):
        print("SYNTHETIC DEVELOPMENT EVALUATION — not final project results.")

    rows = evaluate(queries, judgments, data_path)
    save_results(rows, output_path)

    print("\nAverage results:")

    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        precision = mean(row["precision_at_5"] for row in method_rows)
        response_ms = mean(row["response_time_ms"] for row in method_rows)

        print(
            f"{method}: P@5 = {precision:.3f}, "
            f"query time = {response_ms:.2f} ms"
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()