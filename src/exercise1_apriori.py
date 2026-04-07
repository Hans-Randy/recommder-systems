from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from apyori import apriori


DEFAULT_DATA_PATH = Path("data/recipies.json")
DEFAULT_OUTPUT_DIR = Path("outputs/exercise1")


def load_recipes(data_path: Path) -> list[dict[str, Any]]:
    with data_path.open("r", encoding="utf-8") as file:
        recipes = json.load(file)

    if not isinstance(recipes, list):
        raise ValueError("Expected recipies.json to contain a list of recipe objects.")

    return recipes


def normalize_cuisine_name(value: str) -> str:
    return value.strip().lower()


def build_cuisine_lookup(recipes: list[dict[str, Any]]) -> dict[str, list[list[str]]]:
    cuisine_lookup: dict[str, list[list[str]]] = defaultdict(list)

    for recipe in recipes:
        cuisine = normalize_cuisine_name(str(recipe.get("cuisine", "")))
        ingredients = recipe.get("ingredients", [])
        if not cuisine or not isinstance(ingredients, list) or not ingredients:
            continue

        cleaned_ingredients = sorted(
            {
                str(ingredient).strip()
                for ingredient in ingredients
                if str(ingredient).strip()
            }
        )
        if cleaned_ingredients:
            cuisine_lookup[cuisine].append(cleaned_ingredients)

    return dict(cuisine_lookup)


def summarize_dataset(recipes: list[dict[str, Any]]) -> dict[str, Any]:
    cuisine_counter = Counter()
    for recipe in recipes:
        cuisine = normalize_cuisine_name(str(recipe.get("cuisine", "")))
        if cuisine:
            cuisine_counter[cuisine] += 1

    return {
        "total_recipes": len(recipes),
        "total_cuisines": len(cuisine_counter),
        "cuisine_frequency": dict(cuisine_counter.most_common()),
    }


def apriori_support_threshold(transaction_count: int) -> float:
    if transaction_count <= 0:
        raise ValueError("Transaction count must be positive.")
    return min(100 / transaction_count, 1.0)


def run_apriori_for_cuisine(transactions: list[list[str]]) -> list[Any]:
    min_support = apriori_support_threshold(len(transactions))
    return list(
        apriori(
            transactions,
            min_support=min_support,
            min_confidence=0.5,
        )
    )


def relation_record_sort_key(record: Any) -> tuple[float, int, tuple[str, ...]]:
    items = tuple(sorted(str(item) for item in record.items))
    return (-float(record.support), -len(items), items)


def format_rule(ordered_statistic: Any, support: float) -> dict[str, Any]:
    antecedent = sorted(str(item) for item in ordered_statistic.items_base)
    consequent = sorted(str(item) for item in ordered_statistic.items_add)
    return {
        "antecedent": antecedent,
        "consequent": consequent,
        "support": round(float(support), 4),
        "confidence": round(float(ordered_statistic.confidence), 4),
        "lift": round(float(ordered_statistic.lift), 4),
    }


def extract_rules(
    records: list[Any], minimum_lift: float = 2.0
) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []

    for record in records:
        for ordered_statistic in record.ordered_statistics:
            if ordered_statistic.lift <= minimum_lift:
                continue
            if not ordered_statistic.items_base or not ordered_statistic.items_add:
                continue
            rules.append(format_rule(ordered_statistic, record.support))

    rules.sort(
        key=lambda rule: (
            -rule["lift"],
            -rule["confidence"],
            -rule["support"],
            tuple(rule["antecedent"]),
            tuple(rule["consequent"]),
        )
    )
    return rules


def top_itemset(records: list[Any]) -> dict[str, Any] | None:
    if not records:
        return None

    top_record = sorted(records, key=relation_record_sort_key)[0]
    return {
        "items": sorted(str(item) for item in top_record.items),
        "support": round(float(top_record.support), 4),
    }


def analyze_cuisine(cuisine: str, transactions: list[list[str]]) -> dict[str, Any]:
    records = run_apriori_for_cuisine(transactions)
    return {
        "cuisine": cuisine,
        "recipe_count": len(transactions),
        "support_threshold": round(apriori_support_threshold(len(transactions)), 4),
        "confidence_threshold": 0.5,
        "top_itemset": top_itemset(records),
        "rules": extract_rules(records),
    }


def print_dataset_summary(summary: dict[str, Any]) -> None:
    print(f"Total recipes: {summary['total_recipes']}")
    print(f"Available cuisines: {summary['total_cuisines']}")


def print_analysis_result(result: dict[str, Any]) -> None:
    print(f"\nCuisine: {result['cuisine']}")
    print(f"Recipes: {result['recipe_count']}")

    top_group = result["top_itemset"]
    if top_group is None:
        print("No frequent itemsets were found for this cuisine.")
    else:
        print(f"Top ingredient group: {top_group['items']}")
        print(f"Support: {top_group['support']}")

    rules = result["rules"]
    if not rules:
        print("No rules with lift > 2 were found.")
        return

    print("Rules with lift > 2:")
    for index, rule in enumerate(rules, start=1):
        print(
            f"{index}. {rule['antecedent']} -> {rule['consequent']} | "
            f"support={rule['support']} confidence={rule['confidence']} lift={rule['lift']}"
        )


def ensure_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def write_dataset_summary(summary: dict[str, Any], output_dir: Path) -> None:
    ensure_output_dir(output_dir)
    write_json(output_dir / "dataset_summary.json", summary)


def write_cuisine_analysis(result: dict[str, Any], output_dir: Path) -> None:
    ensure_output_dir(output_dir)
    safe_cuisine = result["cuisine"].replace(" ", "_")
    write_json(output_dir / f"{safe_cuisine}_analysis.json", result)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apriori cuisine recommender")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to recipies.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for saved outputs",
    )
    parser.add_argument(
        "--cuisine",
        type=str,
        default=None,
        help="Optional single cuisine to analyze without entering the prompt loop",
    )
    return parser


def run_single_query(
    user_input: str,
    cuisine_lookup: dict[str, list[list[str]]],
    output_dir: Path,
) -> bool:
    normalized_cuisine = normalize_cuisine_name(user_input)
    if normalized_cuisine == "exit":
        return False

    if normalized_cuisine not in cuisine_lookup:
        print(f"We don't have recommendations for {user_input}")
        return True

    result = analyze_cuisine(normalized_cuisine, cuisine_lookup[normalized_cuisine])
    print_analysis_result(result)
    write_cuisine_analysis(result, output_dir)
    return True


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    if not args.data_path.exists():
        raise FileNotFoundError(
            f"Could not find dataset at {args.data_path}. Add recipies.json to the data directory first."
        )

    recipes = load_recipes(args.data_path)
    summary = summarize_dataset(recipes)
    cuisine_lookup = build_cuisine_lookup(recipes)

    print_dataset_summary(summary)
    write_dataset_summary(summary, args.output_dir)

    if args.cuisine is not None:
        run_single_query(args.cuisine, cuisine_lookup, args.output_dir)
        return

    while True:
        user_input = input("\nEnter a cuisine type (or 'exit' to quit): ")
        if not run_single_query(user_input, cuisine_lookup, args.output_dir):
            break


if __name__ == "__main__":
    main()
