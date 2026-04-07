import json
from pathlib import Path

from src.exercise1_apriori import (
    analyze_cuisine,
    build_cuisine_lookup,
    normalize_cuisine_name,
    summarize_dataset,
    write_cuisine_analysis,
    write_dataset_summary,
)


def sample_recipes() -> list[dict[str, object]]:
    return [
        {
            "id": 1,
            "cuisine": "italian",
            "ingredients": ["tomato", "basil", "garlic"],
        },
        {
            "id": 2,
            "cuisine": "italian",
            "ingredients": ["tomato", "basil", "olive oil"],
        },
        {
            "id": 3,
            "cuisine": "mexican",
            "ingredients": ["lime", "cilantro", "garlic"],
        },
    ]


def test_normalize_cuisine_name_trims_and_lowercases() -> None:
    assert normalize_cuisine_name("  Southern_US  ") == "southern_us"


def test_summarize_dataset_counts_recipes_and_cuisines() -> None:
    summary = summarize_dataset(sample_recipes())

    assert summary["total_recipes"] == 3
    assert summary["total_cuisines"] == 2
    assert summary["cuisine_frequency"]["italian"] == 2


def test_build_cuisine_lookup_groups_transactions() -> None:
    lookup = build_cuisine_lookup(sample_recipes())

    assert set(lookup) == {"italian", "mexican"}
    assert lookup["italian"][0] == ["basil", "garlic", "tomato"]


def test_analyze_cuisine_returns_top_itemset_and_rules() -> None:
    transactions = [["bread", "butter"] for _ in range(100)]
    transactions.extend([["tea"] for _ in range(100)])
    transactions.extend([["coffee"] for _ in range(100)])

    result = analyze_cuisine("breakfast", transactions)

    assert result["cuisine"] == "breakfast"
    assert result["recipe_count"] == 300
    assert result["top_itemset"] == {"items": ["bread", "butter"], "support": 0.3333}
    assert result["rules"]
    assert result["rules"][0]["lift"] > 2


def test_output_files_are_written(tmp_path: Path) -> None:
    summary = summarize_dataset(sample_recipes())
    result = {
        "cuisine": "italian",
        "recipe_count": 2,
        "support_threshold": 50.0,
        "confidence_threshold": 0.5,
        "top_itemset": {"items": ["basil", "tomato"], "support": 1.0},
        "rules": [],
    }

    write_dataset_summary(summary, tmp_path)
    write_cuisine_analysis(result, tmp_path)

    dataset_summary = json.loads(
        (tmp_path / "dataset_summary.json").read_text(encoding="utf-8")
    )
    cuisine_summary = json.loads(
        (tmp_path / "italian_analysis.json").read_text(encoding="utf-8")
    )

    assert dataset_summary["total_recipes"] == 3
    assert cuisine_summary["cuisine"] == "italian"
