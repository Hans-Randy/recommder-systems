from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


DEFAULT_DATA_PATH = Path("data/meta_Digital_Music.json.gz")
DEFAULT_OUTPUT_DIR = Path("outputs/exercise2")
DEFAULT_RECOMMENDATIONS_PATH = DEFAULT_OUTPUT_DIR / "song_recommendations.json"
DEFAULT_SUMMARY_PATH = DEFAULT_OUTPUT_DIR / "dataset_summary.json"

HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
HTML_ALT_PATTERN = re.compile(r'alt\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
NON_WORD_PATTERN = re.compile(r"[^a-z0-9]+")
WHITESPACE_PATTERN = re.compile(r"\s+")

FEATURE_COLUMNS = ["title", "description", "brand", "main_cat", "rank"]


def load_songs_dataframe(data_path: Path) -> pd.DataFrame:
    songs_firstname = pd.read_json(data_path, lines=True, compression="gzip")
    return songs_firstname


def flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    if isinstance(value, list):
        return " ".join(flatten_text(item) for item in value)
    if isinstance(value, dict):
        return " ".join(flatten_text(item) for item in value.values())
    return str(value)


def clean_text(value: Any) -> str:
    text = html.unescape(flatten_text(value)).lower()
    alt_text = " ".join(HTML_ALT_PATTERN.findall(text))
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = f"{text} {alt_text}".strip()
    text = NON_WORD_PATTERN.sub(" ", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def clean_display_text(value: Any) -> str:
    text = html.unescape(flatten_text(value))
    alt_text = " ".join(HTML_ALT_PATTERN.findall(text))
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = f"{text} {alt_text}".strip()
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    cleaned_fallback = clean_text(value)
    if not text or "<" in text or ">" in text:
        return cleaned_fallback.title()
    return text


def normalize_title(value: str) -> str:
    return clean_text(value)


def clean_rank_text(value: Any) -> str:
    text = clean_text(value)
    return text.replace(" in cds vinyl", " cds vinyl")


def build_combined_text(row: pd.Series) -> str:
    parts = [
        clean_text(row.get("title", "")),
        clean_text(row.get("description", "")),
        clean_text(row.get("brand", "")),
        clean_text(row.get("main_cat", "")),
        clean_rank_text(row.get("rank", "")),
    ]
    return " ".join(part for part in parts if part).strip()


def count_empty_values(series: pd.Series) -> int:
    return int(series.map(lambda value: clean_text(value) == "").sum())


def summarize_music_dataset(df: pd.DataFrame) -> dict[str, Any]:
    inspected_columns = [
        "title",
        "description",
        "brand",
        "main_cat",
        "rank",
        "feature",
        "category",
        "also_buy",
        "also_view",
        "tech1",
        "tech2",
        "fit",
        "similar_item",
    ]
    summary = {
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "columns": list(df.columns),
        "empty_content": {},
        "selected_feature_columns": FEATURE_COLUMNS,
        "dropped_columns_reason": {
            "category": "Almost always empty and not useful for similarity.",
            "tech1": "Completely empty in this dataset.",
            "tech2": "Completely empty in this dataset.",
            "fit": "Completely empty in this dataset.",
            "similar_item": "Completely empty in this dataset.",
            "feature": "Nearly always empty, so it adds little signal.",
            "also_buy": "Sparse and optional for this assignment.",
            "also_view": "Sparse and optional for this assignment.",
        },
    }

    for column in inspected_columns:
        if column not in df.columns:
            continue
        summary["empty_content"][column] = {
            "nulls": int(df[column].isna().sum()),
            "empty_after_cleaning": count_empty_values(df[column]),
        }

    return summary


def prepare_songs_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    prepared = df.copy()
    prepared["clean_title"] = prepared["title"].map(clean_text)
    prepared["display_title"] = prepared["title"].map(clean_display_text)
    empty_title_removed = int((prepared["clean_title"] == "").sum())
    prepared = prepared[prepared["clean_title"] != ""].copy()

    prepared["normalized_title"] = prepared["title"].map(normalize_title)
    prepared["combined_text"] = prepared.apply(build_combined_text, axis=1)
    empty_combined_removed = int((prepared["combined_text"] == "").sum())
    prepared = prepared[prepared["combined_text"] != ""].copy()
    prepared["combined_text_length"] = prepared["combined_text"].str.len()

    before_deduplication = len(prepared)

    prepared = (
        prepared.sort_values(
            by=["combined_text_length", "title"],
            ascending=[False, True],
            kind="stable",
        )
        .drop_duplicates(subset="normalized_title", keep="first")
        .reset_index(drop=True)
    )

    prep_summary = {
        "rows_with_empty_title_removed": empty_title_removed,
        "rows_with_empty_combined_text_removed": empty_combined_removed,
        "rows_removed_by_deduplication": int(before_deduplication - len(prepared)),
        "rows_after_deduplication": int(len(prepared)),
    }

    return prepared, prep_summary


def build_vectorizer_and_model(
    combined_text: pd.Series,
) -> tuple[TfidfVectorizer, Any, NearestNeighbors]:
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(combined_text)
    model = NearestNeighbors(metric="cosine", algorithm="brute")
    model.fit(tfidf_matrix)
    return vectorizer, tfidf_matrix, model


def choose_neighbor_count(row_count: int, limit: int = 25) -> int:
    return min(limit, row_count)


def build_recommendation_map(
    df: pd.DataFrame, tfidf_matrix: Any, model: NearestNeighbors
) -> dict[str, list[str]]:
    neighbor_count = choose_neighbor_count(len(df))
    _, indices = model.kneighbors(tfidf_matrix, n_neighbors=neighbor_count)

    recommendations: dict[str, list[str]] = {}
    titles = (
        df["display_title"].tolist() if "display_title" in df else df["title"].tolist()
    )
    normalized_titles = df["normalized_title"].tolist()

    for row_index, neighbor_indices in enumerate(indices):
        current_normalized_title = normalized_titles[row_index]
        seen_titles = {current_normalized_title}
        current_recommendations: list[str] = []

        for neighbor_index in neighbor_indices:
            neighbor_normalized_title = normalized_titles[int(neighbor_index)]
            if neighbor_normalized_title in seen_titles:
                continue

            seen_titles.add(neighbor_normalized_title)
            current_recommendations.append(titles[int(neighbor_index)])
            if len(current_recommendations) == 10:
                break

        recommendations[current_normalized_title] = current_recommendations

    return recommendations


def ensure_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def build_and_save_recommendations(
    data_path: Path,
    output_dir: Path,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    ensure_output_dir(output_dir)
    songs_firstname = load_songs_dataframe(data_path)
    dataset_summary = summarize_music_dataset(songs_firstname)
    prepared_df, prep_summary = prepare_songs_dataframe(songs_firstname)
    _, tfidf_matrix, model = build_vectorizer_and_model(prepared_df["combined_text"])
    recommendations = build_recommendation_map(prepared_df, tfidf_matrix, model)

    output_summary = {
        **dataset_summary,
        **prep_summary,
        "stored_recommendation_titles": int(len(recommendations)),
    }

    write_json(output_dir / "song_recommendations.json", recommendations)
    write_json(output_dir / "dataset_summary.json", output_summary)
    return recommendations, output_summary


def load_recommendations(path: Path) -> dict[str, list[str]]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    return {str(key): list(value) for key, value in payload.items()}


def print_recommendations(
    user_input: str, recommendations: dict[str, list[str]]
) -> bool:
    normalized_input = normalize_title(user_input)
    if normalized_input == "exit":
        return False

    if normalized_input not in recommendations:
        print(f"We don't have recommendations for {user_input}")
        return True

    print(f"Recommendations for {user_input}:")
    for index, title in enumerate(recommendations[normalized_input][:10], start=1):
        print(f"{index}. {title}")
    return True


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Content-based digital music recommender"
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to meta_Digital_Music.json.gz",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for Exercise 2 outputs",
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Build and save recommendations without entering the prompt loop",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Optional single title lookup without entering the prompt loop",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    if not args.data_path.exists():
        raise FileNotFoundError(
            f"Could not find dataset at {args.data_path}. Add meta_Digital_Music.json.gz first."
        )

    recommendations_path = args.output_dir / "song_recommendations.json"

    if args.build_only or not recommendations_path.exists():
        recommendations, summary = build_and_save_recommendations(
            args.data_path, args.output_dir
        )
        print(f"Prepared titles: {summary['stored_recommendation_titles']}")
        if args.build_only and args.title is None:
            return
    else:
        recommendations = load_recommendations(recommendations_path)

    if args.title is not None:
        print_recommendations(args.title, recommendations)
        return

    while True:
        user_input = input("\nEnter a song title (or 'exit' to quit): ")
        if not print_recommendations(user_input, recommendations):
            break


if __name__ == "__main__":
    main()
