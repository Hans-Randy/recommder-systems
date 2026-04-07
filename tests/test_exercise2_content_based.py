import json

import pandas as pd

from src.exercise2_content_based import (
    build_combined_text,
    build_recommendation_map,
    build_vectorizer_and_model,
    clean_text,
    prepare_songs_dataframe,
)


def test_clean_text_flattens_lists_and_html() -> None:
    value = ["Rock &amp; Roll", "<b>Live</b>"]
    assert clean_text(value) == "rock roll live"


def test_build_combined_text_uses_selected_columns() -> None:
    row = pd.Series(
        {
            "title": "Blue Sky",
            "description": ["Acoustic", "Ballad"],
            "brand": "Artist Name",
            "main_cat": "Digital Music",
            "rank": "123 in CDs & Vinyl",
        }
    )

    combined = build_combined_text(row)

    assert "blue sky" in combined
    assert "acoustic ballad" in combined
    assert "artist name" in combined


def test_prepare_songs_dataframe_filters_and_deduplicates() -> None:
    df = pd.DataFrame(
        [
            {
                "title": "Song A",
                "description": ["piano"],
                "brand": "Artist",
                "main_cat": "Music",
                "rank": "1",
            },
            {
                "title": "Song A",
                "description": [],
                "brand": "",
                "main_cat": "Music",
                "rank": "",
            },
            {
                "title": "   ",
                "description": ["empty"],
                "brand": "Artist",
                "main_cat": "Music",
                "rank": "2",
            },
        ]
    )

    prepared, summary = prepare_songs_dataframe(df)

    assert prepared["normalized_title"].tolist() == ["song a"]
    assert summary["rows_with_empty_title_removed"] == 1
    assert summary["rows_after_deduplication"] == 1


def test_build_recommendation_map_returns_neighbor_titles() -> None:
    df = pd.DataFrame(
        {
            "title": ["Calm Piano", "Soft Piano", "Heavy Metal"],
            "normalized_title": ["calm piano", "soft piano", "heavy metal"],
            "combined_text": [
                "calm piano instrumental ambient",
                "soft piano instrumental relaxing",
                "heavy metal loud guitar drums",
            ],
        }
    )
    _, matrix, model = build_vectorizer_and_model(df["combined_text"])
    model.fit(matrix)

    recommendations = build_recommendation_map(df, matrix, model)

    assert recommendations["calm piano"][0] == "Soft Piano"
    assert "Calm Piano" not in recommendations["calm piano"]


def test_recommendations_can_be_serialized(tmp_path) -> None:
    payload = {"song a": ["song b", "song c"]}
    path = tmp_path / "song_recommendations.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = json.loads(path.read_text(encoding="utf-8"))

    assert loaded["song a"][0] == "song b"
