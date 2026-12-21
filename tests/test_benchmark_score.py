"""The benchmark report's length, removal and source-position figures."""

import importlib.util
from pathlib import Path

SCORE = Path(__file__).resolve().parents[1] / "experiments" / "benchmark" / "score.py"


def _score_module():
    spec = importlib.util.spec_from_file_location("benchmark_score", SCORE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_row_gives_length_ratio_and_removed_share() -> None:
    score = _score_module()
    run = {"target_words": 920, "published_words": 460}
    audit = {
        "publication": {
            "preservation": {"draft_words": 900, "removed_words": 300, "published_words": 460}
        }
    }

    assert score.length_and_removal(run, audit) == {
        "length_ratio": 0.5,
        "draft_words": 900,
        "removed_words": 300,
        "removed_share": 0.333,
        "rewritten_sentences": 0,
    }


def test_report_row_does_not_count_a_published_rewrite_as_removed() -> None:
    score = _score_module()
    run = {"target_words": 1000, "published_words": 1000}
    audit = {
        "publication": {
            "preservation": {
                "draft_words": 1002,
                "published_words": 1000,
                "removed_words": 0,
                "rewritten_sentences": 1,
            }
        }
    }

    assert score.length_and_removal(run, audit) == {
        "length_ratio": 1.0,
        "draft_words": 1002,
        "removed_words": 0,
        "removed_share": 0.0,
        "rewritten_sentences": 1,
    }


def test_report_row_without_a_preservation_record_gives_only_the_length_ratio() -> None:
    score = _score_module()

    assert score.length_and_removal({"target_words": 400, "published_words": 500}, None) == {
        "length_ratio": 1.25
    }
    assert score.length_and_removal(
        {"target_words": 400, "published_words": 500}, {"publication": {"kind": "editorial"}}
    ) == {"length_ratio": 1.25}


def test_report_row_for_a_failed_run_has_no_length_ratio() -> None:
    score = _score_module()

    assert score.length_and_removal({"target_words": 400, "exit_code": 1}, None) == {}


def test_source_third_places_a_key_point_by_its_first_located_quote() -> None:
    score = _score_module()
    source = "alpha " * 30 + "the middle claim\nwraps a line " + "omega " * 30 + "the closing claim."

    assert score.source_third(source, ["alpha alpha"]) == "start"
    assert score.source_third(source, ["the middle claim wraps a line"]) == "middle"
    assert score.source_third(source, ["not in the source", "the closing claim."]) == "end"
    assert score.source_third(source, ["not in the source"]) is None


def test_source_third_gives_no_position_for_a_blank_quote_or_an_empty_source() -> None:
    score = _score_module()
    source = "alpha " * 30 + "the closing claim."

    assert score.source_third(source, [""]) is None
    assert score.source_third(source, ["  \n "]) is None
    assert score.source_third("", [""]) is None
    assert score.source_third(source, ["", "the closing claim."]) == "end"


def test_coverage_by_third_weights_tiers_and_counts_unplaced_points() -> None:
    score = _score_module()
    scored = [
        ("start", "must", "full"),
        ("start", "should", "absent"),
        ("middle", "should", "partial"),
        (None, "must", "full"),
    ]

    assert score.coverage_by_third(scored) == {
        "start": 0.667,
        "start_points": 2,
        "middle": 0.5,
        "middle_points": 1,
        "end": None,
        "end_points": 0,
        "unplaced_points": 1,
    }
