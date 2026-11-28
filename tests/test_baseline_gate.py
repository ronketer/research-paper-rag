"""Tests for the benchmark regression gate. No models or Chroma are loaded."""

import json
from pathlib import Path

import pytest
from baseline_gate import (
    check_against_baseline,
    load_baseline,
    write_results_json,
)

BASELINE = {
    "tolerance": 0.01,
    "chunkers": {
        "naive": {
            "source_page_hit_at_k": 0.7,
            "source_page_f1_at_k": 0.3,
        }
    },
}


def test_equal_scores_pass():
    results = {"naive": {"source_page_hit_at_k": 0.7, "source_page_f1_at_k": 0.3}}

    assert check_against_baseline(results, BASELINE) == []


def test_drop_within_tolerance_passes():
    results = {"naive": {"source_page_hit_at_k": 0.7, "source_page_f1_at_k": 0.2901}}

    assert check_against_baseline(results, BASELINE) == []


def test_drop_beyond_tolerance_fails():
    results = {"naive": {"source_page_hit_at_k": 0.7, "source_page_f1_at_k": 0.289}}

    failures = check_against_baseline(results, BASELINE)

    assert len(failures) == 1
    assert "naive/source_page_f1_at_k" in failures[0]


def test_improvement_passes():
    results = {"naive": {"source_page_hit_at_k": 0.9, "source_page_f1_at_k": 0.5}}

    assert check_against_baseline(results, BASELINE) == []


def test_missing_metric_fails():
    results = {"naive": {"source_page_hit_at_k": 0.7}}

    failures = check_against_baseline(results, BASELINE)

    assert failures == ["naive/source_page_f1_at_k: missing from results"]


def test_chunker_without_baseline_fails():
    results = {
        "naive": {"source_page_hit_at_k": 0.7, "source_page_f1_at_k": 0.3},
        "section-aware": {"source_page_hit_at_k": 0.1, "source_page_f1_at_k": 0.1},
    }

    failures = check_against_baseline(results, BASELINE)

    assert failures == ["section-aware: no baseline recorded for this chunker"]


def test_load_baseline_rejects_bad_tolerance(tmp_path: Path):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({**BASELINE, "tolerance": -1}))

    with pytest.raises(ValueError, match="tolerance"):
        load_baseline(path)


def test_json_output_round_trips_through_the_gate(tmp_path: Path):
    path = tmp_path / "out" / "results.json"
    results = {"naive": {"source_page_hit_at_k": 0.7, "source_page_f1_at_k": 0.3}}

    # A run's JSON output plus a tolerance is a valid baseline file.
    write_results_json(path, results, metadata={"tolerance": 0.0})

    written = json.loads(path.read_text())
    assert written["chunkers"] == results
    assert check_against_baseline(results, load_baseline(path)) == []


def test_checked_in_baseline_is_valid():
    baseline = load_baseline(Path(__file__).parents[1] / "eval" / "baseline.json")

    assert "naive" in baseline["chunkers"]
    assert "source_page_f1_at_k" in baseline["chunkers"]["naive"]
