"""Compare benchmark scores against a checked-in baseline.

Kept free of model, Chroma and LangChain imports so the threshold logic can be
unit-tested without loading anything heavy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

Results = dict[str, dict[str, float]]


def load_baseline(path: Path) -> dict[str, Any]:
    """Load and minimally validate a baseline file."""

    with path.open("r", encoding="utf-8") as file:
        baseline = json.load(file)

    tolerance = baseline.get("tolerance")

    if not isinstance(tolerance, int | float) or tolerance < 0:
        raise ValueError("Baseline 'tolerance' must be a non-negative number")

    if not isinstance(baseline.get("chunkers"), dict) or not baseline["chunkers"]:
        raise ValueError("Baseline 'chunkers' must be a non-empty object")

    return baseline


def check_against_baseline(
    results: Results,
    baseline: dict[str, Any],
) -> list[str]:
    """Return one message per metric that fell below its baseline.

    A metric fails when ``score < baseline - tolerance``. Improvements never
    fail. A chunker or metric that has a baseline but no measured score fails
    too, so a renamed metric cannot silently disable the gate.
    """

    tolerance = float(baseline["tolerance"])
    failures: list[str] = []

    for chunker, expected_metrics in baseline["chunkers"].items():
        if chunker not in results:
            continue

        measured = results[chunker]

        for metric, expected in expected_metrics.items():
            if metric not in measured:
                failures.append(f"{chunker}/{metric}: missing from results")
                continue

            floor = float(expected) - tolerance

            if measured[metric] < floor:
                failures.append(
                    f"{chunker}/{metric}: {measured[metric]:.4f} < "
                    f"{floor:.4f} (baseline {float(expected):.4f} "
                    f"- tolerance {tolerance:.4f})"
                )

    unchecked = sorted(set(results) - set(baseline["chunkers"]))

    for chunker in unchecked:
        failures.append(f"{chunker}: no baseline recorded for this chunker")

    return failures


def write_results_json(
    path: Path,
    results: Results,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write scores in the same shape the baseline file uses."""

    payload = {
        **(metadata or {}),
        "chunkers": {
            chunker: {name: round(value, 6) for name, value in metrics.items()}
            for chunker, metrics in results.items()
        },
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
