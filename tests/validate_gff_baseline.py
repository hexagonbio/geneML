"""Compare a geneML GFF3 file with the checked-in smoke-test baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCORE_TOLERANCE = 0.01
MEAN_SCORE_HEADER = "##geneml-mean-gene-score "


def read_gff(path: Path) -> tuple[list[str], float | None, dict[tuple[str, ...], float | None]]:
    headers = []
    mean_score = None
    features = {}
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line:
            continue
        if line.startswith("#"):
            if line.startswith(MEAN_SCORE_HEADER):
                if mean_score is not None:
                    raise ValueError(f"{path}:{line_number}: duplicate mean gene score header")
                mean_score = float(line.removeprefix(MEAN_SCORE_HEADER))
            else:
                headers.append(line)
            continue

        columns = line.split("\t")
        if len(columns) != 9:
            raise ValueError(f"{path}:{line_number}: expected 9 GFF3 columns")
        key = tuple(columns[:5] + columns[6:])
        score = None if columns[5] == "." else float(columns[5])
        if key in features:
            raise ValueError(f"{path}:{line_number}: duplicate GFF3 feature row")
        features[key] = score
    if not features:
        raise ValueError(f"{path}: no GFF3 features found")
    return headers, mean_score, features


def validate(actual_path: Path, baseline_path: Path) -> None:
    actual_headers, actual_mean_score, actual_features = read_gff(actual_path)
    baseline_headers, baseline_mean_score, baseline_features = read_gff(baseline_path)
    if actual_headers != baseline_headers:
        raise ValueError("GFF headers differ from the checked-in geneML baseline")
    if actual_mean_score is None or baseline_mean_score is None:
        raise ValueError("both GFF files must contain a mean gene score header")
    if abs(actual_mean_score - baseline_mean_score) > SCORE_TOLERANCE:
        raise ValueError(
            f"mean gene score changed from {baseline_mean_score:.3f} to {actual_mean_score:.3f}; "
            f"maximum allowed difference is {SCORE_TOLERANCE:.3f}"
        )

    missing = baseline_features.keys() - actual_features.keys()
    unexpected = actual_features.keys() - baseline_features.keys()
    if missing or unexpected:
        example = next(iter(missing or unexpected))
        raise ValueError(
            f"GFF features differ from baseline: {len(missing)} missing, {len(unexpected)} unexpected; "
            f"example feature key: {example}"
        )

    max_score_difference = abs(actual_mean_score - baseline_mean_score)
    for feature, baseline_score in baseline_features.items():
        actual_score = actual_features[feature]
        if actual_score is None or baseline_score is None:
            if actual_score != baseline_score:
                raise ValueError(f"score presence changed for feature {feature}")
            continue
        difference = abs(actual_score - baseline_score)
        max_score_difference = max(max_score_difference, difference)
        if difference > SCORE_TOLERANCE:
            raise ValueError(
                f"score changed from {baseline_score:.3f} to {actual_score:.3f} for feature {feature}; "
                f"maximum allowed difference is {SCORE_TOLERANCE:.3f}"
            )

    print(
        f"GFF baseline passed: {len(actual_features)} features match exactly; "
        f"maximum score difference {max_score_difference:.3f} "
        f"(tolerance {SCORE_TOLERANCE:.3f})."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual_gff", type=Path)
    parser.add_argument("baseline_gff", type=Path)
    arguments = parser.parse_args()
    try:
        validate(arguments.actual_gff, arguments.baseline_gff)
    except (OSError, ValueError) as error:
        print(f"GFF baseline validation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
