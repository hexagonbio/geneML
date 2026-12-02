"""Check geneML predictions against the curated MiBIG BGC0003094 annotation."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

MIN_GENE_IOU = 0.95
MIN_EXON_IOU = 0.95
MAX_UNANNOTATED_GENES = 2
EXPECTED_ANNOTATED_GENES = 10


@dataclass
class Transcript:
    transcript_id: str
    parent_id: str
    seqid: str
    start: int
    end: int
    strand: str
    variant: str | None = None
    exons: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class Gene:
    gene_id: str
    name: str
    seqid: str
    start: int
    end: int
    strand: str
    transcripts: list[Transcript] = field(default_factory=list)


def parse_attributes(text: str) -> dict[str, str]:
    attributes = {}
    for item in text.split(";"):
        key, separator, value = item.partition("=")
        if separator:
            attributes[key] = value
    return attributes


def read_models(path: Path) -> list[Gene]:
    gene_rows: dict[str, tuple[str, int, int, str, dict[str, str]]] = {}
    transcript_rows: dict[str, Transcript] = {}
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line or line.startswith("#"):
            continue
        columns = line.split("\t")
        if len(columns) != 9:
            raise ValueError(f"{path}:{line_number}: expected 9 GFF3 columns")
        seqid, _, feature_type, start_text, end_text, _, strand, _, attribute_text = columns
        start, end = int(start_text), int(end_text)
        if start < 1 or end < start:
            raise ValueError(f"{path}:{line_number}: invalid feature coordinates {start}-{end}")
        attributes = parse_attributes(attribute_text)
        if feature_type == "gene":
            gene_id = attributes.get("ID")
            if not gene_id or gene_id in gene_rows:
                raise ValueError(f"{path}:{line_number}: gene requires a unique ID")
            gene_rows[gene_id] = (seqid, start, end, strand, attributes)
        elif feature_type == "mRNA":
            transcript_id = attributes.get("ID")
            parent_id = attributes.get("Parent")
            if not transcript_id or not parent_id or transcript_id in transcript_rows:
                raise ValueError(f"{path}:{line_number}: mRNA requires a unique ID and Parent")
            transcript_rows[transcript_id] = Transcript(
                transcript_id=transcript_id,
                parent_id=parent_id,
                seqid=seqid,
                start=start,
                end=end,
                strand=strand,
                variant=attributes.get("TranscriptVariant"),
            )
        elif feature_type == "exon":
            parent_id = attributes.get("Parent")
            if parent_id not in transcript_rows:
                raise ValueError(f"{path}:{line_number}: exon Parent must refer to a preceding mRNA")
            transcript_rows[parent_id].exons.append((start, end))

    genes = {
        gene_id: Gene(
            gene_id=gene_id,
            name=attributes.get("Name", gene_id),
            seqid=seqid,
            start=start,
            end=end,
            strand=strand,
        )
        for gene_id, (seqid, start, end, strand, attributes) in gene_rows.items()
    }
    for transcript in transcript_rows.values():
        if transcript.parent_id not in genes:
            raise ValueError(f"{path}: mRNA {transcript.transcript_id} has missing gene Parent")
        if not transcript.exons:
            raise ValueError(f"{path}: mRNA {transcript.transcript_id} has no exon features")
        genes[transcript.parent_id].transcripts.append(transcript)
    if not genes:
        raise ValueError(f"{path}: no gene features found")
    return sorted(genes.values(), key=lambda gene: (gene.seqid, gene.start, gene.end, gene.strand))


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def interval_iou(left: list[tuple[int, int]], right: list[tuple[int, int]]) -> float:
    left_merged = merge_intervals(left)
    right_merged = merge_intervals(right)
    left_bases = sum(end - start + 1 for start, end in left_merged)
    right_bases = sum(end - start + 1 for start, end in right_merged)
    intersection = 0
    i = j = 0
    while i < len(left_merged) and j < len(right_merged):
        left_start, left_end = left_merged[i]
        right_start, right_end = right_merged[j]
        intersection += max(0, min(left_end, right_end) - max(left_start, right_start) + 1)
        if left_end < right_end:
            i += 1
        else:
            j += 1
    union = left_bases + right_bases - intersection
    return intersection / union if union else 1.0


def gene_iou(reference: Gene, prediction: Gene) -> float:
    return interval_iou([(reference.start, reference.end)], [(prediction.start, prediction.end)])


def primary_transcript(gene: Gene) -> Transcript:
    primary = [transcript for transcript in gene.transcripts if transcript.variant == "PRIMARY"]
    if not primary and len(gene.transcripts) == 1:
        primary = gene.transcripts
    if len(primary) != 1:
        raise ValueError(f"predicted gene {gene.gene_id} must have exactly one primary transcript")
    return primary[0]


def validate(prediction_path: Path, reference_path: Path) -> None:
    predictions = read_models(prediction_path)
    references = read_models(reference_path)
    if len(references) != EXPECTED_ANNOTATED_GENES:
        raise ValueError(
            f"reference GFF has {len(references)} genes; expected {EXPECTED_ANNOTATED_GENES} "
            "for MiBIG BGC0003094.1"
        )

    remaining_predictions = set(range(len(predictions)))
    matches: list[tuple[Gene, Gene, float]] = []
    for reference in references:
        candidates = [
            (gene_iou(reference, predictions[index]), index)
            for index in remaining_predictions
            if predictions[index].seqid == reference.seqid
            and predictions[index].strand == reference.strand
        ]
        if not candidates:
            raise ValueError(f"no same-strand prediction found for annotated gene {reference.name}")
        score, index = max(candidates)
        if score < MIN_GENE_IOU:
            raise ValueError(
                f"annotated gene {reference.name} only matches a predicted gene at span IoU {score:.3f}; "
                f"minimum is {MIN_GENE_IOU:.2f}"
            )
        remaining_predictions.remove(index)
        matches.append((reference, predictions[index], score))

    if len(remaining_predictions) > MAX_UNANNOTATED_GENES:
        extra_genes = [predictions[index].gene_id for index in sorted(remaining_predictions)]
        raise ValueError(
            f"found {len(extra_genes)} predictions without a MiBIG gene match; "
            f"maximum is {MAX_UNANNOTATED_GENES}: {', '.join(extra_genes)}"
        )

    exon_scores = []
    gene_scores = []
    for reference, prediction, span_score in matches:
        reference_transcripts = reference.transcripts
        if len(reference_transcripts) != 1:
            raise ValueError(f"reference gene {reference.name} must have exactly one annotated mRNA")
        predicted = primary_transcript(prediction)
        exon_score = interval_iou(reference_transcripts[0].exons, predicted.exons)
        if exon_score < MIN_EXON_IOU:
            raise ValueError(
                f"annotated gene {reference.name} has primary-transcript exon IoU {exon_score:.3f}; "
                f"minimum is {MIN_EXON_IOU:.2f}"
            )
        gene_scores.append(span_score)
        exon_scores.append(exon_score)
        print(f"{reference.name}: gene IoU {span_score:.3f}, primary exon IoU {exon_score:.3f}")

    print(
        f"MiBIG BGC0003094.1 passed: {len(matches)}/{len(references)} annotated genes matched; "
        f"minimum gene IoU {min(gene_scores):.3f}, minimum primary exon IoU {min(exon_scores):.3f}; "
        f"{len(remaining_predictions)} unmatched prediction(s)."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_gff", type=Path)
    parser.add_argument("reference_gff", type=Path)
    arguments = parser.parse_args()
    try:
        validate(arguments.prediction_gff, arguments.reference_gff)
    except (OSError, ValueError) as error:
        print(f"MiBIG smoke validation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
