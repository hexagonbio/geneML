"""Validate meaningful content in the model inference smoke output."""

import math
import sys
from pathlib import Path

EXPECTED_TRACKS = {
    "is_exon/is_intron+",
    "intron starts/ends+",
    "cds ends+",
    "is_exon/is_intron-",
    "intron starts/ends-",
    "cds ends-",
}


def read_single_fasta(path: Path) -> tuple[str, int]:
    """Return the contig name and sequence length from a single-record FASTA."""
    contig = None
    sequence_length = 0
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if contig is not None:
                raise ValueError(f"Expected one FASTA record in {path}")
            contig = line[1:].split()[0]
        elif line.strip():
            sequence_length += len(line.strip())

    if contig is None or sequence_length == 0:
        raise ValueError(f"No sequence found in {path}")
    return contig, sequence_length


def validate_seg(seg_path: Path, fasta_path: Path) -> None:
    """Check track names, coordinates, and non-flat numerical model scores."""
    contig, sequence_length = read_single_fasta(fasta_path)
    seen_tracks = set()
    nonzero_tracks = set()
    intervals = 0

    with seg_path.open() as seg_file:
        header = seg_file.readline().rstrip("\n")
        if not header.startswith("#track "):
            raise ValueError(f"Missing SEG track header in {seg_path}")

        for line_number, line in enumerate(seg_file, start=2):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 5:
                raise ValueError(f"Expected five tab-separated columns at {seg_path}:{line_number}")

            track, record_contig, start_text, end_text, score_text = fields
            if track not in EXPECTED_TRACKS:
                raise ValueError(f"Unexpected score track {track!r} at {seg_path}:{line_number}")
            if record_contig != contig:
                raise ValueError(f"Unexpected contig {record_contig!r}; expected {contig!r}")

            start, end, score = int(start_text), int(end_text), float(score_text)
            if not (0 <= start < end <= sequence_length):
                raise ValueError(f"Invalid interval [{start}, {end}) for {sequence_length} bp sequence")
            if not math.isfinite(score):
                raise ValueError(f"Non-finite model score at {seg_path}:{line_number}")

            seen_tracks.add(track)
            if score != 0.0:
                nonzero_tracks.add(track)
            intervals += 1

    if intervals == 0:
        raise ValueError(f"No score intervals found in {seg_path}")
    if seen_tracks != EXPECTED_TRACKS:
        missing = sorted(EXPECTED_TRACKS - seen_tracks)
        raise ValueError(f"Missing score tracks: {', '.join(missing)}")
    if nonzero_tracks != EXPECTED_TRACKS:
        missing = sorted(EXPECTED_TRACKS - nonzero_tracks)
        raise ValueError(f"Model produced only zero scores for tracks: {', '.join(missing)}")

    print(f"Validated {intervals} score intervals across {len(seen_tracks)} tracks for {contig}.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: validate_smoke_output.py OUTPUT.seg INPUT.fasta")
    validate_seg(Path(sys.argv[1]), Path(sys.argv[2]))
