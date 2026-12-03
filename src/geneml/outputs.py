"""Functions for writing geneML outputs in GFF3, FASTA, and SEG formats."""

import logging
import os

import numba
import numpy as np
from Bio.Seq import reverse_complement, translate
from numba import njit, objmode, typed, types

from geneml.model_loader import (
    MODEL_CDS_END,
    MODEL_CDS_START,
    MODEL_EXON_END,
    MODEL_EXON_START,
    MODEL_IS_EXON,
    MODEL_IS_INTRON,
)
from geneml.types import Gene

logger = logging.getLogger("geneml")


def build_gff_coords(contig_id: str, gene: Gene, source: str, offset: int = 0) -> list[tuple]:
    """Build GFF rows for one gene and all associated transcript features.

    Args:
        contig_id: Contig identifier.
        gene: Gene object containing transcripts and exon structures.
        source: Value for the GFF source column.
        offset: Coordinate offset applied to all generated features.

    Returns:
        List of tuples representing GFF columns.
    """
    gff_rows = []
    gene_id = gene.gene_id
    strand = '+' if gene.strand == 1 else '-'

    def get_start_coordinate(start_value, offset=offset):
        """Convert zero-based start to one-based inclusive GFF coordinate."""
        return offset + start_value + 1     # GFF is 1-based
    def get_end_coordinate(end_value, offset=offset):
        """Convert zero-based exclusive end to one-based inclusive GFF coordinate."""
        return offset + end_value

    # seqname, source, feature, start, end, score, strand, frame, attributes
    # gene record
    gff_rows.append((
        contig_id,
        source,
        "gene",
        get_start_coordinate(gene.start),
        get_end_coordinate(gene.end),
        f"{gene.score:.3f}",
        strand,
        ".",
        f"ID={gene_id}",
    ))

    for transcript in gene.transcripts:
        transcript_id = transcript.transcript_id
        # mRNA record
        gff_rows.append((
            contig_id,
            source,
            "mRNA",
            get_start_coordinate(transcript.start),
            get_end_coordinate(transcript.end),
            f"{transcript.score:.3f}",
            strand,
            ".",
            (f"ID={transcript_id};Parent={gene_id};"
             f"TranscriptVariant={transcript.transcript_variant.name}"),
        ))

        # exon records
        for i, exon in enumerate(transcript.exons):
            exon_start = get_start_coordinate(exon.start)
            exon_end = get_end_coordinate(exon.end)
            gff_rows.append((
                contig_id,
                source,
                "exon",
                exon_start,
                exon_end,
                f"{exon.score:.3f}",
                strand,
                ".",
                f"ID={transcript_id}_exon{i+1};Parent={transcript_id}",
            ))
            gff_rows.append((
                contig_id,
                source,
                "CDS",
                exon_start,
                exon_end,
                f"{exon.score:.3f}",
                strand,
                str(exon.phase),
                f"ID={transcript_id}_CDS{i+1};Parent={transcript_id}",
            ))

    return gff_rows


def write_gff_file(contigs: dict[str, str], results: dict[str, list[Gene]], outpath: str,
                   gene_score_threshold: float, mean_gene_score: float | None = None) -> None:
    """Write predicted genes and transcripts to a GFF3 file.

    Args:
        contigs: Mapping from contig IDs to sequences.
        results: Mapping from contig IDs to predicted genes.
        outpath: Output file path.
        gene_score_threshold: Threshold used for filtering gene calls.
        mean_gene_score: Mean score across all genes, if available.

    Returns:
        None.
    """
    gff_version = "3.1.26"
    gff_header = ' '.join(['##gff-version', gff_version])
    all_gff_rows = [(gff_header,)]
    all_gff_rows.append((f'##geneml-gene-score-threshold {gene_score_threshold:.2f}',))
    if mean_gene_score is not None:
        all_gff_rows.append((f'##geneml-mean-gene-score {mean_gene_score:.3f}',))

    last_contig_id = None
    for contig_id, genes in results.items():
        if contig_id != last_contig_id:
            last_contig_id = contig_id
            seq = contigs[contig_id]
            region_header = ' '.join(['##sequence-region', contig_id, '1', str(len(seq))])
            all_gff_rows.append((region_header,))
        for gene in genes:
            all_gff_rows.extend(build_gff_coords(contig_id, gene, source='geneML'))

    if dirname := os.path.dirname(outpath):
        os.makedirs(dirname, exist_ok=True)
    with open(outpath, 'w', encoding='utf-8') as f:
        for gff_row in all_gff_rows:
            formatted_gff_row = '\t'.join(map(str, gff_row))
            f.write(f'{formatted_gff_row}\n')


def build_cds_sequences(contigs: dict[str, str], results: dict[str, list[Gene]]
                        ) -> dict[str, str]:
    """Construct CDS nucleotide sequences for all predicted transcripts.

    Args:
        contigs: Mapping from contig IDs to sequences.
        results: Mapping from contig IDs to predicted genes.

    Returns:
        Mapping from transcript IDs to CDS sequences.
    """
    cdses_by_transcript = {}
    for contig_id, genes in results.items():
        if not genes:
            continue
        seq = contigs[contig_id]
        for gene in genes:
            for transcript in gene.transcripts:
                cds_seq = ''
                # For reverse strand, exons are in genomic order
                # but we need them in transcription order
                exons = transcript.exons if gene.strand == 1 else transcript.exons[::-1]

                for exon in exons:
                    exon_seq = seq[exon.start:exon.end]
                    cds_seq += exon_seq

                if gene.strand == -1:
                    cds_seq = reverse_complement(cds_seq)

                cdses_by_transcript[transcript.transcript_id] = cds_seq
    return cdses_by_transcript


def write_fasta(cdses_by_transcript: dict[str, str], path: str, sequence_type: str) -> None:
    """Write CDS or translated protein sequences in FASTA format.

    Args:
        cdses_by_transcript: Mapping from transcript IDs to CDS sequences.
        path: Output FASTA path.
        sequence_type: Either 'cds' or 'protein'.

    Returns:
        None.
    """
    if sequence_type == 'cds':
        to_write = cdses_by_transcript
    elif sequence_type == 'protein':
        to_write = {id: translate(seq, cds=True) for id, seq in cdses_by_transcript.items()}
    else:
        raise ValueError(f"Invalid sequence type: {sequence_type}")

    with open(path, 'w', encoding='utf-8') as s:
        for gene_id, seq in to_write.items():
            s.write(f'>{gene_id}\n{seq}\n')


@njit
def build_prediction_scores_seg(contig_id: str, preds: np.ndarray, rc_preds: np.ndarray) -> str:
    """Build SEG-format score tracks from forward and reverse strand predictions.

    Args:
        contig_id: Contig identifier.
        preds: Forward-strand model scores.
        rc_preds: Reverse-strand model scores.

    Returns:
        SEG-formatted text with score intervals.
    """
    num_bases: int = preds.shape[1]
    assert preds.shape == rc_preds.shape, f'preds shape {preds.shape} != rc_preds shape {rc_preds.shape}'
    lines = typed.List.empty_list(types.unicode_type)

    name_to_types = {
        'is_exon/is_intron': (MODEL_IS_EXON, MODEL_IS_INTRON),
        'intron starts/ends': (MODEL_EXON_END, MODEL_EXON_START),
        'cds ends': (MODEL_CDS_START, MODEL_CDS_END),
    }
    score_thresholds = {
        'is_exon/is_intron': 0.2,
        'intron starts/ends': 0.01,
        'cds ends': 0.01,
    }
    strands = ['+', '-']
    ps = [preds, rc_preds[:,::-1]]
    for j in range(2):
        strand = strands[j]
        p = ps[j]
        for name, (typ1, typ2) in name_to_types.items():
            score_threshold = score_thresholds[name]
            last_score = -100
            last_i = -1
            for i in range(num_bases):
                score1 = p[typ1, i]
                score2 = p[typ2, i]
                score = round(numba.float64(score1 if score1 > score2 else -score2), 2)
                if abs(score) < score_threshold:
                    score = 0
                if score != last_score:
                    if last_i >= 0:
                        with objmode(row="unicode_type"):
                            cols = (name + strand, contig_id, last_i, i, last_score)
                            row = '\t'.join(map(str, cols))
                        lines.append(row)
                    last_score = score
                    last_i = i
            if last_i >= 0:
                with objmode(row="unicode_type"):
                    cols = (name + strand, contig_id, last_i, num_bases, last_score)
                    row = '\t'.join(map(str, cols))
                lines.append(row)

    return '\n'.join(lines)


def write_seg_file(segs_list, params) -> None:
    """Write SEG-format score tracks to a file.

    Args:
        segs_list: List of SEG-format score strings.
        params: Runtime parameters.

    Returns:
        None.
    """
    logger.info('Writing raw scores to %s', params.basepath+'.seg')
    with open(params.basepath+'.seg', 'w', encoding='utf-8') as f:
        f.write('#track graphType=heatmap maxHeightPixels=20:20:20 color=0,0,255 altColor=255,0,0\n')
        for segs in segs_list:
            f.write(f'{segs}\n')
