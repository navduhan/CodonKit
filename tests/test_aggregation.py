"""Tests for per-isolate CDS pooling and focus-gene selection."""

import json

from codonkit import CDSAggregator, CodonAnalyzer, SequenceRecord
from codonkit.cli import main


def _records() -> list[SequenceRecord]:
    return [
        SequenceRecord(
            "iso1_N", "ATGTTTTAA", metadata={"isolate": "iso1", "gene": "N", "genotype": "A", "host": "Turkey"}
        ),
        SequenceRecord(
            "iso1_F", "ATGCCCTAA", metadata={"isolate": "iso1", "gene": "F", "genotype": "A", "host": "Turkey"}
        ),
        SequenceRecord(
            "iso2_N", "ATGAAATAA", metadata={"isolate": "iso2", "gene": "N", "genotype": "B", "host": "Chicken"}
        ),
        SequenceRecord(
            "iso2_F", "ATGGGGTAA", metadata={"isolate": "iso2", "gene": "F", "genotype": "B", "host": "Chicken"}
        ),
    ]


def test_boundary_aware_isolate_aggregation() -> None:
    outputs = CDSAggregator(CodonAnalyzer()).analyze(_records(), focus_genes=("F",))
    assert [output.isolate_id for output in outputs] == ["iso1", "iso2"]
    first = outputs[0]
    assert first.genome_result.metrics["sense_codons"] == 4
    assert first.genome_result.metrics["coding_length_nt"] == 12
    assert first.genome_result.metadata["cds_count"] == 2
    assert first.genome_result.metadata["analysis_scope"] == "genome_wide_cds"
    assert first.genome_result.metadata["genotype"] == "A"
    assert first.genome_result.metadata["host"] == "Turkey"
    assert "gene" not in first.genome_result.metadata
    assert first.genome_result.dinucleotide_odds["TA"] == 0.0
    assert "TTT-ATG" not in first.genome_result.codon_pair_scores
    assert first.focus_gene_results["F"][0].metadata["gene"] == "F"


def test_cli_aggregation_outputs_all_scopes(tmp_path) -> None:
    table = tmp_path / "cds.csv"
    table.write_text(
        "identifier,sequence,isolate,gene\niso1_N,ATGTTTTAA,iso1,N\niso1_F,ATGCCCTAA,iso1,F\n",
        encoding="utf-8",
    )
    output = tmp_path / "results"
    status = main(
        [
            "analyze",
            str(table),
            "--aggregate-by",
            "isolate",
            "--focus-gene",
            "F",
            "--formats",
            "json,csv",
            "--output",
            str(output),
        ]
    )
    assert status == 0
    assert (output / "genome_wide" / "analysis.json").exists()
    assert (output / "per_gene" / "analysis.json").exists()
    assert (output / "focus_F" / "analysis.json").exists()
    aggregation = json.loads((output / "aggregation.json").read_text(encoding="utf-8"))
    assert aggregation[0]["isolate_id"] == "iso1"


def test_fasta_header_metadata_supports_aggregation(tmp_path) -> None:
    fasta = tmp_path / "cds.fasta"
    fasta.write_text(
        ">iso1_N isolate=iso1 gene=N genotype=A\nATGTTTTAA\n>iso1_F isolate=iso1 gene=F genotype=A\nATGCCCTAA\n",
        encoding="utf-8",
    )
    from codonkit.parsers import SequenceParser

    records = SequenceParser().parse(fasta)
    assert records[0].metadata == {"isolate": "iso1", "gene": "N", "genotype": "A"}
    assert records[1].metadata == {"isolate": "iso1", "gene": "F", "genotype": "A"}


def test_aggregation_preserves_reading_frame_and_shared_metadata() -> None:
    from codonkit.analyzer import AnalysisConfig
    from codonkit.models import ValidationConfig

    analyzer = CodonAnalyzer(AnalysisConfig(validation=ValidationConfig(reading_frame=1, ambiguous_policy="skip")))
    records = [
        SequenceRecord(
            "iso1_N",
            "GATGTTTTAA",
            metadata={"isolate": "iso1", "gene": "N", "genotype": "VII"},
        ),
        SequenceRecord(
            "iso1_F",
            "CATGNNNCCCTAA",
            metadata={"isolate": "iso1", "gene": "F", "genotype": "VII"},
        ),
    ]
    outputs = CDSAggregator(analyzer).analyze(records, focus_genes=("F",))
    assert len(outputs) == 1
    genome = outputs[0].genome_result
    assert genome.validation.is_valid
    assert genome.metrics["sense_codons"] == 4
    assert genome.metadata["genotype"] == "VII"
    assert genome.metadata["cds_count"] == 2
