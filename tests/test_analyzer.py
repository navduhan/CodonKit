"""Integration tests for the high-level analysis API."""

import pytest

from codonkit import CodonAnalyzer, SequenceRecord
from codonkit.analyzer import AnalysisConfig
from codonkit.exceptions import AnalysisError
from codonkit.genetic_code import GeneticCode
from codonkit.models import ValidationConfig
from codonkit.references import ReferenceManager, ReferenceProfile


def test_complete_analysis_with_reference() -> None:
    analyzer = CodonAnalyzer(reference=ReferenceManager().get("uniform_standard"))
    result = analyzer.analyze(SequenceRecord("gene", "ATGGCTGCCGACTAA"))
    assert result.validation.is_valid
    assert result.metrics["cai"] == 1.0
    assert result.metrics["sense_codons"] == 4
    assert len(result.codon_counts) == 61
    assert result.metadata["software_version"] == "1.0.0"
    assert len(result.metadata["input_sha256"]) == 64


def test_multi_host_results() -> None:
    profile = ReferenceManager().get("uniform_standard")
    analyzer = CodonAnalyzer(hosts={"test_host": profile})
    result = analyzer.analyze(SequenceRecord("gene", "ATGGCTGCCGACTAA"))
    assert "test_host" in result.host_comparisons


def test_gap_safe_dinucleotides_and_codon_pairs_when_skipping_ambiguous() -> None:
    config = AnalysisConfig(validation=ValidationConfig(ambiguous_policy="skip"))
    analyzer = CodonAnalyzer(config)
    # ATG (ends with G) + NNN (skipped) + GCT (starts with G) + TAA
    # Neither ATG nor GCT contains "GG"; bridging the gap would falsely invent "GG" and "ATG-GCT".
    result = analyzer.analyze(SequenceRecord("gapped", "ATGNNNGCTTAA"))
    assert result.validation.is_valid
    assert result.metrics["sense_codons"] == 2
    assert result.metrics["coding_length_nt"] == 6
    assert "GG" not in result.dinucleotide_frequencies
    assert result.dinucleotide_odds["GG"] == 0.0
    assert result.codon_pair_scores == {}
    assert result.metrics["codon_pair_bias"] == 0.0


def test_analyze_cds_collection_with_reading_frame_and_ambiguous_skip() -> None:
    config = AnalysisConfig(validation=ValidationConfig(reading_frame=1, ambiguous_policy="skip"))
    analyzer = CodonAnalyzer(config, reference=ReferenceManager().get("uniform_standard"))
    records = [
        SequenceRecord("cds1", "AATGGCTTAA"),  # frame 1 -> ATGGCTTAA -> [["ATG", "GCT"]]
        SequenceRecord("cds2", "CATGNNNGCCTAA"),  # frame 1 -> ATGNNNGCCTAA -> [["ATG"], ["GCC"]]
    ]
    result = analyzer.analyze_cds_collection("iso1", records, metadata={"isolate": "iso1"})
    assert result.validation.is_valid
    assert result.metrics["sense_codons"] == 4
    assert result.metrics["coding_length_nt"] == 12
    assert result.metrics["length_nt"] == 23
    assert result.metrics["cai"] == pytest.approx(1.0)
    assert result.sliding_windows == {}
    assert "GCT-ATG" not in result.codon_pair_scores
    assert "ATG-GCC" not in result.codon_pair_scores
    assert "ATG-GCT" in result.codon_pair_scores
    assert result.metadata["analysis_scope"] == "genome_wide_cds"
    assert result.metadata["cds_count"] == 2
    assert result.metadata["member_identifiers"] == ["cds1", "cds2"]
    assert set(result.metadata["member_sha256"]) == {"cds1", "cds2"}
    assert result.metadata["boundary_policy"] == "reading frames reset and terminal stops removed per CDS"


def test_lenient_batch_mode_handles_empty_all_n_and_stop_sequences() -> None:
    config = AnalysisConfig(
        validation=ValidationConfig(ambiguous_policy="skip"),
        simulate_cai=10,
        strict=False,
    )
    analyzer = CodonAnalyzer(config, reference=ReferenceManager().get("uniform_standard"))
    records = [
        SequenceRecord("empty_seq", ""),
        SequenceRecord("all_n", "NNNNNN"),
        SequenceRecord("stops_only", "TAATAG"),
        SequenceRecord("internal_stop", "ATGTAAGCTTAA"),
        SequenceRecord("valid_seq", "ATGGCTGCCGACTAA"),
    ]
    results = analyzer.analyze_many(records)
    assert [res.identifier for res in results] == ["empty_seq", "all_n", "stops_only", "internal_stop", "valid_seq"]

    for zero_codon_res in results[:3]:
        assert not zero_codon_res.validation.is_valid
        assert zero_codon_res.metrics["sense_codons"] == 0
        assert zero_codon_res.metrics["coding_length_nt"] == 0
        assert zero_codon_res.metrics["enc"] is None
        assert zero_codon_res.metrics["cai"] is None
        assert zero_codon_res.metrics["rcdi"] is None
        assert zero_codon_res.metrics["simulated_cai"] is None
        assert all(val is None for val in zero_codon_res.dinucleotide_odds.values())
        assert all(val == "undefined" for val in zero_codon_res.dinucleotide_bias.values())
        assert sum(zero_codon_res.codon_counts.values()) == 0

    # Pure ambiguous sequence with allow_partial=True + skip has no validator error initially,
    # so lenient analyzer must attach no_sense_codons error to mark it invalid.
    partial_lenient = CodonAnalyzer(
        AnalysisConfig(
            validation=ValidationConfig(allow_partial=True, ambiguous_policy="skip"),
            strict=False,
        )
    )
    all_n_res = partial_lenient.analyze(SequenceRecord("only_n", "NNNNNN"))
    assert not all_n_res.validation.is_valid
    assert any(issue.code == "no_sense_codons" for issue in all_n_res.validation.errors)

    # Internal-stop sequence in lenient mode reports validation error while still analyzing separated segments
    internal_res = results[3]
    assert not internal_res.validation.is_valid
    assert internal_res.metrics["sense_codons"] == 2
    assert "ATG-GCT" not in internal_res.codon_pair_scores

    assert results[4].validation.is_valid
    assert results[4].metrics["sense_codons"] == 4


def test_strict_mode_raises_when_no_sense_codons_remain() -> None:
    analyzer = CodonAnalyzer(
        AnalysisConfig(
            validation=ValidationConfig(require_start=False, ambiguous_policy="skip"),
            strict=True,
        )
    )
    with pytest.raises(AnalysisError, match="no analyzable sense codons"):
        analyzer.analyze(SequenceRecord("no_sense", "NNNTAA"))


def test_analyzer_supports_vertebrate_mitochondrial_code() -> None:
    code2 = GeneticCode.from_ncbi(2)
    counts = {codon: 1.0 for codon, aa in code2.forward_table.items() if aa != "*"}
    ref = ReferenceProfile(name="mito_uniform", counts=counts, genetic_code=2)
    analyzer = CodonAnalyzer(
        AnalysisConfig(validation=ValidationConfig(genetic_code=2)),
        reference=ref,
    )
    # TGA encodes Trp (2-fold) and ATA/ATG encode Met (2-fold) in table 2; AGA is a terminal stop.
    # Synonymous ratios vs uniform: ATG (0.5/0.5=1), TGA (1.0/0.5=2), GCT (1.0/0.25=4), ATA (0.5/0.5=1) -> mean 2.0
    result = analyzer.analyze(SequenceRecord("mt_gene", "ATGTGAGCTATAAGA"))
    assert result.validation.is_valid
    assert result.metrics["sense_codons"] == 4
    assert len(result.codon_counts) == 60
    assert 20.0 <= result.metrics["enc"] <= 60.0
    assert result.metrics["cai"] == pytest.approx(1.0)
    assert result.metrics["rcdi"] == pytest.approx(2.0)


def test_new_intrinsic_metrics_positional_odds_and_parallel_analyze_many(monkeypatch) -> None:
    # Verify 6-arg positional compatibility on AnalysisConfig plus 7th threads field
    pos_cfg = AnalysisConfig(ValidationConfig(), 30, 1, 0, 1, True)
    assert pos_cfg.threads == 1
    par_cfg = AnalysisConfig(ValidationConfig(), 30, 1, 0, 1, True, 2)
    assert par_cfg.threads == 2

    ref = ReferenceManager().get("uniform_standard")
    seq_analyzer = CodonAnalyzer(pos_cfg, reference=ref)
    par_analyzer = CodonAnalyzer(par_cfg, reference=ref)

    records = [
        SequenceRecord("g1", "ATGGCTGCCGACTAA"),
        SequenceRecord("g2", "ATGTTTAAATGGTAG"),
        SequenceRecord("g3", "ATGATTATCCTGTGA"),
        SequenceRecord("g4", "ATGCCCCCGGGCTAA"),
        SequenceRecord("g5", "ATGTACTGGTCTTAA"),
    ]
    serial_results = seq_analyzer.analyze_many(records)
    parallel_results = par_analyzer.analyze_many(records)

    assert [r.identifier for r in parallel_results] == [r.identifier for r in serial_results]
    for s_res, p_res in zip(serial_results, parallel_results, strict=True):
        for key in ("enc", "enc_novembre", "enc_sun", "delta_enc", "gravy", "aromaticity", "cai"):
            assert key in p_res.metrics
            assert p_res.metrics[key] == pytest.approx(s_res.metrics[key])
        assert set(p_res.positional_dinucleotide_odds) == {"overall", "pos12", "pos23", "pos31"}
        assert p_res.positional_dinucleotide_odds == s_res.positional_dinucleotide_odds
        assert p_res.codon_counts == s_res.codon_counts

    # Test clean fallback to ThreadPoolExecutor when ProcessPoolExecutor is blocked in sandbox
    import codonkit.analyzer as analyzer_mod

    class BlockedProcessPool:
        def __init__(self, *args, **kwargs):
            raise PermissionError("POSIX semaphore creation blocked in sandbox")

    monkeypatch.setattr(analyzer_mod, "ProcessPoolExecutor", BlockedProcessPool)
    fallback_results = seq_analyzer.analyze_many(records, threads=2)
    assert [r.identifier for r in fallback_results] == [r.identifier for r in serial_results]
    assert [r.metrics["enc_sun"] for r in fallback_results] == [r.metrics["enc_sun"] for r in serial_results]

    # Lenient empty result also populates None keys and positional_dinucleotide_odds
    lenient = CodonAnalyzer(AnalysisConfig(strict=False))
    empty_res = lenient.analyze(SequenceRecord("empty", ""))
    for key in ("enc_novembre", "enc_sun", "delta_enc", "gravy", "aromaticity"):
        assert empty_res.metrics[key] is None
    assert set(empty_res.positional_dinucleotide_odds) == {"overall", "pos12", "pos23", "pos31"}
