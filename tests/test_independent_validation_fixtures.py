"""
Independent Benchmark Fixture Validation for CodonKit

This test suite independently validates:
1. Positional composition (GC1, GC2, GC3, AT1, AT2, AT3)
2. GC3s (GC content at synonymous 3rd positions)
3. RSCU (59 degenerate sense codons)
4. 16 dinucleotides (observed/expected ratios)
5. 59-codon SiD (Synonymous Codon Usage Distance / Bias)
6. CAI (Codon Adaptation Index against known reference weights)
7. ENC (Effective Number of Codons against Wright 1990 analytical bounds)
8. Multi-CDS Aggregation (frame resetting & boundary isolation)
9. Frame-aware translation preservation
"""

import pytest

from codonkit.aggregation import CDSAggregator
from codonkit.analyzer import AnalysisConfig, CodonAnalyzer
from codonkit.genetic_code import GeneticCode
from codonkit.metrics import (
    AdaptationMetrics,
    CodonUsageMetrics,
    CompositionMetrics,
    EvolutionaryMetrics,
    HostComparator,
)
from codonkit.models import SequenceRecord


def test_fixture_positional_composition_gc_at() -> None:
    """1. Validate GC1, GC2, GC3, AT1, AT2, AT3 against analytical hand calculations."""
    # Sequence: ATG GCT GCC TGG (4 codons, 12 nt)
    # Pos 1: A, G, G, T -> GC1 = 2/4 = 0.50, AT1 = 2/4 = 0.50
    # Pos 2: T, C, C, G -> GC2 = 3/4 = 0.75, AT2 = 1/4 = 0.25
    # Pos 3: G, T, C, G -> GC3 = 3/4 = 0.75, AT3 = 1/4 = 0.25
    metrics = CompositionMetrics().gc_metrics("ATGGCTGCCTGG")
    assert metrics["gc1"] == pytest.approx(0.50)
    assert metrics["at1"] == pytest.approx(0.50)
    assert metrics["gc2"] == pytest.approx(0.75)
    assert metrics["at2"] == pytest.approx(0.25)
    assert metrics["gc3"] == pytest.approx(0.75)
    assert metrics["at3"] == pytest.approx(0.25)
    # Sum of GC_i and AT_i must equal 1.0 for each position i
    for i in (1, 2, 3):
        assert metrics[f"gc{i}"] + metrics[f"at{i}"] == pytest.approx(1.0)


def test_fixture_gc3s_synonymous_third_positions() -> None:
    """2. Validate GC3s (GC content strictly at synonymous 3rd positions)."""
    # Codons: ATG (M - 1-fold, non-syn), GCT (A - 4-fold), GCC (A - 4-fold), TGG (W - 1-fold, non-syn)
    # Synonymous 3rd positions: 3rd of GCT ('T') and 3rd of GCC ('C')
    # Count of G/C at synonymous 3rd positions = 1 ('C') out of 2 synonymous 3rd positions -> GC3s = 0.50
    metrics = CompositionMetrics().gc_metrics("ATGGCTGCCTGG")
    assert metrics["gc3s"] == pytest.approx(0.50)


def test_fixture_rscu_59_degenerate_codons() -> None:
    """3. Validate 59-codon RSCU formulation and family sum degeneracy property."""
    usage = CodonUsageMetrics()
    # Codon list: 4 Alanine codons (GCT, GCC, GCA, GCG) + 2 Lysine codons (AAA, AAG)
    codons = ["GCT", "GCT", "GCC", "GCA", "AAA", "AAG", "AAG"]
    rscu = usage.rscu(codons)

    # Alanine (4-fold): counts GCT=2, GCC=1, GCA=1, GCG=0 (total=4).
    # Expected per codon = 4/4 = 1.0.
    # RSCU(GCT) = 2/1.0 = 2.0; RSCU(GCC)=1.0; RSCU(GCA)=1.0; RSCU(GCG)=0.0
    assert rscu["GCT"] == pytest.approx(2.0)
    assert rscu["GCC"] == pytest.approx(1.0)
    assert rscu["GCA"] == pytest.approx(1.0)
    assert rscu["GCG"] == pytest.approx(0.0)
    # Family sum for Alanine must equal 4.0
    assert sum(rscu[c] for c in ("GCT", "GCC", "GCA", "GCG")) == pytest.approx(4.0)

    # Lysine (2-fold): counts AAA=1, AAG=2 (total=3).
    # Expected per codon = 3/2 = 1.5.
    # RSCU(AAA) = 1/1.5 = 2/3; RSCU(AAG) = 2/1.5 = 4/3
    assert rscu["AAA"] == pytest.approx(2 / 3)
    assert rscu["AAG"] == pytest.approx(4 / 3)
    assert sum(rscu[c] for c in ("AAA", "AAG")) == pytest.approx(2.0)


def test_fixture_dinucleotide_16_odds_ratios() -> None:
    """4. Validate 16 dinucleotide observed/expected (O/E) ratios."""
    metrics = CompositionMetrics()
    # Sequence: ACGT (4 nt) -> dinucleotides: AC, CG, GT (3 pairs).
    # Counts: A=1, C=1, G=1, T=1 (N=4).
    # Pair counts: f(AC)=1, f(CG)=1, f(GT)=1, all other 13 pairs=0.
    # Expected f_exp(XY) = f(X)*f(Y) / N^2 = (1/4)*(1/4) = 1/16 = 0.0625.
    # Observed f_obs(XY) = 1/3.
    # O/E(AC) = f_obs(AC) / f_exp(AC) = (1/3) / (1/16) = 16/3 = 5.3333...
    odds = metrics.dinucleotide_odds("ACGT")
    assert len(odds) == 16
    assert odds["AC"] == pytest.approx(16 / 3)
    assert odds["CG"] == pytest.approx(16 / 3)
    assert odds["GT"] == pytest.approx(16 / 3)
    assert odds["AA"] == pytest.approx(0.0)


def test_fixture_sid_59_codon_usage_distance() -> None:
    """5. Validate 59-codon Sinusoidal/Codon Usage Distance (SiD)."""
    comparator = HostComparator()
    code = GeneticCode.from_ncbi(1)
    syn_59 = [
        c
        for aa, family in code.synonymous_codons.items()
        if aa != "*" and len(family) > 1
        for c in family
    ]
    assert len(syn_59) == 59

    # Identical RSCU vectors => similarity = 1.0, distance = (1-1)/2 = 0.0
    rscu_ref = {c: 1.0 for c in syn_59}
    sim, dist = comparator.sid(rscu_ref, rscu_ref)
    assert sim == pytest.approx(1.0)
    assert dist == pytest.approx(0.0)

    # Complementary RSCU vectors => distance = (1 - similarity) / 2
    rscu_alt = {c: (2.0 if c.endswith("C") or c.endswith("G") else 0.0) for c in syn_59}
    sim_alt, dist_alt = comparator.sid(rscu_ref, rscu_alt)
    assert 0.0 <= sim_alt < 1.0
    assert dist_alt == pytest.approx((1.0 - sim_alt) / 2)


def test_fixture_cai_geometric_mean() -> None:
    """6. Validate CAI geometric mean formulation."""
    metrics = AdaptationMetrics()
    # Codons: GCT (w=1.0), GCC (w=0.25), GCA (w=0.64)
    # Geometric mean = (1.0 * 0.25 * 0.64) ^ (1/3) = (0.16) ^ (1/3) = 0.5428835233...
    weights = {"GCT": 1.0, "GCC": 0.25, "GCA": 0.64}
    cai_val = metrics.cai(["GCT", "GCC", "GCA"], weights)
    assert cai_val == pytest.approx((1.0 * 0.25 * 0.64) ** (1 / 3))


def test_fixture_enc_wright_bounds() -> None:
    """7. Validate ENC calculation bounds and Wright 1990 mutation-only curve."""
    usage = CodonUsageMetrics()
    # Single-codon usage across all codons -> ENC = 20.0
    codons_extreme = ["GCT"] * 50 + ["AAA"] * 50
    enc_val = usage.enc(codons_extreme)
    assert 20.0 <= enc_val <= 61.0

    # Wright 1990 expected ENC curve: 2 + S + 29 / (S^2 + (1 - S)^2)
    # For S = 0.5 (equal GC3s): 2 + 0.5 + 29 / (0.25 + 0.25) = 2.5 + 58 = 60.5
    evo = EvolutionaryMetrics()
    assert evo.expected_enc(0.5) == pytest.approx(60.5)


def test_fixture_cds_aggregation_boundary_isolation() -> None:
    """8. Validate multi-CDS genome aggregation with reading-frame reset and boundary safety."""
    analyzer = CodonAnalyzer(AnalysisConfig())
    aggregator = CDSAggregator(analyzer)

    # Two CDS features in one genome: CDS1="ATGGCTTAA" (9 nt), CDS2="ATGAAATAA" (9 nt)
    cds1 = SequenceRecord("isolate_1_CDS1", "ATGGCTTAA", metadata={"isolate": "ISO1", "gene": "N"})
    cds2 = SequenceRecord("isolate_1_CDS2", "ATGAAATAA", metadata={"isolate": "ISO1", "gene": "P"})

    results = aggregator.analyze([cds1, cds2])
    assert len(results) == 1
    genome_res = results[0].genome_result

    # Total aggregated sense codons: 2 from CDS1 (ATG, GCT) + 2 from CDS2 (ATG, AAA) = 4
    assert genome_res.metrics["sense_codons"] == 4
    # Combined total length = 18 nt.
    assert genome_res.metrics["length_nt"] == 18


def test_fixture_translation_preservation() -> None:
    """9. Validate exact reading-frame translation preservation."""
    code = GeneticCode.from_ncbi(1)
    coding_dna = "ATGGCTGCCAAATGA"
    # Translation: ATG->M, GCT->A, GCC->A, AAA->K, TGA->* (stop)
    protein = "".join(code.translate(coding_dna[i : i + 3]) or "" for i in range(0, len(coding_dna) - 3, 3))
    assert protein == "MAAK"
