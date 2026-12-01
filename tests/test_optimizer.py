"""Tests for reproducible synonymous design and translation preservation."""

import pytest

from codonkit import AnalysisError, CodonAnalyzer, SequenceRecord
from codonkit.genetic_code import GeneticCode
from codonkit.metrics import CodonUsageMetrics
from codonkit.optimizer import CodonOptimizer, OptimizationConfig, five_prime_stem_score
from codonkit.references import ReferenceManager


def _translate(sequence: str) -> str:
    code = GeneticCode.from_ncbi(1)
    return "".join(code.translate(sequence[index : index + 3]) or "?" for index in range(0, len(sequence), 3))


def _biased_reference_counts() -> dict[str, float]:
    code = GeneticCode.from_ncbi(1)
    counts: dict[str, float] = {}
    preferred = {
        "A": "GCC",
        "C": "TGC",
        "D": "GAC",
        "E": "GAG",
        "F": "TTC",
        "G": "GGC",
        "H": "CAC",
        "I": "ATC",
        "K": "AAG",
        "L": "CTG",
        "M": "ATG",
        "N": "AAC",
        "P": "CCC",
        "Q": "CAG",
        "R": "CGC",
        "S": "TCC",
        "T": "ACC",
        "V": "GTG",
        "W": "TGG",
        "Y": "TAC",
    }
    for aa, family in code.synonymous_codons.items():
        if aa == "*":
            continue
        for codon in family:
            counts[codon] = 100.0 if codon == preferred[aa] else 10.0
    return counts


def test_optimizer_preserves_translation_and_stop() -> None:
    reference = ReferenceManager().get("uniform_standard")
    config = OptimizationConfig(candidates=3, iterations=100, seed=7)
    result = CodonOptimizer(reference.counts).optimize("ATGGCTGACTAA", config)
    assert len(result.candidates) == 3
    assert all(_translate(candidate.sequence) == "MAD*" for candidate in result.candidates)


def test_optimizer_is_reproducible() -> None:
    reference = ReferenceManager().get("uniform_standard")
    config = OptimizationConfig(candidates=2, iterations=50, seed=42)
    first = CodonOptimizer(reference.counts).optimize("ATGGCTGACTAA", config)
    second = CodonOptimizer(reference.counts).optimize("ATGGCTGACTAA", config)
    assert [item.sequence for item in first.candidates] == [item.sequence for item in second.candidates]


def test_optimizer_150_codons_reaches_optimal_cai_and_clears_constraints() -> None:
    # 150 sense codons + TAA stop containing EcoRI site ("GAATTC" via GAA+TTC)
    # and poly-A homopolymer > 6 ("AAAAAAAAA" via AAA+AAA+AAA)
    motif_block = "ATGGAATTCAAAAAAAAAGCT"  # M E F K K K A (7 sense codons)
    padding = "GCTGACCTG" * 47 + "GCTGAC"  # 143 sense codons -> total 150 sense codons
    source = motif_block + padding + "TAA"
    assert len(source) == 151 * 3
    assert "GAATTC" in source
    assert "AAAAAAAAA" in source

    counts = _biased_reference_counts()
    config = OptimizationConfig(
        direction="optimize",
        candidates=5,
        iterations=500,
        seed=11,
        remove_restriction_sites=("GAATTC",),
        max_homopolymer=6,
    )
    result = CodonOptimizer(counts).optimize(source, config)
    best = result.candidates[0]
    assert len(result.amino_acid_sequence) == 150
    assert _translate(best.sequence) == _translate(source)
    assert best.cai == pytest.approx(1.0)
    assert best.constraint_violations == []
    assert "GAATTC" not in best.sequence
    assert "AAAAAAA" not in best.sequence

    # Verify optimizer composition diagnostics match CodonAnalyzer (sense coding sequence)
    analyzed = CodonAnalyzer().analyze(SequenceRecord("opt", best.sequence))
    assert best.gc == pytest.approx(analyzed.metrics["gc"])
    assert best.cpg_representation == pytest.approx(analyzed.metrics["cpg_representation"])
    assert best.upa_representation == pytest.approx(analyzed.metrics["upa_representation"])


def test_optimizer_deoptimize_and_match_modes() -> None:
    # Reference where GCC has 75% and GCT has 25% of Alanine usage (GCA=0, GCG=0)
    code = GeneticCode.from_ncbi(1)
    counts = {codon: 10.0 for codon, aa in code.forward_table.items() if aa != "*"}
    counts.update({"GCC": 75.0, "GCT": 25.0, "GCA": 0.0, "GCG": 0.0})

    # 1 + 40 Alanines + stop -> 41 sense codons
    source = "ATG" + "GCC" * 40 + "TAA"
    optimizer = CodonOptimizer(counts)

    deopt = optimizer.optimize(
        source,
        OptimizationConfig(direction="deoptimize", candidates=3, iterations=300, seed=5),
    )
    assert _translate(deopt.candidates[0].sequence) == _translate(source)
    assert deopt.candidates[0].cai < 0.05

    matched = optimizer.optimize(
        source,
        OptimizationConfig(direction="match", candidates=3, iterations=300, seed=5),
    )
    best_match = matched.candidates[0]
    assert _translate(best_match.sequence) == _translate(source)
    # All-GCC over-optimized sequence has CAI = 1.0; matched design should match 75/25 split (RSCU GCC=3.0, GCT=1.0)
    assert best_match.cai < 0.95
    match_codons = [best_match.sequence[i : i + 3] for i in range(0, len(best_match.sequence) - 3, 3)]
    rscu = CodonUsageMetrics(code).rscu(match_codons)
    assert rscu["GCC"] == pytest.approx(3.0)
    assert rscu["GCT"] == pytest.approx(1.0)

    # Confirm _score ranks the matched sequence strictly above the CAI=1.0 all-GCC sequence in match mode
    overopt_codons = ["ATG"] + ["GCC"] * 40
    overopt_score, _, _ = optimizer._score(source, overopt_codons, matched.config)
    assert best_match.score > overopt_score


def test_optimization_config_presets_and_validation() -> None:
    ecoli = OptimizationConfig.from_preset("ecoli_expression")
    assert ecoli.preset == "ecoli_expression"
    assert ecoli.direction == "optimize"
    assert ecoli.target_gc == pytest.approx(0.52)
    assert ecoli.gc_tolerance == pytest.approx(0.10)
    assert ecoli.remove_restriction_sites == ("GAATTC", "GGATCC", "AAGCTT", "CTCGAG", "CATATG")
    assert ecoli.avoid_motifs == ("AGGAGG", "TAAGGAG")
    assert ecoli.max_homopolymer == 6
    assert ecoli.penalize_5prime_structure is True

    mrna = OptimizationConfig.from_preset("mammalian_mrna")
    assert mrna.preset == "mammalian_mrna"
    assert mrna.direction == "optimize"
    assert mrna.target_gc == pytest.approx(0.56)
    assert mrna.gc_tolerance == pytest.approx(0.10)
    assert mrna.avoid_motifs == ("AATAAA", "ATTAAA", "ATTTA")
    assert mrna.max_homopolymer == 5
    assert mrna.target_upa == pytest.approx(0.45)
    assert mrna.penalize_5prime_structure is True

    gg = OptimizationConfig.from_preset("golden_gate")
    assert gg.preset == "golden_gate"
    assert gg.direction == "optimize"
    assert gg.remove_restriction_sites == ("GGTCTC", "GAGACC", "CGTCTC", "GAGACG", "GAAGAC", "GTCTTC")
    assert gg.max_homopolymer == 6
    assert gg.penalize_5prime_structure is False

    viral = OptimizationConfig.from_preset("viral_cpg_deoptimize")
    assert viral.preset == "viral_cpg_deoptimize"
    assert viral.direction == "match"
    assert viral.target_cpg == pytest.approx(0.25)
    assert viral.target_upa == pytest.approx(0.50)
    assert viral.max_homopolymer == 6

    # Explicit overrides take precedence even when overriding back to class defaults
    overridden = OptimizationConfig.from_preset(
        "mammalian_mrna",
        target_gc=0.60,
        max_homopolymer=6,
        penalize_5prime_structure=False,
    )
    assert overridden.preset == "mammalian_mrna"
    assert overridden.target_gc == pytest.approx(0.60)
    assert overridden.max_homopolymer == 6
    assert overridden.penalize_5prime_structure is False

    # Direct constructor preset parameter merges preset defaults cleanly
    direct_gg = OptimizationConfig(preset="golden_gate", candidates=2)
    assert direct_gg.candidates == 2
    assert direct_gg.remove_restriction_sites == ("GGTCTC", "GAGACC", "CGTCTC", "GAGACG", "GAAGAC", "GTCTTC")

    with pytest.raises(ValueError, match="ecoli_expression"):
        OptimizationConfig.from_preset("nonexistent_preset")
    with pytest.raises(ValueError, match="golden_gate"):
        OptimizationConfig(preset="nonexistent_preset")


def test_optimizer_harmonize_preserves_pause_sites_and_requires_donor_counts() -> None:
    code = GeneticCode.from_ncbi(1)
    donor_counts = {codon: 10.0 for codon, aa in code.forward_table.items() if aa != "*"}
    host_counts = {codon: 10.0 for codon, aa in code.forward_table.items() if aa != "*"}

    # AT-rich donor (e.g. Plasmodium-like): TTA/GCT/AAA are dominant; CTG/GCC/AAG are rare pause codons
    donor_counts.update(
        {
            "TTA": 85.0,
            "TTG": 5.0,
            "CTT": 4.0,
            "CTC": 3.0,
            "CTA": 2.0,
            "CTG": 1.0,
            "GCT": 80.0,
            "GCA": 10.0,
            "GCG": 7.0,
            "GCC": 3.0,
            "AAA": 90.0,
            "AAG": 10.0,
            "GAA": 80.0,
            "GAG": 20.0,
            "TTT": 80.0,
            "TTC": 20.0,
        }
    )
    # GC-rich host (e.g. E. coli-like): exact mirror for Leu, Ala, Lys, Glu, Phe
    host_counts.update(
        {
            "CTG": 85.0,
            "CTC": 5.0,
            "CTT": 4.0,
            "TTG": 3.0,
            "CTA": 2.0,
            "TTA": 1.0,
            "GCC": 80.0,
            "GCG": 10.0,
            "GCA": 7.0,
            "GCT": 3.0,
            "AAG": 90.0,
            "AAA": 10.0,
            "GAG": 80.0,
            "GAA": 20.0,
            "TTC": 80.0,
            "TTT": 20.0,
        }
    )

    # Missing donor_counts must raise AnalysisError
    missing_donor_opt = CodonOptimizer(host_counts)
    with pytest.raises(AnalysisError, match="donor_counts"):
        missing_donor_opt.optimize("ATGTTAGCTTAA", OptimizationConfig(direction="harmonize"))

    # Construct donor CDS:
    # Codon 0: ATG (M)
    # Codons 1..4: donor-frequent TTA (L), GCT (A), AAA (K), TTA (L)
    # Codons 5..7 (planted rare-codon pause cluster!): donor-rare CTG (L), GCC (A), AAG (K)
    # Codons 8..11: donor-frequent TTA (L), GCT (A), AAA (K), TTA (L)
    # Codons 12..13: donor-rare GAG (E) + TTT (F) or GAA + TTC creating EcoRI "GAATTC" to test repair!
    donor_codons = [
        "ATG",
        "TTA",
        "GCT",
        "AAA",
        "TTA",
        "CTG",  # rare Leu pause in donor (1%) -> should become TTA in host (1%)
        "GCC",  # rare Ala pause in donor (3%) -> should become GCT in host (3%)
        "AAG",  # rare Lys pause in donor (10%) -> should become AAA in host (10%)
        "TTA",
        "GCT",
        "AAA",
        "TTA",
    ]
    source = "".join(donor_codons) + "TAA"

    optimizer = CodonOptimizer(host_counts, donor_counts=donor_counts)
    harm_result = optimizer.optimize(
        source,
        OptimizationConfig(direction="harmonize", candidates=3, iterations=300, seed=13),
    )
    best_harm = harm_result.candidates[0]
    assert _translate(best_harm.sequence) == _translate(source)

    harm_codons = [best_harm.sequence[i : i + 3] for i in range(0, len(best_harm.sequence) - 3, 3)]
    # Frequent donor positions map to host-frequent codons (CTG, GCC, AAG)
    assert [harm_codons[1], harm_codons[2], harm_codons[3], harm_codons[4]] == ["CTG", "GCC", "AAG", "CTG"]
    assert [harm_codons[8], harm_codons[9], harm_codons[10], harm_codons[11]] == ["CTG", "GCC", "AAG", "CTG"]
    # Rare donor pause positions map to host-rare codons (TTA, GCT, AAA)
    assert [harm_codons[5], harm_codons[6], harm_codons[7]] == ["TTA", "GCT", "AAA"]

    # Standard CAI optimization wipes out the pause cluster by using CTG/GCC/AAG everywhere
    std_opt = optimizer.optimize(
        source,
        OptimizationConfig(direction="optimize", candidates=1, iterations=200, seed=13),
    )
    std_codons = [
        std_opt.candidates[0].sequence[i : i + 3]
        for i in range(0, len(std_opt.candidates[0].sequence) - 3, 3)
    ]
    assert [std_codons[5], std_codons[6], std_codons[7]] == ["CTG", "GCC", "AAG"]
    assert best_harm.cai < std_opt.candidates[0].cai

    # Harmonization also repairs forbidden restriction sites when present:
    # Donor GAG (20%) + TTT (80%) harmonizes initially to host GAA (20%) + TTC (80%) = "GAATTC" (EcoRI)
    ecori_trigger_source = "".join(donor_codons[:8]) + "GAGTTT" + "TAA"
    harm_repaired = optimizer.optimize(
        ecori_trigger_source,
        OptimizationConfig(
            direction="harmonize",
            candidates=2,
            iterations=300,
            seed=19,
            remove_restriction_sites=("GAATTC",),
        ),
    )
    assert _translate(harm_repaired.candidates[0].sequence) == _translate(ecori_trigger_source)
    assert "GAATTC" not in harm_repaired.candidates[0].sequence
    assert harm_repaired.candidates[0].constraint_violations == []

    # Equidistant host frequencies tie-break by matching donor rank order
    tie_donor = dict(donor_counts, AAA=50.0, AAG=50.0)
    tie_host = dict(host_counts, AAA=30.0, AAG=70.0)
    tie_opt = CodonOptimizer(tie_host, donor_counts=tie_donor)
    tie_seed, _ = tie_opt._harmonize_seed(["ATG", "AAA", "AAG"], ["M", "K", "K"])
    assert tie_seed == ["ATG", "AAA", "AAG"]


def test_five_prime_stem_score_and_hairpin_avoidance() -> None:
    # Minimum hairpin loop is 3 unpaired bases (j - i >= 4)
    assert five_prime_stem_score("ATGC") == 0.0
    assert five_prime_stem_score("GGGAAACCC", window_nt=42) == pytest.approx(9.0)  # 3 G-C pairs around 3-nt loop
    assert five_prime_stem_score("GGGAACCC", window_nt=42) == pytest.approx(6.0)  # inner G-C blocked by 2-nt loop
    assert five_prime_stem_score("AAACCCTTT", window_nt=42) == pytest.approx(6.0)  # 3 A-T pairs around 3-nt loop
    assert five_prime_stem_score("GGGAAATTT", window_nt=42) == pytest.approx(3.0)  # 3 G-T wobble pairs around 3-nt loop

    # Strong 5' GC stem-loop coding sequence encoding M-P-Q-K-P-T-H-K-P-Q-K-P-T-N + downstream body
    hairpin_5p = "ATGCCGCAGAAGCCGACGCACAAGCCGCAGAAGCCGACGAAC" + ("GCTGACCTG" * 10) + "TAA"
    initial_stem = five_prime_stem_score(hairpin_5p, window_nt=42)
    assert initial_stem >= 30.0

    counts = _biased_reference_counts()
    optimizer = CodonOptimizer(counts)

    # Without 5' structure penalty, GC-biased optimization retains a strong 5' stem > 12.0
    unpenalized = optimizer.optimize(
        hairpin_5p,
        OptimizationConfig(
            direction="optimize",
            candidates=3,
            iterations=400,
            seed=23,
            penalize_5prime_structure=False,
        ),
    )
    assert unpenalized.candidates[0].five_prime_stem_score > 12.0

    # With penalize_5prime_structure=True, 5' stem is repaired below max_5prime_stem_score (12.0)
    penalized = optimizer.optimize(
        hairpin_5p,
        OptimizationConfig(
            direction="optimize",
            candidates=3,
            iterations=800,
            seed=23,
            penalize_5prime_structure=True,
            five_prime_window_nt=42,
            max_5prime_stem_score=12.0,
            structure_weight=0.15,
        ),
    )
    best = penalized.candidates[0]
    assert _translate(best.sequence) == _translate(hairpin_5p)
    assert best.five_prime_stem_score <= 12.0
    assert best.five_prime_stem_score == pytest.approx(five_prime_stem_score(best.sequence, window_nt=42))
    assert "excessive 5' secondary structure" not in best.constraint_violations
    assert best.constraint_violations == []

    # Unmutable 5' sequence (all Met/Trp) with threshold 0.0 reports violation transparently
    unmutable_seq = "ATGTGGTGGTGGTGGTAA"  # ATG + TGG repeats can form A-T / G-T pairs
    assert five_prime_stem_score(unmutable_seq, window_nt=42) > 0.0
    impossible = optimizer.optimize(
        unmutable_seq,
        OptimizationConfig(
            direction="optimize",
            candidates=1,
            iterations=50,
            seed=1,
            penalize_5prime_structure=True,
            max_5prime_stem_score=0.0,
        ),
    )
    assert "excessive 5' secondary structure" in impossible.candidates[0].constraint_violations
