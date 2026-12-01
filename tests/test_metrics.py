"""Tests for codon adaptation, usage, composition, host, and pair metrics."""

import math

import pytest

from codonkit.exceptions import AnalysisError, ReferenceDataError
from codonkit.genetic_code import GeneticCode
from codonkit.metrics import (
    AdaptationMetrics,
    CodonUsageMetrics,
    CompositionMetrics,
    EvolutionaryMetrics,
    HostComparator,
    PairMetrics,
)
from codonkit.models import SequenceRecord


def test_cai_known_geometric_mean() -> None:
    metrics = AdaptationMetrics()
    assert metrics.cai(["GCT", "GCC"], {"GCT": 1.0, "GCC": 0.25}) == pytest.approx(0.5)


def test_cai_excludes_stop_and_ambiguous() -> None:
    metrics = AdaptationMetrics()
    assert metrics.cai(["ATG", "NNN", "TAA"], {"ATG": 1.0}) == 1.0


def test_weights_apply_zero_floor() -> None:
    weights = AdaptationMetrics(zero_floor=0.01).weights_from_counts({"GCT": 10, "GCC": 0, "GCA": 5, "GCG": 0})
    assert weights["GCT"] == 1.0
    assert weights["GCC"] == 0.01


def test_rscu_equal_usage_is_one() -> None:
    usage = CodonUsageMetrics()
    values = usage.rscu(["GCT", "GCC", "GCA", "GCG"])
    assert all(values[codon] == 1.0 for codon in ("GCT", "GCC", "GCA", "GCG"))


def test_enc_is_bounded() -> None:
    usage = CodonUsageMetrics()
    assert 20 <= usage.enc(["GCT"] * 20 + ["AAA"] * 20) <= 61


def test_gc_and_representations() -> None:
    composition = CompositionMetrics()
    assert composition.gc_metrics("GCGC")["gc"] == 1.0
    assert composition.representation("ACGCGT", "CG") > 1.0


def test_gc3s_and_at_position_metrics() -> None:
    composition = CompositionMetrics().gc_metrics("ATGGCTGCCTGG")
    assert composition["gc3"] == pytest.approx(0.75)
    assert composition["at3"] == pytest.approx(0.25)
    assert composition["gc3s"] == pytest.approx(0.5)
    assert composition["at1"] + composition["gc1"] == pytest.approx(1.0)


def test_all_dinucleotide_odds_and_boundary_safety() -> None:
    metrics = CompositionMetrics()
    odds = metrics.dinucleotide_odds_many(["AC", "GT"])
    assert len(odds) == 16
    assert odds["CG"] == 0.0
    frequencies = metrics.oligonucleotide_frequencies_many(["AC", "GT"], 2)
    assert "CG" not in frequencies


def test_pair_scores_are_finite() -> None:
    scores = PairMetrics().scores(["GCT", "GCC", "GCT", "GCC"])
    assert scores
    assert all(math.isfinite(score) for score in scores.values())


def test_identical_host_profile_has_high_similarity() -> None:
    codons = ["GCT", "GCC", "AAA", "AAG"] * 5
    reference = CodonUsageMetrics().counts(codons)
    result = HostComparator().compare(codons, reference)
    assert result["cosine_similarity"] == pytest.approx(1.0)
    assert result["jensen_shannon_divergence"] == pytest.approx(0.0)
    assert result["sid_similarity"] == pytest.approx(1.0)
    assert result["sid_distance"] == pytest.approx(0.0)


def test_sid_uses_exactly_59_degenerate_sense_codons() -> None:
    comparator = HostComparator()
    codons = [
        codon
        for amino_acid, family in comparator.genetic_code.synonymous_codons.items()
        if amino_acid != "*" and len(family) > 1
        for codon in family
    ]
    assert len(codons) == 59
    rscu = {codon: 1.0 for codon in codons}
    similarity, distance = comparator.sid(rscu, rscu)
    assert similarity == pytest.approx(1.0)
    assert distance == pytest.approx(0.0)


def test_standard_code_has_all_codons() -> None:
    code = GeneticCode.from_ncbi(1)
    assert len(code.forward_table) == 64
    assert code.translate("AUG") == "M"


def test_evolutionary_diagnostics() -> None:
    metrics = EvolutionaryMetrics()
    assert 20 <= metrics.expected_enc(0.5) <= 61
    neutrality = metrics.neutrality([0.4, 0.6], [0.4, 0.6], [0.4, 0.6])
    assert neutrality["slope"] == pytest.approx(1.0)
    assert metrics.parity_rule_2(0.25, 0.25, 0.25, 0.25) == {"at_bias": 0.5, "gc_bias": 0.5}


def test_enc_standard_code_bit_for_bit_legacy_equivalence_and_nonstandard_codes() -> None:
    std_code = GeneticCode.from_ncbi(1)
    std_usage = CodonUsageMetrics(std_code)
    sample_codons = ["ATG", "TGG", "GCT", "GCT", "GCC", "AAA", "AAG", "AAG", "ATT", "ATC", "CTG", "CTG", "CTC"]

    # Exact legacy standard-code formula
    counts = std_usage.counts(sample_codons)
    legacy_f: dict[int, list[float]] = {2: [], 3: [], 4: [], 6: []}
    for aa, family in std_code.synonymous_codons.items():
        if aa == "*" or len(family) == 1:
            continue
        vals = [counts[c] for c in family]
        n = sum(vals)
        if n > 1:
            f_val = (sum(v * v for v in vals) - n) / (n * (n - 1))
            legacy_f[len(family)].append(max(f_val, 1 / len(family)))
    means = {s: (sum(v) / len(v) if v else 1 / s) for s, v in legacy_f.items()}
    legacy_enc = min(61.0, max(20.0, 2 + 9 / means[2] + 1 / means[3] + 5 / means[4] + 3 / means[6]))
    assert std_usage.enc(sample_codons) == legacy_enc

    # Vertebrate mitochondrial code (table_id=2): 20 sense AAs, 60 sense codons, zero 1-fold families
    mito_code = GeneticCode.from_ncbi(2)
    assert mito_code.translate("TGA") == "W"
    assert mito_code.translate("ATA") == "M"
    assert mito_code.translate("AGA") == "*"
    mito_usage = CodonUsageMetrics(mito_code)
    all_mito_sense = [codon for codon, aa in mito_code.forward_table.items() if aa != "*"]
    assert len(all_mito_sense) == 60
    # Uniform usage across all 60 sense codons -> ENC == 60.0
    assert mito_usage.enc(all_mito_sense * 5) == pytest.approx(60.0)
    # Single codon per family across all 20 families -> ENC == 20.0
    one_per_family = [family[0] for aa, family in mito_code.synonymous_codons.items() if aa != "*" for _ in range(5)]
    assert mito_usage.enc(one_per_family) == pytest.approx(20.0)

    # Bacterial genetic code (table_id=11)
    bact_code = GeneticCode.from_ncbi(11)
    assert "GTG" in bact_code.start_codons
    assert 20.0 <= CodonUsageMetrics(bact_code).enc(sample_codons) <= 61.0


def test_puigbo_rcdi_invariance_to_aa_composition_and_rare_codon_elevation() -> None:
    metrics = AdaptationMetrics(zero_floor=0.01)
    # Reference has 80% GCT / 20% GCC for Ala, and 25% AAA / 75% AAG for Lys, plus ATG
    ref_counts = {"GCT": 80.0, "GCC": 20.0, "GCA": 0.0, "GCG": 0.0, "AAA": 25.0, "AAG": 75.0, "ATG": 10.0}
    total_ref = sum(ref_counts.values())
    ref_freqs = {k: v / total_ref for k, v in ref_counts.items()}

    # Query has completely different AA composition (90% Lys, 10% Ala + Met/Trp),
    # yet identical within-family synonymous proportions -> Puigbò RCDI == 1.0!
    matching_query = ["ATG", "TGG"] + ["GCT"] * 4 + ["GCC"] * 1 + ["AAA"] * 10 + ["AAG"] * 30
    assert metrics.rcdi(matching_query, ref_freqs) == pytest.approx(1.0)
    # Identical whether caller supplies global frequencies or raw counts
    assert metrics.rcdi(matching_query, ref_counts) == pytest.approx(1.0)

    # Overusing rare synonymous codons (100% GCC and 100% AAA) elevates RCDI > 1.0
    deoptimized_query = ["GCC"] * 5 + ["AAA"] * 5
    # GCC: (1.0 / 0.2) * 0.5 = 2.5; AAA: (1.0 / 0.25) * 0.5 = 2.0 -> RCDI = 4.5
    assert metrics.rcdi(deoptimized_query, ref_freqs) == pytest.approx(4.5)

    with pytest.raises(AnalysisError, match="RCDI requires at least one unambiguous sense codon"):
        metrics.rcdi(["TAA", "NNN"], ref_freqs)


def test_simulated_cai_sliding_cai_and_tai() -> None:
    metrics = AdaptationMetrics()
    weights = metrics.weights_from_counts({"GCT": 100, "GCC": 50, "GCA": 25, "GCG": 10, "ATG": 100})
    codons = ["ATG", "GCT", "GCC", "GCA", "GCT", "GCC"]

    sim1 = metrics.simulated_cai(codons, weights, simulations=50, seed=123)
    sim2 = metrics.simulated_cai(codons, weights, simulations=50, seed=123)
    assert sim1 == sim2
    assert isinstance(sim1["values"], list) and len(sim1["values"]) == 50
    ci_low, mean_val, ci_high = sim1["ci_low"], sim1["mean"], sim1["ci_high"]
    assert isinstance(ci_low, float) and isinstance(mean_val, float) and isinstance(ci_high, float)
    assert ci_low <= mean_val <= ci_high

    short_windows = metrics.sliding_cai(codons, weights, window=10, step=2)
    assert len(short_windows) == 1
    assert short_windows[0]["cai"] == pytest.approx(metrics.cai(codons, weights))

    windows = metrics.sliding_cai(codons, weights, window=3, step=2)
    assert [w["start_codon"] for w in windows] == [1.0, 3.0]
    assert windows[0]["end_codon"] == 3.0

    assert metrics.tai(["GCT", "GCC"], {"GCT": 1.0, "GCC": 0.25}) == pytest.approx(0.5)


def test_frame_safe_gc_metrics_with_internal_ambiguous_bases() -> None:
    comp = CompositionMetrics()
    # Codons in frame 0: ATG, NGC, TAA
    # Old buggy code stripped N first -> ATGGCTAA -> codons ATG, GCT (falsely setting gc3s=0.0/wrong pos)!
    # Consider ATG, NGG, TAA -> stripping N first would turn NGG+TAA into GGT+AA (a Gly codon)!
    result = comp.gc_metrics("ATGNGGTAA")
    # True codons: ATG (M, 1-fold), NGG (ambiguous), TAA (stop) -> zero synonymous 3rd positions
    assert result["gc3s"] == pytest.approx(0.0)
    # Pos 1: A (ATG), skip N (NGG), T (TAA) -> "AT" -> gc1 = 0.0, at1 = 1.0
    assert result["gc1"] == pytest.approx(0.0)
    assert result["at1"] == pytest.approx(1.0)
    # Pos 2: T (ATG), G (NGG), A (TAA) -> "TGA" -> gc2 = 1/3
    assert result["gc2"] == pytest.approx(1 / 3)
    # Pos 3: G (ATG), G (NGG), A (TAA) -> "GGA" -> gc3 = 2/3
    assert result["gc3"] == pytest.approx(2 / 3)


def test_pair_metrics_do_not_bridge_ambiguous_or_stop_codons() -> None:
    pairs = PairMetrics()
    freqs = pairs.frequencies(["ATG", "NNN", "GCT", "GCC", "TAA", "AAA"])
    assert freqs == {"GCT-GCC": 1.0}
    assert "ATG-GCT" not in pairs.scores(["ATG", "NNN", "GCT", "GCC"])


def test_enc_novembre_enc_sun_gravy_and_aromaticity() -> None:
    usage = CodonUsageMetrics()
    sample = ["ATG", "TGG", "GCT", "GCT", "GCC", "AAA", "AAG", "AAG", "ATT", "ATC", "CTG", "CTG", "CTC"]

    # Uniform background (0.25 each) reduces Novembre's F'_k identically to Wright's F_k!
    uniform_bg = {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}
    assert usage.enc_novembre(sample, uniform_bg) == pytest.approx(usage.enc(sample))

    # Strong GC-rich background explains GC-ending codon preference -> higher Nc' than uncorrected Nc
    gc_biased = ["GCC"] * 18 + ["GCT"] * 2 + ["AAG"] * 18 + ["AAA"] * 2 + ["CTG"] * 18 + ["TTA"] * 2
    gc_bg = {"G": 0.45, "C": 0.45, "A": 0.05, "T": 0.05}
    assert usage.enc_novembre(gc_biased, gc_bg) > usage.enc(gc_biased)
    assert 20.0 <= usage.enc_novembre(gc_biased) <= 61.0

    # Zero-probability bases in background are safely floored without division by zero
    extreme_bg = {"G": 0.5, "C": 0.5, "A": 0.0, "T": 0.0}
    assert 20.0 <= usage.enc_novembre(sample, extreme_bg) <= 61.0
    with pytest.raises(AnalysisError, match="sense codon"):
        usage.enc([])
    with pytest.raises(AnalysisError, match="sense codon"):
        usage.enc_novembre([])
    with pytest.raises(ValueError, match="Invalid background"):
        usage.enc_novembre(sample, {"A": -0.1, "C": 0.5, "G": 0.3, "T": 0.3})

    # Sun, Yang & Xia (2013) pseudocount ENC splits 6-fold families into 23 subfamilies
    assert len(usage.genetic_code.synonymous_subfamilies) == 23
    with pytest.raises(AnalysisError, match="sense codon"):
        usage.enc_sun([])
    assert 23.0 <= usage.enc_sun(["GCT", "AAA"]) <= 61.0
    extreme_subfam_single = [
        fam[0]
        for fam in usage.genetic_code.synonymous_subfamilies.values()
        for _ in range(50)
    ]
    # Exact closed-form rational identity at n=50 per subfamily:
    # 2 + 12*(52^2/2602) + 1*(53^2/2603) + 8*(54^2/2604) = 24.508072179037004
    expected_subfam_50 = 2.0 + 12.0 * (2704.0 / 2602.0) + (2809.0 / 2603.0) + 8.0 * (2916.0 / 2604.0)
    assert usage.enc_sun(extreme_subfam_single) == pytest.approx(expected_subfam_50)
    extreme_aa_single = [
        fam[0]
        for aa, fam in usage.genetic_code.synonymous_codons.items()
        if aa != "*"
        for _ in range(50)
    ]
    assert 20.0 <= usage.enc_sun(extreme_aa_single, subfamily_split=False) < 22.0

    # GRAVY & aromaticity analytical checks (ATT=I:4.5, GTT=V:4.2, CGT=R:-4.5, TAA=stop)
    assert usage.gravy(["ATT", "GTT", "CGT", "TAA", "NNN"]) == pytest.approx((4.5 + 4.2 - 4.5) / 3)
    assert usage.gravy(["TAA", "NNN"]) == 0.0
    assert usage.aromaticity(["TTT", "TAC", "TGG", "GCT", "TAA"]) == pytest.approx(0.75)
    assert usage.aromaticity([]) == 0.0


def test_delta_enc_and_nei_gojobori_dnds() -> None:
    evo = EvolutionaryMetrics()
    # At GC3s = 0.5, expected ENC = 60.5
    assert evo.delta_enc(30.25, 0.5) == pytest.approx(0.5)
    assert evo.delta_enc(60.5, 0.5) == pytest.approx(0.0)

    # Identical sequences -> ds = 0.0, dn = 0.0, omega = 0.0 (no negative zero)
    ident = evo.dnds_nei_gojobori("ATGGCTAAATAA", "ATGGCTAAATAA")
    assert ident["codons_compared"] == 3.0
    assert ident["ds"] == 0.0 and math.copysign(1.0, ident["ds"]) == 1.0
    assert ident["dn"] == 0.0 and ident["omega"] == 0.0

    # Classical NG86 check (stop_in_sites=True): 3x GCT (s=1.0, n=2.0) + 1x TAT/TAC (Tyr; s=1/3, n=8/3)
    # Total S = 10/3, N = 26/3, S_d = 1.0, N_d = 0.0 -> ps = 0.3, pn = 0.0
    syn_only = evo.dnds_nei_gojobori("GCTGCTGCTTATTAA", "GCTGCTGCTTACTAA")
    assert syn_only["codons_compared"] == 4.0
    assert syn_only["s_sites"] == pytest.approx(10.0 / 3.0)
    assert syn_only["n_sites"] == pytest.approx(26.0 / 3.0)
    assert syn_only["s_diffs"] == pytest.approx(1.0)
    assert syn_only["n_diffs"] == pytest.approx(0.0)
    assert syn_only["ds"] == pytest.approx(-0.75 * math.log(1.0 - 4.0 * 0.3 / 3.0))
    assert syn_only["dn"] == 0.0
    assert syn_only["omega"] == 0.0

    # Optional stop-excluded site denominator (stop_in_sites=False): TAT/TAC has s=1.0, n=2.0 -> S=4.0, ps=0.25
    syn_nonstop = evo.dnds_nei_gojobori("GCTGCTGCTTATTAA", "GCTGCTGCTTACTAA", stop_in_sites=False)
    assert syn_nonstop["s_sites"] == pytest.approx(4.0)
    assert syn_nonstop["n_sites"] == pytest.approx(8.0)
    assert syn_nonstop["ds"] == pytest.approx(-0.75 * math.log(1.0 - 4.0 * 0.25 / 3.0))

    # Two-step pathway TGG (Trp) <-> TAT (Tyr): pathway TGG->TAG(*)->TAT hits stop and is excluded,
    # leaving TGG->TGT(Cys)->TAT (2 nonsynonymous steps, 0 synonymous steps).
    stop_filtered = evo.dnds_nei_gojobori("ATGTGGTAA", "ATGTATTAA")
    assert stop_filtered["s_diffs"] == pytest.approx(0.0)
    assert stop_filtered["n_diffs"] == pytest.approx(2.0)

    # Gaps and NNN codons skipped; sliding and pairwise dN/dS work cleanly
    gapped = evo.dnds_nei_gojobori("ATG---NNNGCTTAT", "ATG---NNNGCTTAC")
    assert gapped["codons_compared"] == 3.0

    long_s1 = "ATG" + "GCTGCTGCTTAT" * 15 + "TAA"
    long_s2 = "ATG" + "GCTGCTGCTTAC" * 15 + "TAA"
    windows = evo.sliding_dnds(long_s1, long_s2, window=20, step=10)
    assert len(windows) >= 4
    assert windows[0]["start_codon"] == 1.0 and windows[0]["end_codon"] == 20.0

    records = [
        SequenceRecord("s1", "ATGGCTGCTTATTAA"),
        SequenceRecord("s2", "ATGGCTGCTTACTAA"),
        SequenceRecord("s3", "ATGGCTACTTACTAA"),
    ]
    pw = evo.pairwise_dnds(records)
    assert [(row["first"], row["second"]) for row in pw] == [("s1", "s2"), ("s1", "s3"), ("s2", "s3")]
    assert pw[1]["dn"] > 0.0

    with pytest.raises(ValueError, match="equal positive lengths"):
        evo.dnds_nei_gojobori("ATGGCT", "ATG")
    with pytest.raises(ValueError, match="no comparable sense codon pairs"):
        evo.dnds_nei_gojobori("TAATAG---", "TAATGA---")


def test_positional_dinucleotide_odds_and_synonymous_null() -> None:
    comp = CompositionMetrics()
    # Two separate segments: seg1="ATTTTT" (ATT->TTT, pos31='TT'), seg2="GGGGCC" (GGG->GCC, pos31='GG')
    # 'T' appears in pos3_left and 'G' appears in pos1_right, yet TTT->GGG across segment boundary
    # is never paired, so pos31['TG'] == 0.0 while pos31['TA'] is None (expected == 0).
    pos_odds = comp.positional_dinucleotide_odds(["ATTTTT", "GGGGCC"])
    assert set(pos_odds) == {"overall", "pos12", "pos23", "pos31"}
    assert all(len(pos_odds[k]) == 16 for k in pos_odds)
    assert pos_odds["pos31"]["TG"] == 0.0
    assert pos_odds["pos31"]["TA"] is None
    assert pos_odds["pos31"]["TT"] == pytest.approx(2.0)
    assert pos_odds["pos31"]["GG"] == pytest.approx(2.0)

    # Synonymous dinucleotide permutation null model
    codons = ["TCG", "CCG", "GCG", "ACG"] * 8  # Strongly enriched for CG at pos23
    null_uniform = comp.synonymous_dinucleotide_null(codons, permutations=100, seed=42, preserve_rscu=False)
    assert len(null_uniform) == 16
    cg_stats = null_uniform["CG"]
    assert cg_stats["observed"] is not None and cg_stats["null_mean"] is not None
    assert cg_stats["observed"] > cg_stats["null_mean"]
    assert cg_stats["z_score"] is not None and cg_stats["z_score"] > 2.0
    assert cg_stats["p_value"] is not None and 0.0 < cg_stats["p_value"] <= 1.0

    # Reproducibility & preserve_rscu=True
    null_rscu_1 = comp.synonymous_dinucleotide_null(codons, permutations=50, seed=7, preserve_rscu=True)
    null_rscu_2 = comp.synonymous_dinucleotide_null(codons, permutations=50, seed=7, preserve_rscu=True)
    assert null_rscu_1 == null_rscu_2
    assert comp.synonymous_dinucleotide_null(["ATG"]) == {}
    with pytest.raises(ValueError, match="permutations"):
        comp.synonymous_dinucleotide_null(["ATG", "GCT"], permutations=0)


def test_tai_weights_from_trna_counts_and_metagene_profile() -> None:
    adapt = AdaptationMetrics(zero_floor=0.01)
    # Phe has only GAA anticodon (10 copies): TTC (G:C, s=0) -> W=10, TTT (G:U, s=0.41) -> W=5.9
    euk_weights = adapt.tai_weights_from_trna_counts({"GAA": 10, "IGC": 5, "CAT": 4}, kingdom="eukaryote")
    assert len(euk_weights) == 61
    assert euk_weights["TTC"] == pytest.approx(1.0)
    assert euk_weights["TTT"] == pytest.approx(0.59)
    # Ala with IGC=5: GCT (I:U, s=0) -> W=5 -> w=0.5; GCC (I:C, s=0.28) -> W=3.6 -> w=0.36
    assert euk_weights["GCT"] == pytest.approx(0.5)
    assert euk_weights["GCC"] == pytest.approx(0.36)
    # In eukaryote, ATA has no TAT/AAT tRNA -> receives geometric-mean fallback; in bacteria, CAT lysidine pairs ATA!
    bact_weights = adapt.tai_weights_from_trna_counts({"GAA": 10, "IGC": 5, "CAT": 4}, kingdom="bacteria")
    assert bact_weights["ATA"] == pytest.approx((1.0 - 0.885) * 4 / 10.0)

    # Codon-keyed input produces identical weights to WC anticodon-keyed input
    by_codon = adapt.tai_weights_from_trna_counts({"TTC": 10, "GCT": 5, "ATG": 4}, input_key="codon")
    assert by_codon["TTC"] == pytest.approx(euk_weights["TTC"])
    assert by_codon["TTT"] == pytest.approx(euk_weights["TTT"])
    assert by_codon["GCT"] == pytest.approx(euk_weights["GCT"])

    with pytest.raises(ReferenceDataError):
        adapt.tai_weights_from_trna_counts({"GAA": 0})

    # Metagene profile (CAI & GC3)
    seqs = [
        ["ATG", "GCT", "GCC", "GCT"],
        ["ATG", "GCT", "GCC"],
        ["ATG", "GCC", "GCC", "GCC", "GCT"],
    ]
    prof_cai = adapt.metagene_profile(seqs, euk_weights, max_codons=10, metric="cai", bootstrap=50, seed=5)
    assert [row["position"] for row in prof_cai] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert [row["n"] for row in prof_cai] == [3.0, 3.0, 3.0, 2.0, 1.0]
    assert all(row["ci_low"] <= row["mean"] <= row["ci_high"] for row in prof_cai)

    prof_gc3 = adapt.metagene_profile(seqs, max_codons=3, metric="gc3", bootstrap=50, seed=5)
    assert len(prof_gc3) == 3
    assert prof_gc3[0]["mean"] == pytest.approx(1.0)  # ATG ends in G
    assert prof_gc3[2]["mean"] == pytest.approx(1.0)  # All 3 seqs have GCC at pos 3
