"""Unit tests for comparative and multivariate statistical analysis."""

from __future__ import annotations

import math
import statistics

import pytest

from codonkit.comparative import ComparativeAnalyzer


def test_summarize_handles_empty_nan_single_and_mixed_values() -> None:
    analyzer = ComparativeAnalyzer()

    empty = analyzer.summarize([])
    assert all(math.isnan(value) for value in empty.values())

    non_finite = analyzer.summarize([float("nan"), float("inf"), float("-inf")])
    assert all(math.isnan(value) for value in non_finite.values())

    single = analyzer.summarize([4.5, float("nan")])
    assert single["count"] == 1.0
    assert single["mean"] == 4.5
    assert single["sd"] == 0.0

    mixed = analyzer.summarize([1.0, 2.0, 3.0, float("nan"), float("inf")])
    assert mixed["count"] == 3.0
    assert mixed["mean"] == pytest.approx(2.0)
    assert mixed["median"] == pytest.approx(2.0)
    assert mixed["sd"] == pytest.approx(1.0)
    assert mixed["min"] == 1.0
    assert mixed["max"] == 3.0


def test_bh_adjustment_is_monotonic_by_rank() -> None:
    adjusted = ComparativeAnalyzer.adjust_bh([0.01, 0.04, 0.03, 0.2])
    assert adjusted[0] <= adjusted[2] <= adjusted[3]
    assert all(0 <= value <= 1 for value in adjusted)


def test_group_summaries() -> None:
    records = [{"group": "a", "cai": 0.4}, {"group": "a", "cai": 0.6}, {"group": "b", "cai": 0.9}]
    result = ComparativeAnalyzer().group_summaries(records, group_key="group", metric_keys=["cai"])
    assert result["a"]["cai"]["mean"] == pytest.approx(0.5)
    assert result["b"]["cai"]["sd"] == 0.0


def test_compare_two_groups_filters_non_finite_and_computes_hedges_g() -> None:
    pytest.importorskip("scipy")
    analyzer = ComparativeAnalyzer()

    clean = analyzer.compare_two_groups([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], test="welch")
    with_nans = analyzer.compare_two_groups(
        [1.0, float("nan"), 2.0, 3.0, float("inf"), 4.0],
        [5.0, 6.0, float("-inf"), 7.0, float("nan"), 8.0],
        test="welch",
    )
    assert with_nans["statistic"] == pytest.approx(clean["statistic"])
    assert with_nans["p_value"] == pytest.approx(clean["p_value"])
    assert with_nans["hedges_g"] == pytest.approx(clean["hedges_g"])
    assert with_nans["hedges_g"] < 0

    mw = analyzer.compare_two_groups([1.0, 2.0, 3.0, float("nan")], [10.0, 11.0, 12.0], test="mannwhitney")
    assert mw["statistic"] == pytest.approx(0.0)
    assert mw["p_value"] < 0.2
    assert mw["hedges_g"] < 0


def test_compare_two_groups_zero_variance_and_validation_errors() -> None:
    pytest.importorskip("scipy")
    analyzer = ComparativeAnalyzer()

    zero_var = analyzer.compare_two_groups([5.0, 5.0, 5.0], [5.0, 5.0, 5.0], test="welch")
    assert zero_var["hedges_g"] == 0.0

    with pytest.raises(ValueError, match="At least two finite observations"):
        analyzer.compare_two_groups([1.0, float("nan"), float("inf")], [2.0, 3.0])

    with pytest.raises(ValueError, match="welch' or 'mannwhitney"):
        analyzer.compare_two_groups([1.0, 2.0], [3.0, 4.0], test="invalid")


def test_automatic_test_selects_welch_for_normal_independent_samples() -> None:
    pytest.importorskip("scipy")
    result = ComparativeAnalyzer().automatic_test(
        [1, 2, 3, 4, 5, 6, 7, 8],
        [2, 3, 4, 5, 6, 7, 8, 9],
    )

    assert result["test"] == "welch_t"
    assert result["paired"] is False
    assert result["effect_size_name"] == "hedges_g"
    assert result["normality"]["left"]["normal"] is True
    assert "hodges_lehmann" not in result


def test_automatic_test_keeps_mean_estimand_and_handles_constant_samples_without_warnings() -> None:
    pytest.importorskip("scipy")
    analyzer = ComparativeAnalyzer()
    result = analyzer.automatic_test(
        [0] * 19 + [100],
        [0] * 20,
    )

    assert result["test"] == "welch_t"
    assert result["effect_size_name"] == "hedges_g"
    assert result["normality"]["left"]["normal"] is False
    assert result["normality"]["right"] == {
        "test": "constant_sample",
        "statistic": 0.0,
        "p_value": 0.0,
        "normal": False,
    }
    assert result["estimand"] == "mean"
    assert len(result["confidence_interval"]) == 2

    both_constant = analyzer.automatic_test([3.5] * 5, [3.5] * 5, estimand="mean", bootstrap_replicates=100)
    assert both_constant["effect_size"] == 0.0
    assert both_constant["normality"]["left"]["test"] == "constant_sample"


def test_automatic_test_independent_distribution_includes_hodges_lehmann() -> None:
    pytest.importorskip("scipy")
    left = [10.0, 12.0, 15.0, 20.0, float("nan")]
    right = [1.0, 3.0, 4.0, 8.0]
    result = ComparativeAnalyzer().automatic_test(
        left,
        right,
        paired=False,
        estimand="distribution",
        bootstrap_replicates=200,
    )
    clean_left = [10.0, 12.0, 15.0, 20.0]
    expected_hl = float(statistics.median(a - b for a in clean_left for b in right))

    assert result["test"] == "mann_whitney_u"
    assert result["contrast_name"] == "median_difference"
    assert result["contrast"] == pytest.approx(statistics.median(clean_left) - statistics.median(right))
    assert result["hodges_lehmann"] == pytest.approx(expected_hl)
    assert result["effect_size_name"] == "rank_biserial"


def test_automatic_test_paired_mean_and_distribution() -> None:
    pytest.importorskip("scipy")
    analyzer = ComparativeAnalyzer()

    dist_result = analyzer.automatic_test(
        [1, 2, 3, 4, 5, 6, 7, 25],
        [1, 2, 3, 4, 5, 6, 7, 8],
        paired=True,
        estimand="distribution",
        bootstrap_replicates=200,
    )
    assert dist_result["test"] == "wilcoxon_signed_rank"
    assert dist_result["paired"] is True
    assert "paired_differences" in dist_result["normality"]
    assert dist_result["effect_size_name"] == "matched_rank_biserial"
    assert "hodges_lehmann" not in dist_result

    mean_result = analyzer.automatic_test(
        [2.0, 4.0, 6.0, 8.0, float("nan")],
        [1.0, 2.0, 3.0, 4.0, 5.0],
        paired=True,
        estimand="mean",
        bootstrap_replicates=200,
    )
    assert mean_result["test"] == "paired_t"
    assert mean_result["n_left"] == 4
    assert mean_result["effect_size_name"] == "cohens_dz"
    assert mean_result["contrast_name"] == "mean_difference"


def test_automatic_test_and_normality_validation_errors() -> None:
    pytest.importorskip("scipy")
    analyzer = ComparativeAnalyzer()

    with pytest.raises(ValueError, match="same number"):
        analyzer.automatic_test([1, 2, 3], [1, 2, 3, 4], paired=True)
    with pytest.raises(ValueError, match="alpha"):
        analyzer.automatic_test([1, 2, 3], [2, 3, 4], alpha=1.0)
    with pytest.raises(ValueError, match="estimand"):
        analyzer.automatic_test([1, 2, 3], [2, 3, 4], estimand="mode")
    with pytest.raises(ValueError, match="confidence"):
        analyzer.automatic_test([1, 2, 3], [2, 3, 4], confidence=0.0)
    with pytest.raises(ValueError, match="bootstrap_replicates"):
        analyzer.automatic_test([1, 2, 3], [2, 3, 4], bootstrap_replicates=50)
    with pytest.raises(ValueError, match="three complete pairs"):
        analyzer.automatic_test([1.0, 2.0, float("nan")], [1.0, 2.0, 3.0], paired=True)
    with pytest.raises(ValueError, match="three observations per group"):
        analyzer.automatic_test([1.0, 2.0, float("nan")], [1.0, 2.0, 3.0], paired=False)
    with pytest.raises(ValueError, match="at least three"):
        analyzer._normality([1.0, 2.0], alpha=0.05)

    large_sample = [float(i % 17) + (i * 1e-4) for i in range(5005)]
    large_norm = analyzer._normality(large_sample, alpha=0.05)
    assert large_norm["test"] == "dagostino_pearson"


def test_multivariate_pca_and_constant_column_safety() -> None:
    pytest.importorskip("sklearn")
    matrix = [
        [0.2, 0.8, 5.0],
        [0.3, 0.7, 5.0],
        [0.6, 0.4, 5.0],
        [0.9, 0.1, 5.0],
    ]
    result = ComparativeAnalyzer().multivariate(matrix, components=2)
    assert len(result["scores"]) == 4
    assert len(result["scores"][0]) == 2
    assert len(result["loadings"]) == 2
    assert len(result["euclidean_distances"]) == 4
    assert result["correlation_matrix"][2][2] == 0.0
    assert result["correlation_matrix"][0][2] == 0.0


def test_hierarchical_clustering() -> None:
    pytest.importorskip("scipy")
    matrix = [[0.0, 0.0], [0.1, 0.1], [5.0, 5.0], [5.1, 5.2]]
    result = ComparativeAnalyzer().hierarchical_clustering(matrix, method="average", metric="euclidean")
    assert len(result["linkage"]) == 3
    assert sorted(result["leaf_order"]) == [0, 1, 2, 3]


def test_correspondence_analysis_valid_and_invalid_inputs() -> None:
    pytest.importorskip("numpy")
    analyzer = ComparativeAnalyzer()
    matrix = [
        [20.0, 5.0, 2.0],
        [18.0, 6.0, 3.0],
        [3.0, 15.0, 12.0],
        [2.0, 14.0, 16.0],
    ]
    result = analyzer.correspondence_analysis(matrix, components=2)
    assert len(result["row_coordinates"]) == 4
    assert len(result["column_coordinates"]) == 3
    assert len(result["explained_inertia"]) == 2
    assert sum(result["explained_inertia"]) <= 1.0 + 1e-9

    with pytest.raises(ValueError, match="non-empty non-negative"):
        analyzer.correspondence_analysis([])
    with pytest.raises(ValueError, match="non-empty non-negative"):
        analyzer.correspondence_analysis([[1.0, -0.1], [0.5, 0.5]])
    with pytest.raises(ValueError, match="non-empty non-negative"):
        analyzer.correspondence_analysis([[0.0, 0.0], [0.0, 0.0]])


def test_lda_default_shrinkage_and_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    analyzer = ComparativeAnalyzer()
    with pytest.raises(ValueError, match="same three or more observations"):
        analyzer.linear_discriminant([[1.0], [2.0], [3.0]], ["A", "B"])
    with pytest.raises(ValueError, match="test_size"):
        analyzer.linear_discriminant([[1.0], [2.0], [3.0], [4.0]], ["A", "A", "B", "B"], test_size=1.0)

    pytest.importorskip("sklearn")
    np = pytest.importorskip("numpy")

    with pytest.raises(ValueError, match="at least two classes"):
        analyzer.linear_discriminant([[1.0], [2.0], [3.0], [4.0]], ["A", "A", "A", "B"])

    matrix = [[float(i), float(i % 2) * 0.2] for i in range(6)] + [
        [float(i + 20), float(i % 2) * 0.2 + 1.0] for i in range(6)
    ]
    labels = ["host_A"] * 6 + ["host_B"] * 6
    default_res = analyzer.linear_discriminant(matrix, labels, test_size=0.33, random_seed=7)
    assert default_res["shrinkage"] is False
    assert len(default_res["projection"]) == 12
    assert len(default_res["projection"][0]) == 1
    assert 0.0 <= default_res["accuracy"] <= 1.0

    # High-dimensional 3-class matrix (p > n) with shrinkage=True
    hd_matrix = [
        [(cls_idx * 5.0) + ((row + col) % 7) * 0.15 for col in range(30)]
        for cls_idx in range(3)
        for row in range(4)
    ]
    hd_labels = ["G1"] * 4 + ["G2"] * 4 + ["G3"] * 4
    shrunk_res = analyzer.linear_discriminant(hd_matrix, hd_labels, test_size=0.25, random_seed=3, shrinkage=True)
    assert shrunk_res["shrinkage"] is True
    assert len(shrunk_res["projection"]) == 12
    assert len(shrunk_res["projection"][0]) == 2

    # Fallback to lsqr shrinkage when default SVD solver raises LinAlgError
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    original_fit = LinearDiscriminantAnalysis.fit

    def flaky_fit(self: LinearDiscriminantAnalysis, x_data: object, y_data: object) -> LinearDiscriminantAnalysis:
        if self.solver == "svd":
            raise np.linalg.LinAlgError("Simulated singular matrix")
        return original_fit(self, x_data, y_data)

    monkeypatch.setattr(LinearDiscriminantAnalysis, "fit", flaky_fit)
    fallback_res = analyzer.linear_discriminant(matrix, labels, test_size=0.33, random_seed=7, shrinkage=False)
    assert fallback_res["shrinkage"] is True


def test_repeated_grouped_lda_never_leaks_groups_and_validates_inputs() -> None:
    analyzer = ComparativeAnalyzer()
    with pytest.raises(ValueError, match="four or more"):
        analyzer.repeated_grouped_discriminant([[1.0], [2.0], [3.0]], ["A", "B", "A"], ["g1", "g2", "g3"])
    with pytest.raises(ValueError, match="folds"):
        analyzer.repeated_grouped_discriminant(
            [[1.0], [2.0], [3.0], [4.0]], ["A", "A", "B", "B"], ["g1", "g2", "g3", "g4"], folds=1
        )

    pytest.importorskip("sklearn")
    with pytest.raises(ValueError, match="at least two classes"):
        analyzer.repeated_grouped_discriminant(
            [[1.0], [2.0], [3.0], [4.0]], ["A", "A", "A", "A"], ["g1", "g2", "g3", "g4"], folds=2
        )
    with pytest.raises(ValueError, match="distinct groups as folds"):
        analyzer.repeated_grouped_discriminant(
            [[1.0], [2.0], [3.0], [4.0]], ["A", "A", "B", "B"], ["g1", "g1", "g2", "g3"], folds=2
        )

    matrix = [[index, index % 3, index / 10] for index in range(24)]
    labels = ["A"] * 12 + ["B"] * 12
    groups = [f"A{index // 2}" for index in range(12)] + [f"B{index // 2}" for index in range(12)]
    result = analyzer.repeated_grouped_discriminant(matrix, labels, groups, folds=3, repeats=2)
    assert len(result["fold_results"]) == 6
    assert result["group_exclusive"] is True
    for fold in result["fold_results"]:
        assert not set(fold["train_groups"]) & set(fold["test_groups"])


def test_identify_optimal_codons_recovers_planted_codons_and_applies_bh_fdr() -> None:
    pytest.importorskip("scipy")
    from codonkit import CodonAnalyzer, SequenceRecord

    seq_analyzer = CodonAnalyzer()
    results = []

    # 4 strongly biased genes (lowest ENC): exclusively use GCC (Ala), CTG (Leu), TTC (Phe), AAG (Lys)
    high_bias_body = ("GCC" * 24) + ("CTG" * 36) + ("TTC" * 20) + ("AAG" * 20)
    for idx in range(4):
        rec = SequenceRecord(f"high_{idx}", "ATG" + high_bias_body + "TAA")
        res = seq_analyzer.analyze(rec)
        res.metrics["expression"] = 1000.0 - idx
        results.append(res)

    # 12 intermediate genes with moderate codon usage
    mid_body = ("GCC" * 14 + "GCT" * 6 + "GCA" * 2 + "GCG" * 2) + (
        "CTG" * 16 + "CTC" * 6 + "CTT" * 4 + "CTA" * 4 + "TTA" * 3 + "TTG" * 3
    ) + ("TTC" * 12 + "TTT" * 8) + ("AAG" * 12 + "AAA" * 8)
    for idx in range(12):
        rec = SequenceRecord(f"mid_{idx}", "ATG" + mid_body + "TAA")
        res = seq_analyzer.analyze(rec)
        res.metrics["expression"] = 100.0 - idx
        results.append(res)

    # 4 low-bias genes (highest ENC): exact uniform synonymous usage across Ala, Leu, Phe, Lys, Gly, Val
    # Cys (TGT/TGC) is intentionally absent across all genes to exercise zero-marginal Fisher handling
    low_bias_body = (
        ("GCA" * 6 + "GCC" * 6 + "GCG" * 6 + "GCT" * 6)
        + ("CTA" * 6 + "CTC" * 6 + "CTG" * 6 + "CTT" * 6 + "TTA" * 6 + "TTG" * 6)
        + ("TTC" * 10 + "TTT" * 10)
        + ("AAA" * 10 + "AAG" * 10)
        + ("GGA" * 4 + "GGC" * 4 + "GGG" * 4 + "GGT" * 4)
        + ("GTA" * 4 + "GTC" * 4 + "GTG" * 4 + "GTT" * 4)
    )
    for idx in range(4):
        rec = SequenceRecord(f"low_{idx}", "ATG" + low_bias_body + "TAA")
        res = seq_analyzer.analyze(rec)
        res.metrics["expression"] = 5.0 - idx
        results.append(res)

    comp = ComparativeAnalyzer()
    discovery = comp.identify_optimal_codons(
        results,
        score_key="enc",
        high_bias_low_value=True,
        quantile=0.20,
        alpha=0.05,
    )

    assert discovery["score_key"] == "enc"
    assert discovery["high_bias_low_value"] is True
    assert discovery["quantile"] == pytest.approx(0.20)
    assert discovery["alpha"] == pytest.approx(0.05)
    assert discovery["high_group_size"] == 4
    assert discovery["low_group_size"] == 4
    assert discovery["optimal_codons"] == ["AAG", "CTG", "GCC", "TTC"]
    assert len(discovery["codons"]) == 59  # 61 sense codons minus ATG (Met) and TGG (Trp)

    expected_keys = {
        "codon",
        "amino_acid",
        "count_high",
        "count_low",
        "rscu_high",
        "rscu_low",
        "delta_rscu",
        "odds_ratio",
        "p_value",
        "q_value",
        "optimal",
    }
    for row in discovery["codons"]:
        assert set(row.keys()) == expected_keys

    by_codon = {row["codon"]: row for row in discovery["codons"]}
    assert by_codon["GCC"]["rscu_high"] == pytest.approx(4.0)
    assert by_codon["GCC"]["rscu_low"] == pytest.approx(1.0)
    assert by_codon["GCC"]["delta_rscu"] == pytest.approx(3.0)
    assert by_codon["GCC"]["optimal"] is True

    # Non-preferred codons in the same families have negative delta_rscu and are NOT optimal even when q < alpha
    assert by_codon["GCT"]["delta_rscu"] < 0
    assert by_codon["GCT"]["q_value"] < 0.05
    assert by_codon["GCT"]["optimal"] is False

    # Absent Cys family (0 counts in both groups) yields p_value = 1.0 and NaN odds_ratio without warnings
    assert by_codon["TGC"]["count_high"] == 0
    assert by_codon["TGC"]["count_low"] == 0
    assert by_codon["TGC"]["p_value"] == 1.0
    assert math.isnan(by_codon["TGC"]["odds_ratio"])
    assert by_codon["TGC"]["optimal"] is False

    # Verify BH FDR adjustment matches adjust_bh across all 59 tested codons
    expected_q = comp.adjust_bh([row["p_value"] for row in discovery["codons"]])
    for row, q_val in zip(discovery["codons"], expected_q, strict=True):
        assert row["q_value"] == pytest.approx(q_val)

    # Verify descending ordering (high_bias_low_value=False) and filtering of non-finite metrics
    results[6].metrics["expression"] = float("nan")
    results[7].metrics["expression"] = None
    expr_discovery = comp.identify_optimal_codons(
        results,
        score_key="expression",
        high_bias_low_value=False,
        quantile=0.22,
        alpha=0.05,
    )
    assert expr_discovery["high_group_size"] == 4
    assert expr_discovery["low_group_size"] == 4
    assert expr_discovery["optimal_codons"] == ["AAG", "CTG", "GCC", "TTC"]


def test_identify_optimal_codons_validation_errors() -> None:
    from types import SimpleNamespace

    comp = ComparativeAnalyzer()
    valid_items = [
        SimpleNamespace(metrics={"enc": 30.0 + idx}, codon_counts={"GCC": 10, "GCT": 5})
        for idx in range(5)
    ]

    with pytest.raises(ValueError, match="quantile"):
        comp.identify_optimal_codons(valid_items, quantile=0.0)
    with pytest.raises(ValueError, match="quantile"):
        comp.identify_optimal_codons(valid_items, quantile=0.55)
    with pytest.raises(ValueError, match="alpha"):
        comp.identify_optimal_codons(valid_items, alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        comp.identify_optimal_codons(valid_items, alpha=1.0)

    insufficient = [
        SimpleNamespace(metrics={"enc": 25.0}, codon_counts={}),
        SimpleNamespace(metrics={"enc": 35.0}, codon_counts={}),
        SimpleNamespace(metrics={"enc": 45.0}, codon_counts={}),
        SimpleNamespace(metrics={"enc": float("nan")}, codon_counts={}),
        SimpleNamespace(metrics={"enc": float("inf")}, codon_counts={}),
        SimpleNamespace(metrics={"enc": None}, codon_counts={}),
        SimpleNamespace(metrics={}, codon_counts={}),
    ]
    with pytest.raises(ValueError, match="four"):
        comp.identify_optimal_codons(insufficient, score_key="enc")
