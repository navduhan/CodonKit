"""Tests for dependency-aware CodonKit visualization managers."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from codonkit import CodonAnalyzer, SequenceRecord
from codonkit.analyzer import AnalysisConfig
from codonkit.models import ValidationConfig
from codonkit.references import ReferenceManager, ReferenceProfile
from codonkit.visualization import PlotManager, PublicationPlotManager


def _sample_results(group_key: str = "genotype"):
    """Build four varied coding-sequence analysis results across two groups."""

    analyzer = CodonAnalyzer()
    sequences = [
        ("a1", "A", "GCT", "AAG", "TTC"),
        ("a2", "A", "GCC", "AAG", "TTT"),
        ("b1", "B", "GCA", "AAA", "TTC"),
        ("b2", "B", "GCG", "AAA", "TTT"),
    ]
    return [
        analyzer.analyze(
            SequenceRecord(
                identifier,
                "ATG" + first * 8 + second * 6 + third * 4 + "TAA",
                metadata={group_key: group},
            )
        )
        for identifier, group, first, second, third in sequences
    ]


def test_ordination_rejects_mismatched_metadata() -> None:
    """Grouped ordination requires one identifier and group per score."""

    manager = PublicationPlotManager()
    with pytest.raises(ValueError, match="equal non-zero lengths"):
        manager.ordination([[0.0, 1.0]], ["sample"], [])
    with pytest.raises(ValueError, match="at least two axes"):
        manager.ordination([[0.0]], ["sample"], ["A"])


def test_publication_save_rejects_nonfigure_formats() -> None:
    """Static publication export must not silently create unsupported files."""

    manager = PublicationPlotManager()
    with pytest.raises(ValueError, match="PNG, TIFF, PDF, or SVG"):
        manager.save(object(), Path("figure.html"))


def test_interactive_plot_is_self_contained_html(tmp_path: Path) -> None:
    """Optional interactivity must not require Kaleido, Chrome, or a CDN."""

    pytest.importorskip("plotly")
    result = CodonAnalyzer().analyze(SequenceRecord("sample", "ATGGCTTAA"))
    manager = PlotManager()
    destination = manager.save(manager.rscu_heatmap([result]), tmp_path / "rscu.html")
    content = destination.read_text(encoding="utf-8")
    assert "plotly.js" in content
    assert '<script src="https://cdn.plot.ly' not in content


def test_interactive_plot_methods_and_save_validation(tmp_path: Path) -> None:
    """PlotManager should build all interactive diagnostics, enforce HTML save, and respect genetic code."""

    pytest.importorskip("plotly")
    ref = ReferenceManager().get("uniform_standard")
    analyzer = CodonAnalyzer(reference=ref)
    results = [
        analyzer.analyze(SequenceRecord("s1", "ATG" + "GCT" * 32 + "TAA")),
        analyzer.analyze(SequenceRecord("s2", "ATG" + "GCC" * 32 + "TAA")),
    ]
    manager = PlotManager()
    enc_fig = manager.enc_gc3(results)
    cai_fig = manager.sliding_cai(results[0])
    neut_fig = manager.neutrality(results)
    pr2_fig = manager.parity_rule_2(results)
    assert len(enc_fig.data) == 2
    assert len(cai_fig.data) == 1
    assert len(neut_fig.data) == 2
    assert len(pr2_fig.data) >= 1

    with pytest.raises(ValueError, match="HTML"):
        manager.save(enc_fig, tmp_path / "enc.png")

    pytest.importorskip("Bio")
    mito_analyzer = CodonAnalyzer(config=AnalysisConfig(validation=ValidationConfig(genetic_code=2)))
    mito_result = mito_analyzer.analyze(SequenceRecord("mito", "ATG" + "TGA" * 6 + "GCT" * 6 + "TAA"))
    mito_heatmap = manager.rscu_heatmap([mito_result])
    x_codons = list(mito_heatmap.data[0].x)
    assert "TGA" in x_codons
    assert "AGA" not in x_codons
    assert "AGG" not in x_codons


@pytest.mark.parametrize(
    "method,kwargs",
    [
        ("rscu_profiles", {"group_key": "group"}),
        ("dinucleotide_profiles", {"group_key": "group"}),
        ("composition_overview", {"group_key": "group"}),
        ("codon_preference_upset", {"group_key": "group"}),
        ("dinucleotide_heatmap", {"group_key": "group"}),
        ("rscu_heatmap", {"group_key": "group"}),
        ("evolutionary_diagnostics", {"group_key": "group"}),
        ("rscu_similarity_heatmap", {"group_key": "group"}),
    ],
)
def test_publication_sequence_plots_reject_empty_results(method: str, kwargs: dict[str, str]) -> None:
    """Sequence-driven publication plots require at least one result."""

    with pytest.raises(ValueError, match="results must be non-empty"):
        getattr(PublicationPlotManager(), method)([], **kwargs)


def test_codon_preference_intersections_are_exact() -> None:
    """The UpSet data must distinguish shared and group-specific codons."""

    analyzer = CodonAnalyzer()
    results = [
        analyzer.analyze(
            SequenceRecord(
                "sample_a",
                "ATG" + "GCT" * 10 + "AAG" * 10 + "TAA",
                metadata={"genotype": "A"},
            )
        ),
        analyzer.analyze(
            SequenceRecord(
                "sample_b",
                "ATG" + "GCT" * 10 + "AAA" * 10 + "TAA",
                metadata={"genotype": "B"},
            )
        ),
    ]
    data = PublicationPlotManager().codon_preference_intersections(
        results,
        group_key="genotype",
    )
    intersections = {tuple(item["groups"]): set(item["codons"]) for item in data["intersections"]}
    assert intersections[("A", "B")] == {"GCT"}
    assert intersections[("A",)] == {"AAG"}
    assert intersections[("B",)] == {"AAA"}


def test_codon_preference_upset_saves_png(tmp_path: Path) -> None:
    """The dependency-light UpSet implementation must produce a real image."""

    plt = pytest.importorskip("matplotlib.pyplot")
    result = CodonAnalyzer().analyze(
        SequenceRecord(
            "sample",
            "ATG" + "GCT" * 10 + "TAA",
            metadata={"genotype": "A"},
        )
    )
    manager = PublicationPlotManager()
    figure = manager.codon_preference_upset([result], group_key="genotype")
    try:
        destination = manager.save(figure, tmp_path / "upset.png", dpi=72)
        assert destination.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        plt.close(figure)


def test_rscu_similarity_and_pca_visualizations() -> None:
    """Group similarity and PCA must accept structured analysis results."""

    plt = pytest.importorskip("matplotlib.pyplot")
    results = _sample_results("genotype")
    manager = PublicationPlotManager()
    similarity = manager.rscu_similarity_heatmap(results, group_key="genotype")
    pca = manager.rscu_pca_biplot(results, group_key="genotype")
    correlation = manager.metric_correlation_heatmap(results)
    try:
        assert similarity.axes
        assert pca.axes
        assert correlation.axes
        codon_labels = [
            text for text in pca.axes[0].texts if len(text.get_text()) == 3 and set(text.get_text()) <= set("ACGT")
        ]
        assert codon_labels
        pca.canvas.draw()
        renderer = pca.canvas.get_renderer()
        label_boxes = [text.get_window_extent(renderer=renderer) for text in codon_labels]
        assert not any(
            first.overlaps(second)
            for index, first in enumerate(label_boxes)
            for second in label_boxes[index + 1 :]
        )
        upper_limit = pca.axes[0].get_ylim()[1]
        assert max(text.get_position()[1] for text in codon_labels) < upper_limit
    finally:
        plt.close(similarity)
        plt.close(pca)
        plt.close(correlation)


def test_host_adaptation_landscape_requires_reference_and_plots_hosts() -> None:
    """The host landscape rejects missing hosts and renders multi-host panels when present."""

    plt = pytest.importorskip("matplotlib.pyplot")
    plain = CodonAnalyzer().analyze(SequenceRecord("sample", "ATGGCTTAA"))
    manager = PublicationPlotManager()
    with pytest.raises(ValueError, match="host reference"):
        manager.host_adaptation_landscape([plain], group_key="genotype")

    ref_manager = ReferenceManager()
    human_ref = ref_manager.get("uniform_standard")
    avian_counts = dict(human_ref.counts)
    avian_counts["GCT"] = 10.0
    avian_counts["AAG"] = 8.0
    avian_ref = ReferenceProfile(name="avian_test", counts=avian_counts, source="synthetic")
    analyzer = CodonAnalyzer(hosts={"Human": human_ref, "Avian": avian_ref})
    results = [
        analyzer.analyze(SequenceRecord("s1", "ATG" + "GCT" * 10 + "TAA", metadata={"host": "Duck"})),
        analyzer.analyze(SequenceRecord("s2", "ATG" + "GCC" * 10 + "TAA", metadata={"host": "Chicken"})),
    ]
    figure = manager.host_adaptation_landscape(results, group_key="host")
    try:
        titles = [axis.get_title() for axis in figure.axes if axis.get_visible()]
        assert titles == ["Avian", "Human"]
    finally:
        plt.close(figure)


def test_sliding_cai_uses_matplotlib_without_browser_stack() -> None:
    """Reference-dependent CAI profiles must remain available as static figures."""

    plt = pytest.importorskip("matplotlib.pyplot")
    analyzer = CodonAnalyzer(reference=ReferenceManager().get("uniform_standard"))
    result = analyzer.analyze(SequenceRecord("sample", "ATG" + "GCT" * 35 + "TAA"))
    figure = PublicationPlotManager().sliding_cai(result)
    try:
        assert figure.axes[0].get_xlabel() == "Starting codon"
    finally:
        plt.close(figure)


def test_publication_manager_does_not_mutate_global_rcparams(tmp_path: Path) -> None:
    """PublicationPlotManager must scope styling via rc_context without mutating global rcParams."""

    mpl = pytest.importorskip("matplotlib")
    plt = pytest.importorskip("matplotlib.pyplot")
    original_size = mpl.rcParams["font.size"]
    original_pdf_fonttype = mpl.rcParams["pdf.fonttype"]
    mpl.rcParams["font.size"] = 13.5
    mpl.rcParams["pdf.fonttype"] = 3
    try:
        snapshot = dict(mpl.rcParams)
        results = _sample_results("host")
        manager = PublicationPlotManager()
        figure = manager.rscu_heatmap(results, group_key="host")
        try:
            manager.save(figure, tmp_path / "rscu.png", dpi=72)
        finally:
            plt.close(figure)
        assert mpl.rcParams["font.size"] == 13.5
        assert mpl.rcParams["pdf.fonttype"] == 3
        assert dict(mpl.rcParams) == snapshot
    finally:
        mpl.rcParams["font.size"] = original_size
        mpl.rcParams["pdf.fonttype"] = original_pdf_fonttype


def test_group_labels_dinucleotide_none_safety_and_genetic_code_2() -> None:
    """Dynamic group_key labels, None dinucleotide guards, and genetic code 2 codons must work cleanly."""

    plt = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("Bio")
    manager = PublicationPlotManager()
    assert manager._format_group_label("genotype") == "Genotype"
    assert manager._format_group_label("host") == "Host"
    assert manager._format_group_label("host_species") == "Host Species"
    assert manager._format_group_label("") == "Group"

    results = _sample_results("host")
    for result in results:
        if result.metadata["host"] == "A":
            result.dinucleotide_odds["CG"] = None

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        dn_heat = manager.dinucleotide_heatmap(results, group_key="host")
        dn_prof = manager.dinucleotide_profiles(results, group_key="host")
    rscu_heat = manager.rscu_heatmap(results, group_key="host")
    comp_fig = manager.composition_overview(results, group_key="host")
    evo_fig = manager.evolutionary_diagnostics(results, group_key="host")
    try:
        assert dn_heat.axes[0].get_ylabel() == "Host"
        assert rscu_heat.axes[0].get_ylabel() == "Host"
        assert comp_fig.axes[3].get_xlabel() == "Host"
        assert dn_prof.axes[0].get_xlabel() == "Dinucleotide"
        assert len(evo_fig.axes) == 3
    finally:
        for fig in (dn_heat, dn_prof, rscu_heat, comp_fig, evo_fig):
            plt.close(fig)

    mito_analyzer = CodonAnalyzer(config=AnalysisConfig(validation=ValidationConfig(genetic_code=2)))
    mito_results = [
        mito_analyzer.analyze(
            SequenceRecord("m1", "ATG" + "TGA" * 6 + "GCT" * 6 + "TAA", metadata={"host": "Mammal"})
        ),
        mito_analyzer.analyze(
            SequenceRecord("m2", "ATG" + "TGG" * 6 + "GCC" * 6 + "TAA", metadata={"host": "Bird"})
        ),
    ]
    mito_profiles = manager.rscu_profiles(mito_results, group_key="host")
    mito_sim = manager.rscu_similarity_heatmap(mito_results, group_key="host")
    try:
        assert mito_profiles.axes[0].get_title(loc="left").startswith("Host ")
        tick_codons = [tick.get_text() for tick in mito_profiles.axes[-1].get_xticklabels()]
        assert "TGA" in tick_codons
        assert "AGA" not in tick_codons
        assert "AGG" not in tick_codons
        assert mito_sim.axes
    finally:
        plt.close(mito_profiles)
        plt.close(mito_sim)


def test_ordination_metric_panels_lda_host_adaptation_bland_altman_and_cv() -> None:
    """Exercise remaining PublicationPlotManager panels and configurable group labels."""

    plt = pytest.importorskip("matplotlib.pyplot")
    manager = PublicationPlotManager()

    ord_fig = manager.ordination(
        [[0.1, 0.2], [0.2, 0.3], [-0.2, -0.1], [-0.3, -0.2]],
        ["s1", "s2", "s3", "s4"],
        ["Human", "Human", "Swine", "Swine"],
        group_label="Host",
    )
    rows = [
        {"host_lineage": "Avian", "host": "Chicken", "enc": 52.0, "gc3": 0.45, "cai": 0.74, "rcdi": 1.12},
        {"host_lineage": "Avian", "host": "Duck", "enc": 50.5, "gc3": 0.47, "cai": 0.76, "rcdi": 1.09},
        {"host_lineage": "Mammal", "host": "Chicken", "enc": 48.0, "gc3": 0.52, "cai": 0.68, "rcdi": 1.25},
        {"host_lineage": "Mammal", "host": "Duck", "enc": 49.0, "gc3": 0.50, "cai": 0.70, "rcdi": 1.21},
    ]
    panels_fig = manager.metric_panels(rows, metrics=["enc", "gc3", "cai"], group="host_lineage", columns=2)
    lda_fig = manager.lda_evaluation(
        {
            "classes": ["Avian", "Mammal"],
            "projection": [[-1.2], [-0.9], [1.1], [1.3]],
            "confusion_matrix": [[2, 0], [0, 2]],
            "accuracy": 1.0,
        },
        ["Avian", "Avian", "Mammal", "Mammal"],
        group_label="Host",
    )
    host_fig = manager.host_adaptation(
        rows,
        metrics=["cai", "rcdi"],
        group_key="host_lineage",
        host_key="host",
    )
    ba_fig = manager.bland_altman_validation(
        [
            {"metric": "CAI", "reference": [0.60, 0.70, 0.80, 0.75], "tool": [0.601, 0.699, 0.802, 0.749]},
            {"metric": "ENC", "reference": [45.0, 50.0, 55.0, 52.0], "tool": [45.1, 49.9, 55.0, 52.1]},
            {"metric": "GC3s", "reference": [0.40, 0.50, 0.60, 0.55], "tool": [0.40, 0.50, 0.60, 0.55]},
        ]
    )
    cv_fig = manager.repeated_cv_distribution(
        {
            "folds": 2,
            "repeats": 2,
            "fold_results": [
                {"accuracy": 0.90, "balanced_accuracy": 0.89, "macro_f1": 0.88},
                {"accuracy": 0.95, "balanced_accuracy": 0.94, "macro_f1": 0.93},
            ],
            "summary": {
                "accuracy": {"mean": 0.925, "sd": 0.025},
                "balanced_accuracy": {"mean": 0.915, "sd": 0.025},
                "macro_f1": {"mean": 0.905, "sd": 0.025},
            },
        }
    )
    try:
        assert ord_fig.axes[0].get_legend().get_title().get_text() == "Host"
        assert not panels_fig.axes[3].get_visible()
        assert lda_fig.axes[0].get_legend().get_title().get_text() == "Host"
        assert lda_fig.axes[1].get_xlabel() == "Predicted host"
        assert lda_fig.axes[1].get_ylabel() == "True host"
        assert host_fig.axes[0].get_legend().get_title().get_text() == "Host Lineage"
        assert not ba_fig.axes[3].get_visible()
        assert cv_fig.axes[0].get_ylabel() == "Held-Out Performance (%)"
    finally:
        for fig in (ord_fig, panels_fig, lda_fig, host_fig, ba_fig, cv_fig):
            plt.close(fig)

    with pytest.raises(ValueError, match="at least three"):
        manager.bland_altman_validation([{"metric": "CAI", "reference": [0.5, 0.6], "tool": [0.5, 0.6]}])
    with pytest.raises(ValueError, match="fold_results"):
        manager.repeated_cv_distribution({"fold_results": []})


def test_coa_biplot_static_and_interactive(tmp_path: Path) -> None:
    """Static and interactive correspondence-analysis biplots should render non-overlapping codon labels."""

    plt = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("numpy")
    results = _sample_results("genotype")
    pub = PublicationPlotManager()

    with pytest.raises(ValueError, match="at least three"):
        pub.coa_biplot(results[:2])
    with pytest.raises(ValueError, match="positive"):
        pub.coa_biplot(results, max_codons=0)

    identical = [
        CodonAnalyzer().analyze(SequenceRecord(f"id_{i}", "ATG" + "GCT" * 10 + "TAA", metadata={"genotype": "A"}))
        for i in range(3)
    ]
    with pytest.raises(ValueError, match="variation"):
        pub.coa_biplot(identical)

    fig = pub.coa_biplot(results, group_key="genotype", max_codons=8)
    try:
        ax = fig.axes[0]
        assert "inertia)" in ax.get_xlabel()
        assert "inertia)" in ax.get_ylabel()
        codon_texts = [t for t in ax.texts if len(t.get_text()) == 3 and set(t.get_text()) <= set("ACGT")]
        assert len(codon_texts) == 8
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [t.get_window_extent(renderer=renderer) for t in codon_texts]
        assert not any(
            first.overlaps(second)
            for idx, first in enumerate(boxes)
            for second in boxes[idx + 1 :]
        )
        out_png = pub.save(fig, tmp_path / "coa.png", dpi=72)
        assert out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        plt.close(fig)

    pytest.importorskip("plotly")
    interactive = PlotManager()
    with pytest.raises(ValueError, match="at least three"):
        interactive.coa_biplot(results[:2])
    html_fig = interactive.coa_biplot(results, group_key="genotype")
    html_path = interactive.save(html_fig, tmp_path / "coa.html")
    assert "Correspondence Analysis" in html_path.read_text(encoding="utf-8")


def test_rscu_clustermap_and_scipy_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """RSCU clustermap should render dendrograms, group strip, right sequence IDs, and guard SciPy."""

    import builtins

    from codonkit.exceptions import OptionalDependencyError

    plt = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("scipy")
    results = _sample_results("genotype")
    pub = PublicationPlotManager()

    with pytest.raises(ValueError, match="at least two"):
        pub.rscu_clustermap(results[:1])

    fig = pub.rscu_clustermap(results, group_key="genotype")
    try:
        assert len(fig.axes) >= 5
        out_png = pub.save(fig, tmp_path / "clustermap.png", dpi=72)
        assert out_png.exists() and out_png.stat().st_size > 0
    finally:
        plt.close(fig)

    # Zero-distance sequences should also render without singular-limit warnings
    twin = [
        CodonAnalyzer().analyze(SequenceRecord("t1", "ATG" + "GCT" * 8 + "TAA", metadata={"genotype": "A"})),
        CodonAnalyzer().analyze(SequenceRecord("t2", "ATG" + "GCT" * 8 + "TAA", metadata={"genotype": "B"})),
    ]
    twin_fig = pub.rscu_clustermap(twin, group_key="genotype")
    plt.close(twin_fig)

    real_import = builtins.__import__

    def block_scipy(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("scipy"):
            raise ImportError("no scipy")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", block_scipy)
    with pytest.raises(OptionalDependencyError, match="SciPy"):
        pub.rscu_clustermap(results)


def test_positional_dinucleotides_fallback_and_null_band(tmp_path: Path) -> None:
    """Positional dinucleotides should support self-contained fallback, null bands, and missing sequences."""

    plt = pytest.importorskip("matplotlib.pyplot")
    results = _sample_results("genotype")
    pub = PublicationPlotManager()

    with pytest.raises(ValueError, match="non-empty"):
        pub.positional_dinucleotides([])
    with pytest.raises(ValueError, match="valid two-letter"):
        pub.positional_dinucleotides(results, pairs=("XYZ",))

    null_summary = {
        "CG": {"ci_low": 0.85, "ci_high": 1.12},
        "TA": {"ci_low": 0.88, "ci_high": 1.10},
    }
    fig_2x2 = pub.positional_dinucleotides(
        results,
        group_key="genotype",
        pairs=("CG", "TA", "TG", "CA"),
        null_summary=null_summary,
    )
    fig_1x2 = pub.positional_dinucleotides(results, group_key="genotype", pairs=("CG", "TA"))
    try:
        assert len([ax for ax in fig_2x2.axes if ax.get_visible()]) == 4
        assert len([ax for ax in fig_1x2.axes if ax.get_visible()]) == 2
        out_png = pub.save(fig_2x2, tmp_path / "pos_dinuc.png", dpi=72)
        assert out_png.exists()
    finally:
        plt.close(fig_2x2)
        plt.close(fig_1x2)

    # Fallback when normalized_sequence is empty on older/serialized mock results
    stripped = _sample_results("genotype")
    for item in stripped:
        item.validation.normalized_sequence = ""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fallback_fig = pub.positional_dinucleotides(stripped, group_key="genotype", pairs=("CG", "TA"))
    plt.close(fallback_fig)


def test_metagene_ramp_optimal_volcano_and_optimization_summary(tmp_path: Path) -> None:
    """Metagene ramp, optimal-codon volcano, and optimization summary should render cleanly."""

    from codonkit.optimizer import CodonOptimizer, OptimizationConfig

    plt = pytest.importorskip("matplotlib.pyplot")
    pub = PublicationPlotManager()

    # 1. Metagene ramp
    plain_results = _sample_results("genotype")
    with pytest.raises(ValueError, match="sliding_windows"):
        pub.metagene_ramp(plain_results)
    with pytest.raises(ValueError, match="positive"):
        pub.metagene_ramp(plain_results, max_codons=0)

    ref = ReferenceManager().get("uniform_standard")
    ref_analyzer = CodonAnalyzer(
        config=AnalysisConfig(sliding_window=8, sliding_step=1),
        reference=ref,
    )
    ramp_results = [
        ref_analyzer.analyze(
            SequenceRecord(
                f"gene_{idx}",
                "ATG" + ("GCT" if idx % 2 == 0 else "GCC") * 12 + "AAG" * 8 + "TAA",
                metadata={"genotype": "G1" if idx < 2 else "G2"},
            )
        )
        for idx in range(4)
    ]
    ramp_fig = pub.metagene_ramp(ramp_results, group_key="genotype", max_codons=25, window_key="cai")
    try:
        assert ramp_fig.axes[0].get_ylabel() == "CAI"
        assert pub.save(ramp_fig, tmp_path / "ramp.png", dpi=72).exists()
    finally:
        plt.close(ramp_fig)

    # 2. Optimal codon volcano
    with pytest.raises(ValueError, match="non-empty"):
        pub.optimal_codon_volcano({"codons": []})
    with pytest.raises(ValueError, match="alpha"):
        pub.optimal_codon_volcano(
            {"alpha": 1.5, "codons": [{"codon": "GCC", "delta_rscu": 0.5, "q_value": 0.01, "optimal": True}]}
        )

    volcano_input = {
        "alpha": 0.05,
        "codons": [
            {"codon": "GCC", "delta_rscu": 0.72, "q_value": 0.0004, "optimal": True},
            {"codon": "AAG", "delta_rscu": 0.58, "q_value": 0.003, "optimal": True},
            {"codon": "GCT", "delta_rscu": -0.45, "q_value": 0.02, "optimal": False},
            {"codon": "AAA", "delta_rscu": -0.52, "q_value": 0.004, "optimal": False},
            {"codon": "TTC", "delta_rscu": 0.15, "q_value": 0.40, "optimal": False},
        ],
    }
    volcano_fig = pub.optimal_codon_volcano(volcano_input)
    try:
        labels = {txt.get_text() for txt in volcano_fig.axes[0].texts}
        assert {"GCC", "AAG"} <= labels
        assert pub.save(volcano_fig, tmp_path / "volcano.png", dpi=72).exists()
    finally:
        plt.close(volcano_fig)

    # 3. Optimization summary (static + interactive)
    skewed_counts = dict(ref.counts)
    skewed_counts["GCC"] = 20.0
    skewed_counts["AAG"] = 18.0
    skewed_counts["TTC"] = 15.0
    opt_result = CodonOptimizer(skewed_counts).optimize(
        "ATG" + "GCT" * 8 + "AAA" * 6 + "TTT" * 5 + "TAA",
        OptimizationConfig(candidates=4, iterations=60, seed=11, target_gc=0.55),
    )
    with pytest.raises(ValueError, match="window"):
        pub.optimization_summary(opt_result, window=0)
    with pytest.raises(ValueError, match="candidate"):
        pub.optimization_summary(object())

    opt_fig = pub.optimization_summary(opt_result, window=6)
    try:
        assert len(opt_fig.axes) == 3
        assert pub.save(opt_fig, tmp_path / "opt_summary.png", dpi=72).exists()
    finally:
        plt.close(opt_fig)

    pytest.importorskip("plotly")
    interactive = PlotManager()
    with pytest.raises(ValueError, match="candidate"):
        interactive.optimization_summary(object())
    opt_html_fig = interactive.optimization_summary(opt_result)
    opt_html = interactive.save(opt_html_fig, tmp_path / "opt_summary.html")
    assert "Candidate Trade-offs" in opt_html.read_text(encoding="utf-8")


def test_ete3_tree_with_heatmap_standardized_and_raw(tmp_path: Path) -> None:
    """ETE3TreePlotter.tree_with_heatmap should align tree leaves and trait columns cleanly."""

    from codonkit.phylo_visualization import ETE3TreePlotter
    from codonkit.phylogenetics import TemporalAnalyzer

    try:
        ETE3TreePlotter._import_ete3()
    except (ImportError, ModuleNotFoundError):
        pytest.skip("ete3 is not installed")
    mpl = pytest.importorskip("matplotlib")
    plt = pytest.importorskip("matplotlib.pyplot")

    results = _sample_results("genotype")
    newick = "((a1:0.05,a2:0.08)96:0.04,(b1:0.07,b2:0.11)91:0.05);"
    groups = {"a1": "A", "a2": "A", "b1": "B", "b2": "B"}
    plotter = ETE3TreePlotter()

    with pytest.raises(ValueError, match="At least one metric"):
        plotter.tree_with_heatmap(newick, results, metrics=())
    with pytest.raises(ValueError, match="At least two tree leaves"):
        plotter.tree_with_heatmap(newick, results[:1])

    original_font_size = mpl.rcParams["font.size"]
    mpl.rcParams["font.size"] = 12.5
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            std_fig = plotter.tree_with_heatmap(newick, results, groups=groups, standardize=True)
            raw_fig = plotter.tree_with_heatmap(
                "(((a1:0.05,a2:0.08):0.04,b1:0.07):0.02,unmatched_tip:0.09);",
                results[:3],
                groups=groups,
                standardize=False,
            )
        try:
            assert len(std_fig.axes) >= 2
            assert len(raw_fig.axes) >= 2
            saved = plotter.save(std_fig, tmp_path / "tree_heatmap.png", dpi=72)
            assert saved.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        finally:
            plt.close(std_fig)
            plt.close(raw_fig)
        assert mpl.rcParams["font.size"] == 12.5
    finally:
        mpl.rcParams["font.size"] = original_font_size

    pytest.importorskip("scipy")
    dates = {"a1": 2019.0, "a2": 2020.0, "b1": 2021.5, "b2": 2023.0}
    temporal = TemporalAnalyzer()
    signal = temporal.temporal_signal(newick, dates, optimize_root=True)
    dated = temporal.date_tree(newick, signal)
    dated_fig = plotter.tree_with_heatmap(dated, results, groups=groups, time_scaled=True)
    try:
        assert dated_fig.axes[0].get_xlabel() == "Calendar year"
    finally:
        plt.close(dated_fig)
