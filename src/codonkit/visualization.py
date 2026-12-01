"""
CodonKit Publication Plots

This module creates optional self-contained interactive Plotly figures and
publication-ready static Matplotlib figures for RSCU heatmaps, ENC-GC3
diagnostics, neutrality and PR2 plots, group distributions, ordinations,
dinucleotide profiles, correlation matrices, PCA, preferred-codon
intersections, host-adaptation landscapes, and sliding-window CAI profiles.

Classes:
    - PlotManager: Optional self-contained interactive HTML figures.
    - PublicationPlotManager: Colorblind-safe static scientific figures.

:Created: July 20, 2026
:Updated: July 20, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .exceptions import OptionalDependencyError
from .genetic_code import GeneticCode
from .models import AnalysisResult


def _resolve_genetic_code(results: list[AnalysisResult]) -> GeneticCode:
    """Resolve the NCBI genetic code used by the supplied analysis results."""

    table_id = results[0].validation.genetic_code if results else 1
    return GeneticCode.from_ncbi(table_id)


def _degenerate_codons(code: GeneticCode) -> list[str]:
    """Return sorted sense codons belonging to degenerate amino-acid families."""

    return sorted(
        codon
        for amino_acid, family in code.synonymous_codons.items()
        if amino_acid != "*" and len(family) > 1
        for codon in family
    )


def _sense_codons_from_sequence(sequence: str, code: GeneticCode, *, frame: int = 0) -> list[str]:
    """Extract unambiguous sense codons in frame without crossing stop codons."""

    raw = "".join(sequence.upper().replace("U", "T").split())
    framed = raw[max(0, frame) :]
    codons = [framed[index : index + 3] for index in range(0, len(framed) - 2, 3)]
    return [codon for codon in codons if set(codon) <= set("ACGT") and code.translate(codon) not in {None, "*"}]


def _sliding_gc_percent(codons: Sequence[str], window: int) -> tuple[list[int], list[float]]:
    """Compute sliding-window GC percentage across contiguous sense codons."""

    if not codons:
        return [1], [0.0]
    effective = min(window, len(codons))
    starts: list[int] = []
    percentages: list[float] = []
    for start in range(0, len(codons) - effective + 1):
        chunk = "".join(codons[start : start + effective])
        gc_pct = 100.0 * sum(base in {"G", "C"} for base in chunk) / len(chunk) if chunk else 0.0
        starts.append(start + 1)
        percentages.append(gc_pct)
    return starts, percentages


def _optimization_wildtype_metrics(opt_result: Any) -> tuple[list[str], dict[str, float]]:
    """Compute wild-type coding codons and comparable composition/adaptation metrics."""

    from .metrics.adaptation import AdaptationMetrics
    from .metrics.composition import CompositionMetrics

    genetic_code_id = int(getattr(opt_result, "genetic_code", 1))
    code = GeneticCode.from_ncbi(genetic_code_id)
    source_sequence = str(getattr(opt_result, "source_sequence", ""))
    wt_codons = _sense_codons_from_sequence(source_sequence, code)
    wt_coding = "".join(wt_codons)
    comp = CompositionMetrics()
    wt_gc = comp.gc_metrics(wt_coding, genetic_code=code)["gc"] if wt_coding else 0.0
    wt_cpg = comp.representation(wt_coding, "CG") if wt_coding else 0.0
    wt_upa = comp.representation(wt_coding, "TA") if wt_coding else 0.0

    source_cai = getattr(opt_result, "source_cai", None)
    source_metrics = getattr(opt_result, "source_metrics", None)
    candidates = list(getattr(opt_result, "candidates", []))
    wt_cai: float | None = None
    if isinstance(source_cai, (int, float)) and math.isfinite(float(source_cai)):
        wt_cai = float(source_cai)
    elif isinstance(source_metrics, Mapping) and isinstance(source_metrics.get("cai"), (int, float)):
        wt_cai = float(source_metrics["cai"])
    else:
        for cand in candidates:
            cand_codons = _sense_codons_from_sequence(str(cand.sequence), code)
            if cand_codons == wt_codons:
                wt_cai = float(cand.cai)
                break
    if wt_cai is None:
        adaptation = AdaptationMetrics(code)
        ref_counts = getattr(opt_result, "reference_counts", None)
        if isinstance(ref_counts, Mapping) and ref_counts:
            weights = adaptation.weights_from_counts(ref_counts)
            wt_cai = adaptation.cai(wt_codons, weights) if wt_codons else 0.0
        elif wt_codons and candidates:
            pooled: dict[str, float] = {
                codon: 0.05 for codon, aa in code.forward_table.items() if aa != "*"
            }
            for cand in candidates:
                cand_weight = max(float(cand.cai), 0.05)
                for codon in _sense_codons_from_sequence(str(cand.sequence), code):
                    pooled[codon] = pooled.get(codon, 0.0) + cand_weight
            weights = adaptation.weights_from_counts(pooled)
            wt_cai = adaptation.cai(wt_codons, weights)
        else:
            wt_cai = 0.0
    return wt_codons, {"cai": wt_cai, "gc": wt_gc, "cpg": wt_cpg, "upa": wt_upa}


def _lookup_positional_map(
    pos_map: Mapping[str, Any], pair: str
) -> dict[str, float | None] | None:
    """Extract positional O/E values from either position-keyed or pair-keyed mappings."""

    if not pos_map:
        return None
    position_aliases = {
        "overall": ("overall", "all", "total"),
        "pos12": ("pos12", "pos_1_2", "1_2", "1-2", "p12"),
        "pos23": ("pos23", "pos_2_3", "2_3", "2-3", "p23"),
        "bridge": ("bridge", "pos31", "pos_3_1", "3_1", "3-1", "bridge_3_1", "p31"),
    }
    if pair in pos_map and isinstance(pos_map[pair], Mapping):
        inner = pos_map[pair]
        extracted: dict[str, float | None] = {}
        for canonical, aliases in position_aliases.items():
            val: float | None = None
            for alias in aliases:
                if alias in inner and inner[alias] is not None:
                    val = float(inner[alias])
                    break
            extracted[canonical] = val
        return extracted

    found_any = False
    by_category: dict[str, float | None] = {}
    for canonical, aliases in position_aliases.items():
        val = None
        for alias in aliases:
            sub = pos_map.get(alias)
            if isinstance(sub, Mapping):
                found_any = True
                raw_val = sub.get(pair)
                val = float(raw_val) if raw_val is not None else None
                break
        by_category[canonical] = val
    return by_category if found_any else None


def _extract_positional_dinucleotide_oe(result: AnalysisResult, pair: str) -> dict[str, float | None]:
    """Return Overall, Pos 1-2, Pos 2-3, and Pos 3-1 (bridge) O/E with self-contained fallback."""

    from .metrics.composition import CompositionMetrics

    pos_odds = getattr(result, "positional_dinucleotide_odds", None)
    if isinstance(pos_odds, Mapping) and pos_odds:
        parsed = _lookup_positional_map(pos_odds, pair)
        if parsed is not None:
            if parsed["overall"] is None and pair in result.dinucleotide_odds:
                raw_overall = result.dinucleotide_odds.get(pair)
                parsed["overall"] = float(raw_overall) if raw_overall is not None else None
            return parsed

    overall_raw = result.dinucleotide_odds.get(pair)
    overall_val = float(overall_raw) if overall_raw is not None else None
    seq = result.validation.normalized_sequence
    if not seq:
        return {"overall": overall_val, "pos12": None, "pos23": None, "bridge": None}

    code = GeneticCode.from_ncbi(result.validation.genetic_code)
    codons = _sense_codons_from_sequence(seq, code, frame=result.validation.reading_frame)
    if not codons:
        return {"overall": overall_val, "pos12": None, "pos23": None, "bridge": None}

    comp = CompositionMetrics()
    pos_fn = getattr(comp, "positional_dinucleotide_odds", None)
    if callable(pos_fn):
        computed = pos_fn("".join(codons))
        if isinstance(computed, Mapping):
            parsed_comp = _lookup_positional_map(computed, pair)
            if parsed_comp is not None:
                if pair in result.dinucleotide_odds:
                    parsed_comp["overall"] = overall_val
                return parsed_comp

    n_codons = len(codons)
    p1 = Counter(c[0] for c in codons)
    p2 = Counter(c[1] for c in codons)
    p3 = Counter(c[2] for c in codons)
    obs12 = sum(c[0] == pair[0] and c[1] == pair[1] for c in codons) / n_codons
    exp12 = (p1[pair[0]] / n_codons) * (p2[pair[1]] / n_codons)
    pos12 = obs12 / exp12 if exp12 > 0 else None

    obs23 = sum(c[1] == pair[0] and c[2] == pair[1] for c in codons) / n_codons
    exp23 = (p2[pair[0]] / n_codons) * (p3[pair[1]] / n_codons)
    pos23 = obs23 / exp23 if exp23 > 0 else None

    bridge: float | None = None
    if n_codons >= 2:
        n_bridges = n_codons - 1
        left3 = Counter(codons[idx][2] for idx in range(n_bridges))
        right1 = Counter(codons[idx + 1][0] for idx in range(n_bridges))
        obs31 = sum(codons[idx][2] == pair[0] and codons[idx + 1][0] == pair[1] for idx in range(n_bridges)) / n_bridges
        exp31 = (left3[pair[0]] / n_bridges) * (right1[pair[1]] / n_bridges)
        bridge = obs31 / exp31 if exp31 > 0 else None

    return {"overall": overall_val, "pos12": pos12, "pos23": pos23, "bridge": bridge}


def _format_group_label(group_key: str) -> str:
    """Format a metadata field name into a clean plot axis or legend label."""

    cleaned = group_key.strip()
    if not cleaned:
        return "Group"
    if cleaned.lower() == "genotype":
        return "Genotype"
    return cleaned.replace("_", " ").title()


class PlotManager:
    """Build optional interactive Plotly figures for self-contained HTML."""

    _resolve_genetic_code = staticmethod(_resolve_genetic_code)

    def _plotly(self) -> tuple[Any, Any]:
        """Import Plotly lazily so static workflows remain dependency-light."""

        try:
            import plotly.express as px
            import plotly.graph_objects as go
        except ImportError as exc:
            raise OptionalDependencyError(
                "Interactive HTML plots require CodonKit[interactive]."
            ) from exc
        return px, go

    def rscu_heatmap(self, results: list[AnalysisResult]) -> Any:
        """Create an interactive sequence-by-codon RSCU heatmap."""

        _, go = self._plotly()
        code = self._resolve_genetic_code(results)
        codons = sorted(
            codon
            for amino_acid, family in code.synonymous_codons.items()
            if amino_acid != "*" and len(family) > 1
            for codon in family
        )
        return go.Figure(
            data=go.Heatmap(
                z=[[result.rscu.get(codon, 0.0) for codon in codons] for result in results],
                x=codons,
                y=[result.identifier for result in results],
                colorscale="Viridis",
            )
        ).update_layout(title="Relative Synonymous Codon Usage", xaxis_title="Codon", yaxis_title="Sequence")

    def enc_gc3(self, results: list[AnalysisResult]) -> Any:
        """Create interactive observed ENC versus GC3 and expectation traces."""

        _, go = self._plotly()
        from .metrics.evolutionary import EvolutionaryMetrics

        grid = [index / 100 for index in range(101)]
        figure = go.Figure()
        figure.add_scatter(
            x=[result.metrics["gc3"] for result in results],
            y=[result.metrics["enc"] for result in results],
            mode="markers+text",
            text=[result.identifier for result in results],
            name="Observed",
        )
        figure.add_scatter(
            x=grid,
            y=[EvolutionaryMetrics.expected_enc(value) for value in grid],
            mode="lines",
            name="Mutation-only expectation",
        )
        return figure.update_layout(title="ENC-GC3 Plot", xaxis_title="GC3", yaxis_title="Effective Number of Codons")

    def sliding_cai(self, result: AnalysisResult) -> Any:
        """Create an interactive sliding-window CAI line profile."""

        _, go = self._plotly()
        values = result.sliding_windows.get("cai", [])
        return go.Figure(
            data=go.Scatter(
                x=[item["start_codon"] for item in values],
                y=[item["cai"] for item in values],
                mode="lines",
            )
        ).update_layout(
            title=f"Sliding-window CAI: {result.identifier}",
            xaxis_title="Starting codon",
            yaxis_title="CAI",
        )

    def neutrality(self, results: list[AnalysisResult]) -> Any:
        """Create an interactive GC12-versus-GC3 neutrality scatter."""

        px, _ = self._plotly()
        from .metrics.evolutionary import EvolutionaryMetrics

        rows = [
            {
                "identifier": result.identifier,
                "GC3": result.metrics["gc3"],
                "GC12": (result.metrics["gc1"] + result.metrics["gc2"]) / 2,
            }
            for result in results
        ]
        figure = px.scatter(rows, x="GC3", y="GC12", text="identifier", title="Neutrality Plot")
        if len(results) >= 2 and len({row["GC3"] for row in rows}) > 1:
            regression = EvolutionaryMetrics.neutrality(
                [result.metrics["gc1"] for result in results],
                [result.metrics["gc2"] for result in results],
                [result.metrics["gc3"] for result in results],
            )
            minimum = min(row["GC3"] for row in rows)
            maximum = max(row["GC3"] for row in rows)
            figure.add_scatter(
                x=[minimum, maximum],
                y=[
                    regression["intercept"] + regression["slope"] * minimum,
                    regression["intercept"] + regression["slope"] * maximum,
                ],
                mode="lines",
                name=f"Linear fit (R²={regression['r_squared']:.3f})",
            )
        return figure

    def parity_rule_2(self, results: list[AnalysisResult]) -> Any:
        """Create an interactive PR2 plot with equal-bias references."""

        px, _ = self._plotly()
        rows = [
            {
                "identifier": result.identifier,
                "A3/(A3+T3)": result.metrics["at_bias"],
                "G3/(G3+C3)": result.metrics["gc_bias"],
            }
            for result in results
        ]
        figure = px.scatter(
            rows,
            x="A3/(A3+T3)",
            y="G3/(G3+C3)",
            text="identifier",
            title="Parity Rule 2 Plot",
        )
        figure.add_hline(y=0.5, line_dash="dash")
        figure.add_vline(x=0.5, line_dash="dash")
        return figure

    def coa_biplot(self, results: list[AnalysisResult], *, group_key: str = "genotype") -> Any:
        """Create an interactive correspondence-analysis biplot of 59-codon RSCU."""

        if len(results) < 3:
            raise ValueError("Correspondence analysis requires at least three sequences.")
        _, go = self._plotly()
        from .comparative import ComparativeAnalyzer

        code = self._resolve_genetic_code(results)
        codons = _degenerate_codons(code)
        matrix = [[max(0.0, float(result.rscu.get(codon, 0.0))) for codon in codons] for result in results]
        coa = ComparativeAnalyzer().correspondence_analysis(matrix, components=2)
        row_coords = coa["row_coordinates"]
        col_coords = coa["column_coordinates"]
        explained = coa["explained_inertia"]
        if any(len(coord) < 2 for coord in row_coords) or any(len(coord) < 2 for coord in col_coords):
            raise ValueError("Correspondence analysis could not estimate two axes.")
        sample_radius = max((max(abs(coord[0]), abs(coord[1])) for coord in row_coords), default=0.0)
        if sample_radius < 1e-12:
            raise ValueError("Correspondence analysis requires synonymous codon variation across sequences.")

        palette = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
        base_colors = {"A": "#E69F00", "C": "#0072B2", "G": "#009E73", "T": "#CC79A7"}
        figure = go.Figure()
        groups = sorted({str(result.metadata.get(group_key, "Unknown")) for result in results})
        for idx, group in enumerate(groups):
            selected = [
                pos for pos, res in enumerate(results) if str(res.metadata.get(group_key, "Unknown")) == group
            ]
            figure.add_scatter(
                x=[row_coords[pos][0] for pos in selected],
                y=[row_coords[pos][1] for pos in selected],
                mode="markers",
                text=[results[pos].identifier for pos in selected],
                hovertemplate="%{text}<br>Axis 1: %{x:.3f}<br>Axis 2: %{y:.3f}<extra>" + group + "</extra>",
                marker={"size": 9, "color": palette[idx % len(palette)]},
                name=f"{group} (n={len(selected)})",
            )

        strengths = [math.hypot(coord[0], coord[1]) for coord in col_coords]
        ranked = sorted(range(len(codons)), key=lambda idx: strengths[idx])[-min(12, len(codons)) :]
        max_strength = max((strengths[idx] for idx in ranked), default=1.0) or 1.0
        scale = 0.78 * sample_radius / max_strength
        for base in ("A", "C", "G", "T"):
            base_indices = [idx for idx in ranked if codons[idx][2] == base]
            if not base_indices:
                continue
            figure.add_scatter(
                x=[col_coords[idx][0] * scale for idx in base_indices],
                y=[col_coords[idx][1] * scale for idx in base_indices],
                mode="markers+text",
                text=[codons[idx] for idx in base_indices],
                textposition="top center",
                marker={"symbol": "diamond", "size": 8, "color": base_colors[base]},
                name=f"3rd base {base}",
            )
        figure.add_hline(y=0.0, line_dash="dot", line_color="#9E9E9E")
        figure.add_vline(x=0.0, line_dash="dot", line_color="#9E9E9E")
        return figure.update_layout(
            title="Correspondence Analysis of Synonymous Codon Usage",
            xaxis_title=f"Axis 1 ({explained[0] * 100:.1f}% inertia)",
            yaxis_title=f"Axis 2 ({explained[1] * 100:.1f}% inertia)",
        )

    def optimization_summary(self, opt_result: Any) -> Any:
        """Create a 3-panel interactive summary of synonymous sequence design trade-offs."""

        candidates = list(getattr(opt_result, "candidates", []))
        source_sequence = str(getattr(opt_result, "source_sequence", ""))
        if not candidates or not source_sequence:
            raise ValueError("opt_result must contain source_sequence and at least one candidate.")
        _, go = self._plotly()
        from plotly.subplots import make_subplots

        code = GeneticCode.from_ncbi(int(getattr(opt_result, "genetic_code", 1)))
        wt_codons, wt_metrics = _optimization_wildtype_metrics(opt_result)
        top = min(candidates, key=lambda item: int(item.rank))
        top_codons = _sense_codons_from_sequence(str(top.sequence), code)
        wt_x, wt_gc_win = _sliding_gc_percent(wt_codons, 15)
        top_x, top_gc_win = _sliding_gc_percent(top_codons, 15)

        figure = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=("Candidate Trade-offs", "Sliding-Window GC (%)", "Wild-Type vs Rank 1"),
        )
        others = [cand for cand in candidates if cand is not top]
        if others:
            figure.add_trace(
                go.Scatter(
                    x=[float(cand.gc) * 100.0 for cand in others],
                    y=[float(cand.cai) for cand in others],
                    mode="markers+text",
                    text=[f"#{cand.rank}" for cand in others],
                    textposition="top center",
                    marker={"size": 9, "color": "#0072B2"},
                    name="Candidates",
                ),
                row=1,
                col=1,
            )
        figure.add_trace(
            go.Scatter(
                x=[float(top.gc) * 100.0],
                y=[float(top.cai)],
                mode="markers+text",
                text=[f"#{top.rank}"],
                textposition="top center",
                marker={"symbol": "diamond", "size": 13, "color": "#D55E00"},
                name="Rank 1",
            ),
            row=1,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=wt_x,
                y=wt_gc_win,
                mode="lines",
                line={"color": "#7A7A7A", "dash": "dash"},
                name="Wild-type GC%",
            ),
            row=1,
            col=2,
        )
        figure.add_trace(
            go.Scatter(
                x=top_x,
                y=top_gc_win,
                mode="lines",
                line={"color": "#0072B2"},
                name="Rank 1 GC%",
            ),
            row=1,
            col=2,
        )
        metric_names = ["CAI", "GC", "CpG O/E", "UpA O/E"]
        figure.add_trace(
            go.Bar(
                x=metric_names,
                y=[wt_metrics["cai"], wt_metrics["gc"], wt_metrics["cpg"], wt_metrics["upa"]],
                marker_color="#7A7A7A",
                name="Wild-type",
            ),
            row=1,
            col=3,
        )
        figure.add_trace(
            go.Bar(
                x=metric_names,
                y=[
                    float(top.cai),
                    float(top.gc),
                    float(top.cpg_representation),
                    float(top.upa_representation),
                ],
                marker_color="#0072B2",
                name="Rank 1 design",
            ),
            row=1,
            col=3,
        )
        figure.update_xaxes(title_text="GC (%)", row=1, col=1)
        figure.update_yaxes(title_text="CAI", row=1, col=1)
        figure.update_xaxes(title_text="Starting codon", row=1, col=2)
        figure.update_yaxes(title_text="Window GC (%)", row=1, col=2)
        figure.update_yaxes(title_text="Metric value", row=1, col=3)
        return figure.update_layout(title="Synonymous Sequence Design Trade-offs", barmode="group")

    def save(self, figure: Any, path: str | Path) -> Path:
        """Write a self-contained HTML figure without Kaleido or Chrome."""

        destination = Path(path)
        if destination.suffix.lower() != ".html":
            raise ValueError("Interactive PlotManager output must use HTML; use PublicationPlotManager for images.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.write_html(destination, include_plotlyjs=True)
        return destination


class PublicationPlotManager:
    """Create journal-ready static figures from CodonKit outputs.

    The manager uses the Okabe-Ito colorblind-safe palette, redundant marker
    shapes, outward-offset axes, visible individual observations, and vector-
    compatible Matplotlib artists. Matplotlib is imported lazily so sequence
    analysis remains dependency-free.
    """

    COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
    MARKERS = ("o", "s", "^", "D", "P", "X")
    METRIC_LABELS = {
        "gc": "GC",
        "gc1": "GC1",
        "gc2": "GC2",
        "gc3": "GC3",
        "gc3s": "GC3s",
        "at1": "AT1",
        "at2": "AT2",
        "at3": "AT3",
        "enc": "ENC",
        "cpg_representation": "CpG O/E",
        "upa_representation": "UpA O/E",
    }
    _RC_STYLE: dict[str, Any] = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.max_open_warning": 50,
    }

    _resolve_genetic_code = staticmethod(_resolve_genetic_code)
    _format_group_label = staticmethod(_format_group_label)

    def _matplotlib(self) -> tuple[Any, Any]:
        """Import Matplotlib and NumPy lazily without mutating global rcParams."""

        try:
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError as exc:
            raise OptionalDependencyError(
                "Publication plots require CodonKit[plot] with Matplotlib."
            ) from exc
        return plt, np

    @staticmethod
    def _mpl() -> Any:
        """Import top-level Matplotlib lazily for scoped rc_context styling."""

        try:
            import matplotlib as mpl
        except ImportError as exc:
            raise OptionalDependencyError(
                "Publication plots require CodonKit[plot] with Matplotlib."
            ) from exc
        return mpl

    @staticmethod
    def _clean_axes(axis: Any) -> None:
        """Remove chart junk and separate the visible left and bottom spines."""

        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_position(("outward", 5))
        axis.spines["bottom"].set_position(("outward", 5))
        axis.tick_params(direction="out", length=3, width=0.7)

    def ordination(
        self,
        scores: list[list[float]],
        labels: list[str],
        groups: list[str],
        *,
        x_label: str = "Axis 1",
        y_label: str = "Axis 2",
        title: str = "Ordination",
        group_label: str = "Genotype",
    ) -> Any:
        """Plot grouped two-dimensional scores with centroid standard errors.

        Individual samples are shown with color and shape encoding. Larger
        black-edged points show group centroids, and error bars represent the
        standard error independently along both axes.
        """

        if not (len(scores) == len(labels) == len(groups)) or not scores:
            raise ValueError("scores, labels, and groups must have equal non-zero lengths.")
        if any(len(score) < 2 for score in scores):
            raise ValueError("Each ordination score must contain at least two axes.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
            ordered_groups = sorted({str(group) for group in groups})
            for index, group in enumerate(ordered_groups):
                positions = [position for position, value in enumerate(groups) if str(value) == group]
                values = np.asarray([scores[position][:2] for position in positions], dtype=float)
                color = self.COLORS[index % len(self.COLORS)]
                marker = self.MARKERS[index % len(self.MARKERS)]
                axis.scatter(
                    values[:, 0],
                    values[:, 1],
                    s=28,
                    color=color,
                    marker=marker,
                    alpha=0.78,
                    edgecolor="white",
                    linewidth=0.45,
                    label=f"{group} (n={len(values)})",
                )
                centroid = values.mean(axis=0)
                standard_error = values.std(axis=0, ddof=1) / math.sqrt(len(values)) if len(values) > 1 else [0, 0]
                axis.errorbar(
                    centroid[0],
                    centroid[1],
                    xerr=standard_error[0],
                    yerr=standard_error[1],
                    fmt=marker,
                    markersize=7,
                    markerfacecolor=color,
                    markeredgecolor="black",
                    markeredgewidth=0.8,
                    ecolor=color,
                    elinewidth=1.0,
                    capsize=2.5,
                    zorder=4,
                )
            axis.axhline(0, color="#BDBDBD", linewidth=0.6, zorder=0)
            axis.axvline(0, color="#BDBDBD", linewidth=0.6, zorder=0)
            axis.set(xlabel=x_label, ylabel=y_label, title=title)
            axis.legend(frameon=False, title=group_label)
            self._clean_axes(axis)
            return figure

    def metric_panels(
        self,
        rows: list[dict[str, Any]],
        *,
        metrics: list[str],
        group: str,
        title: str = "Metric distributions",
        columns: int = 2,
    ) -> Any:
        """Create box-and-point panels for numeric metrics grouped by metadata.

        Boxes show the median and interquartile range; whiskers follow the
        conventional 1.5-IQR rule. Every observation is overlaid using
        deterministic horizontal jitter, and each category label includes its
        sample size.
        """

        if not rows or not metrics:
            raise ValueError("rows and metrics must be non-empty.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        with mpl.rc_context(self._RC_STYLE):
            group_names = sorted({str(row[group]) for row in rows})
            panel_columns = min(columns, len(metrics))
            panel_rows = math.ceil(len(metrics) / panel_columns)
            figure, axes = plt.subplots(
                panel_rows,
                panel_columns,
                figsize=(7.2, 2.9 * panel_rows),
                constrained_layout=True,
                squeeze=False,
            )
            random = np.random.default_rng(1)
            for panel_index, metric in enumerate(metrics):
                axis = axes.flat[panel_index]
                values = [
                    [float(row[metric]) for row in rows if str(row[group]) == name and row.get(metric) is not None]
                    for name in group_names
                ]
                boxes = axis.boxplot(values, patch_artist=True, widths=0.55, showfliers=False)
                for index, patch in enumerate(boxes["boxes"]):
                    patch.set_facecolor(self.COLORS[index % len(self.COLORS)])
                    patch.set_alpha(0.34)
                    patch.set_edgecolor(self.COLORS[index % len(self.COLORS)])
                for index, observations in enumerate(values, start=1):
                    jitter = random.uniform(-0.12, 0.12, len(observations))
                    axis.scatter(
                        np.full(len(observations), index) + jitter,
                        observations,
                        s=15,
                        color=self.COLORS[(index - 1) % len(self.COLORS)],
                        alpha=0.68,
                        edgecolor="white",
                        linewidth=0.3,
                    )
                axis.set_xticks(
                    range(1, len(group_names) + 1),
                    [f"{name}\n(n={len(values[index])})" for index, name in enumerate(group_names)],
                )
                axis.set_xlabel(group)
                display_metric = self.METRIC_LABELS.get(metric, metric.replace("_", " "))
                axis.set_ylabel(display_metric)
                axis.set_title(display_metric)
                self._clean_axes(axis)
            for axis in axes.flat[len(metrics) :]:
                axis.set_visible(False)
            figure.suptitle(title, fontsize=11, fontweight="bold")
            return figure

    def codon_preference_intersections(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str,
        threshold: float = 1.6,
    ) -> dict[str, Any]:
        """Return exact overlaps of preferred codons across metadata groups.

        A codon belongs to a group's preferred set when its group-mean RSCU is
        greater than or equal to ``threshold``. Each intersection is exact: a
        codon assigned to groups A and B is absent from every other displayed
        group. The structured result supports auditable tables as well as the
        UpSet-style visualization.
        """

        if not results:
            raise ValueError("results must be non-empty.")
        if threshold <= 0:
            raise ValueError("threshold must be positive.")
        grouped: dict[str, list[AnalysisResult]] = defaultdict(list)
        for result in results:
            grouped[str(result.metadata.get(group_key, "Unknown"))].append(result)
        group_names = sorted(grouped)
        codons = sorted({codon for result in results for codon in result.rscu})
        preferred: dict[str, set[str]] = {}
        for group in group_names:
            preferred[group] = {
                codon
                for codon in codons
                if sum(result.rscu.get(codon, 0.0) for result in grouped[group]) / len(grouped[group]) >= threshold
            }

        memberships: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for codon in codons:
            membership = tuple(group for group in group_names if codon in preferred[group])
            if membership:
                memberships[membership].append(codon)
        if not memberships:
            raise ValueError(f"No group-mean RSCU values met the preference threshold {threshold:g}.")

        ordered = sorted(
            memberships.items(),
            key=lambda item: (-len(item[1]), -len(item[0]), item[0], item[1]),
        )
        return {
            "group_key": group_key,
            "rscu_threshold": threshold,
            "groups": [
                {
                    "name": group,
                    "sample_count": len(grouped[group]),
                    "preferred_codon_count": len(preferred[group]),
                }
                for group in group_names
            ],
            "intersections": [
                {
                    "rank": rank,
                    "groups": list(membership),
                    "size": len(members),
                    "codons": members,
                }
                for rank, (membership, members) in enumerate(ordered, start=1)
            ],
        }

    def codon_preference_upset(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str,
        threshold: float = 1.6,
        max_intersections: int = 20,
        title: str = "Shared preferred-codon signatures",
    ) -> Any:
        """Plot exact preferred-codon intersections in an UpSet-style layout.

        The upper bars report the number of codons in each exact intersection,
        the matrix identifies participating metadata groups, and the left bars
        report each group's total preferred-codon set size. This avoids the
        area-comparison problems of multi-set Venn diagrams.
        """

        if max_intersections < 1:
            raise ValueError("max_intersections must be positive.")
        data = self.codon_preference_intersections(results, group_key=group_key, threshold=threshold)
        intersections = data["intersections"][:max_intersections]
        groups = data["groups"]
        plt, np = self._matplotlib()
        mpl = self._mpl()
        with mpl.rc_context(self._RC_STYLE):
            width = max(7.2, 2.5 + 0.48 * len(intersections))
            height = max(4.6, 2.8 + 0.38 * len(groups))
            figure = plt.figure(figsize=(width, height), constrained_layout=True)
            grid = figure.add_gridspec(
                2,
                2,
                width_ratios=(1.55, 4.8),
                height_ratios=(2.35, max(1.4, 0.42 * len(groups))),
            )
            definition_axis = figure.add_subplot(grid[0, 0])
            size_axis = figure.add_subplot(grid[0, 1])
            set_axis = figure.add_subplot(grid[1, 0])
            matrix_axis = figure.add_subplot(grid[1, 1], sharex=size_axis)

            x_positions = np.arange(len(intersections))
            sizes = [int(item["size"]) for item in intersections]
            bars = size_axis.bar(x_positions, sizes, color=self.COLORS[0], width=0.68)
            size_axis.bar_label(bars, labels=[str(value) for value in sizes], padding=2, fontsize=7)
            size_axis.set_ylabel("Intersection size\n(codons)")
            size_axis.set_title("Exact preferred-codon intersections")
            size_axis.set_xticks([])
            size_axis.set_ylim(0, max(sizes) * 1.22 + 0.2)
            self._clean_axes(size_axis)

            definition_axis.axis("off")
            definition_axis.text(
                0.0,
                0.94,
                f"Preferred codon\nmean RSCU ≥ {threshold:g}",
                ha="left",
                va="top",
                fontsize=9,
                fontweight="bold",
                transform=definition_axis.transAxes,
            )
            definition_axis.text(
                0.0,
                0.47,
                f"Grouping field\n{group_key}",
                ha="left",
                va="top",
                fontsize=8,
                color="#4D4D4D",
                transform=definition_axis.transAxes,
            )

            y_positions = np.arange(len(groups))
            set_sizes = [int(group["preferred_codon_count"]) for group in groups]
            set_axis.barh(y_positions, set_sizes, color="#8C8C8C", height=0.56)
            set_axis.set_yticks([])
            set_axis.set_xlabel("Set size")
            set_axis.set_xlim(max(set_sizes) * 1.18 + 0.2, 0)
            set_axis.set_ylim(len(groups) - 0.5, -0.5)
            self._clean_axes(set_axis)

            group_names = [str(group["name"]) for group in groups]
            for column, intersection in enumerate(intersections):
                selected = {str(group) for group in intersection["groups"]}
                included_rows = []
                for row, group in enumerate(group_names):
                    included = group in selected
                    matrix_axis.scatter(
                        column,
                        row,
                        s=35 if included else 15,
                        color="#202020" if included else "#D9D9D9",
                        zorder=3,
                    )
                    if included:
                        included_rows.append(row)
                if len(included_rows) > 1:
                    matrix_axis.plot(
                        [column, column],
                        [min(included_rows), max(included_rows)],
                        color="#202020",
                        linewidth=1.2,
                        zorder=2,
                    )
            matrix_axis.set_yticks(
                y_positions,
                [
                    f"{group['name']} (n={group['sample_count']})"
                    for group in groups
                ],
            )
            matrix_axis.set_xticks(x_positions, [str(item["rank"]) for item in intersections])
            matrix_axis.set_xlabel("Intersection rank (see companion TSV for codons)")
            matrix_axis.set_ylim(len(groups) - 0.5, -0.5)
            matrix_axis.spines["top"].set_visible(False)
            matrix_axis.spines["right"].set_visible(False)
            matrix_axis.spines["left"].set_visible(False)
            matrix_axis.tick_params(axis="y", length=0, pad=7)
            matrix_axis.tick_params(axis="x", direction="out", length=3)
            for row in range(len(groups)):
                matrix_axis.axhline(row, color="#EFEFEF", linewidth=0.5, zorder=0)

            figure.suptitle(title, fontsize=11, fontweight="bold")
            figure.text(
                0.995,
                0.008,
                f"Showing {len(intersections)} of {len(data['intersections'])} non-empty exact intersections",
                ha="right",
                va="bottom",
                fontsize=6.5,
                color="#4D4D4D",
            )
            return figure

    def rscu_similarity_heatmap(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str,
        title: str = "RSCU signature similarity",
    ) -> Any:
        """Plot cosine similarity among group-mean 59-codon RSCU profiles."""

        if not results:
            raise ValueError("results must be non-empty.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        code = self._resolve_genetic_code(results)
        codons = sorted(
            codon
            for amino_acid, family in code.synonymous_codons.items()
            if amino_acid != "*" and len(family) > 1
            for codon in family
        )
        grouped: dict[str, list[AnalysisResult]] = defaultdict(list)
        for result in results:
            grouped[str(result.metadata.get(group_key, "Unknown"))].append(result)
        groups = sorted(grouped)
        profiles = np.asarray(
            [
                [np.mean([result.rscu.get(codon, 0.0) for result in grouped[group]]) for codon in codons]
                for group in groups
            ],
            dtype=float,
        )
        norms = np.linalg.norm(profiles, axis=1)
        denominator = np.outer(norms, norms)
        similarity = np.divide(
            profiles @ profiles.T,
            denominator,
            out=np.zeros((len(groups), len(groups)), dtype=float),
            where=denominator > 0,
        )
        labels = [f"{group} (n={len(grouped[group])})" for group in groups]
        side = max(4.2, 0.62 * len(groups) + 2.2)
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(side, side), constrained_layout=True)
            image = axis.imshow(similarity, cmap="cividis", vmin=0.0, vmax=1.0)
            axis.set_xticks(range(len(groups)), labels, rotation=35, ha="right")
            axis.set_yticks(range(len(groups)), labels)
            axis.set_xlabel("Metadata group")
            axis.set_ylabel("Metadata group")
            axis.set_title(title)
            for row in range(len(groups)):
                for column in range(len(groups)):
                    value = float(similarity[row, column])
                    axis.text(
                        column,
                        row,
                        f"{value:.3f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if value < 0.42 else "black",
                    )
            colorbar = figure.colorbar(image, ax=axis, fraction=0.045, pad=0.03)
            colorbar.set_label("Cosine similarity")
            return figure

    def rscu_pca_biplot(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str,
        max_loadings: int = 10,
        title: str = "RSCU principal-component biplot",
    ) -> Any:
        """Plot standardized 59-codon RSCU scores and influential codons."""

        if len(results) < 3:
            raise ValueError("RSCU PCA requires at least three sequences.")
        if max_loadings < 1:
            raise ValueError("max_loadings must be positive.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        code = self._resolve_genetic_code(results)
        codons = sorted(
            codon
            for amino_acid, family in code.synonymous_codons.items()
            if amino_acid != "*" and len(family) > 1
            for codon in family
        )
        matrix = np.asarray([[result.rscu.get(codon, 0.0) for codon in codons] for result in results], dtype=float)
        standard_deviation = matrix.std(axis=0, ddof=1)
        retained = standard_deviation > 0
        if int(retained.sum()) < 2:
            raise ValueError("RSCU PCA requires variation in at least two codons.")
        retained_codons = [codon for codon, keep in zip(codons, retained, strict=True) if keep]
        standardized = (matrix[:, retained] - matrix[:, retained].mean(axis=0)) / standard_deviation[retained]
        left, singular, right = np.linalg.svd(standardized, full_matrices=False)
        if len(singular) < 2:
            raise ValueError("RSCU PCA could not estimate two components.")
        scores = left[:, :2] * singular[:2]
        loadings = right[:2, :].T
        variance = singular**2
        explained = variance[:2] / variance.sum() if variance.sum() else np.zeros(2)

        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
            groups = sorted({str(result.metadata.get(group_key, "Unknown")) for result in results})
            for index, group in enumerate(groups):
                selected = [
                    position
                    for position, result in enumerate(results)
                    if str(result.metadata.get(group_key, "Unknown")) == group
                ]
                axis.scatter(
                    scores[selected, 0],
                    scores[selected, 1],
                    color=self.COLORS[index % len(self.COLORS)],
                    marker=self.MARKERS[index % len(self.MARKERS)],
                    s=30,
                    alpha=0.78,
                    edgecolor="white",
                    linewidth=0.4,
                    label=f"{group} (n={len(selected)})",
                )
            if len(results) <= 30:
                for position, result in enumerate(results):
                    axis.annotate(
                        result.identifier,
                        (scores[position, 0], scores[position, 1]),
                        xytext=(3, 3),
                        textcoords="offset points",
                        fontsize=5.8,
                        color="#4D4D4D",
                    )

            loading_strength = np.linalg.norm(loadings, axis=1)
            selected_loadings = np.argsort(loading_strength)[-min(max_loadings, len(loadings)) :]
            score_radius = max(float(np.max(np.abs(scores))), 1.0)
            loading_radius = max(float(np.max(loading_strength[selected_loadings])), 1e-12)
            scale = 0.72 * score_radius / loading_radius
            loading_coordinates: list[tuple[float, float]] = []
            loading_labels: list[Any] = []
            for position in selected_loadings:
                x_value, y_value = loadings[position] * scale
                loading_coordinates.append((float(x_value), float(y_value)))
                axis.annotate(
                    "",
                    xy=(x_value, y_value),
                    xytext=(0, 0),
                    arrowprops={"arrowstyle": "->", "color": "#555555", "linewidth": 0.75, "alpha": 0.8},
                )
                loading_labels.append(
                    axis.text(
                        x_value * 1.05,
                        y_value * 1.05,
                        retained_codons[position],
                        fontsize=6.2,
                        ha="center",
                        va="bottom" if y_value >= 0 else "top",
                    )
                )
            x_extent = [*scores[:, 0], *(x_value * 1.05 for x_value, _ in loading_coordinates)]
            y_extent = [*scores[:, 1], *(y_value * 1.05 for _, y_value in loading_coordinates)]
            x_span = max(float(max(x_extent) - min(x_extent)), 1.0)
            y_span = max(float(max(y_extent) - min(y_extent)), 1.0)
            axis.set_xlim(float(min(x_extent)) - 0.07 * x_span, float(max(x_extent)) + 0.07 * x_span)
            axis.set_ylim(float(min(y_extent)) - 0.08 * y_span, float(max(y_extent)) + 0.14 * y_span)
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            placed_boxes: list[Any] = []
            ordered_labels = sorted(
                loading_labels,
                key=lambda label: label.get_position()[1],
                reverse=True,
            )
            for label in ordered_labels:
                original_x, original_y = axis.transData.transform(label.get_position())
                direction = -1 if label.get_position()[1] >= 0 else 1
                for attempt in range(16):
                    shifted = axis.transData.inverted().transform(
                        (original_x, original_y + direction * 7 * attempt)
                    )
                    label.set_position((float(shifted[0]), float(shifted[1])))
                    box = label.get_window_extent(renderer=renderer).expanded(1.08, 1.14)
                    if not any(box.overlaps(previous) for previous in placed_boxes):
                        placed_boxes.append(box)
                        break
            axis.axhline(0, color="#BDBDBD", linewidth=0.6)
            axis.axvline(0, color="#BDBDBD", linewidth=0.6)
            axis.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)")
            axis.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% variance)")
            axis.set_title(title)
            axis.legend(frameon=False, title=group_key)
            self._clean_axes(axis)
            return figure

    def sliding_cai(
        self,
        result: AnalysisResult,
        *,
        title: str | None = None,
    ) -> Any:
        """Plot a reference-dependent sliding-window CAI profile."""

        values = result.sliding_windows.get("cai", [])
        if not values:
            raise ValueError("Sliding-window CAI requires a target reference profile.")
        plt, _ = self._matplotlib()
        mpl = self._mpl()
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
            axis.plot(
                [item["start_codon"] for item in values],
                [item["cai"] for item in values],
                color=self.COLORS[0],
                linewidth=1.3,
                marker="o" if len(values) <= 40 else None,
                markersize=3,
            )
            axis.set(
                xlabel="Starting codon",
                ylabel="CAI",
                title=title or f"Sliding-window CAI: {result.identifier}",
            )
            axis.set_ylim(0, 1.03)
            self._clean_axes(axis)
            return figure

    def metric_correlation_heatmap(
        self,
        results: list[AnalysisResult],
        *,
        metrics: list[str] | None = None,
        title: str = "Codon-analysis metric correlations",
    ) -> Any:
        """Plot Pearson correlations among variable scalar analysis metrics."""

        if len(results) < 3:
            raise ValueError("Metric correlations require at least three sequences.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        requested = metrics or [
            "enc",
            "gc3s",
            "gc3",
            "at3",
            "cpg_representation",
            "upa_representation",
            "codon_pair_bias",
            "cai",
            "rcdi",
        ]
        retained = [
            metric
            for metric in requested
            if all(isinstance(result.metrics.get(metric), (int, float)) for result in results)
            and len({float(result.metrics[metric]) for result in results}) > 1
        ]
        if len(retained) < 2:
            raise ValueError("Metric correlations require at least two variable numeric metrics.")
        matrix = np.asarray([[float(result.metrics[metric]) for metric in retained] for result in results])
        correlation = np.corrcoef(matrix, rowvar=False)
        labels = [self.METRIC_LABELS.get(metric, metric.replace("_", " ")) for metric in retained]
        side = max(5.0, 0.62 * len(retained) + 2.1)
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(side, side), constrained_layout=True)
            image = axis.imshow(correlation, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
            axis.set_xticks(range(len(retained)), labels, rotation=40, ha="right")
            axis.set_yticks(range(len(retained)), labels)
            axis.set_title(title)
            for row in range(len(retained)):
                for column in range(len(retained)):
                    value = float(correlation[row, column])
                    axis.text(
                        column,
                        row,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color="white" if abs(value) > 0.62 else "black",
                    )
            colorbar = figure.colorbar(image, ax=axis, fraction=0.045, pad=0.03)
            colorbar.set_label("Pearson correlation")
            return figure

    def host_adaptation_landscape(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str,
        title: str = "Multi-host codon-adaptation landscape",
    ) -> Any:
        """Plot CAI against RCDI for every host, with SiD encoded by area."""

        if not results or not any(result.host_comparisons for result in results):
            raise ValueError("Host-adaptation landscapes require at least one host reference.")
        plt, _ = self._matplotlib()
        mpl = self._mpl()
        hosts = sorted({host for result in results for host in result.host_comparisons})
        columns = min(2, len(hosts))
        rows = math.ceil(len(hosts) / columns)
        with mpl.rc_context(self._RC_STYLE):
            figure, axes = plt.subplots(
                rows,
                columns,
                figsize=(5.0 * columns, 4.0 * rows),
                constrained_layout=False,
                squeeze=False,
            )
            figure.subplots_adjust(left=0.08, right=0.985, top=0.84, bottom=0.25, hspace=0.42, wspace=0.28)
            groups = sorted({str(result.metadata.get(group_key, "Unknown")) for result in results})
            for panel, host in enumerate(hosts):
                axis = axes.flat[panel]
                for index, group in enumerate(groups):
                    selected = [
                        result
                        for result in results
                        if str(result.metadata.get(group_key, "Unknown")) == group
                        and host in result.host_comparisons
                    ]
                    if not selected:
                        continue
                    comparisons = [result.host_comparisons[host] for result in selected]
                    axis.scatter(
                        [comparison["rcdi"] for comparison in comparisons],
                        [comparison["cai"] for comparison in comparisons],
                        s=[25 + 105 * comparison["sid_similarity"] for comparison in comparisons],
                        color=self.COLORS[index % len(self.COLORS)],
                        marker=self.MARKERS[index % len(self.MARKERS)],
                        alpha=0.68,
                        edgecolor="white",
                        linewidth=0.45,
                        label=f"{group} (n={len(selected)})",
                    )
                    if len(selected) <= 15:
                        for result, comparison in zip(selected, comparisons, strict=True):
                            axis.annotate(
                                result.identifier,
                                (comparison["rcdi"], comparison["cai"]),
                                xytext=(3, 3),
                                textcoords="offset points",
                                fontsize=5.5,
                                color="#4D4D4D",
                            )
                axis.axvline(1.0, color="#666666", linestyle="--", linewidth=0.8, label="RCDI = 1")
                axis.set(xlabel="RCDI (closer to 1 indicates similarity)", ylabel="CAI", title=host)
                self._clean_axes(axis)
            for axis in axes.flat[len(hosts) :]:
                axis.set_visible(False)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            figure.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.095),
                ncol=min(4, len(labels)),
                frameon=False,
            )
            figure.suptitle(title, y=0.96, fontsize=11, fontweight="bold")
            figure.text(
                0.995,
                0.025,
                "Marker area encodes exact 59-codon SiD similarity; all measures are descriptive",
                ha="right",
                va="bottom",
                fontsize=6.5,
                color="#4D4D4D",
            )
            return figure

    def dinucleotide_heatmap(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str,
        title: str = "Mean dinucleotide observed/expected ratios",
    ) -> Any:
        """Plot mean O/E ratios for all 16 dinucleotides by metadata group."""

        if not results:
            raise ValueError("results must be non-empty.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        grouped: dict[str, list[AnalysisResult]] = defaultdict(list)
        for result in results:
            grouped[str(result.metadata.get(group_key, "Unknown"))].append(result)
        group_names = sorted(grouped)
        dinucleotides = [left + right for left in "ACGT" for right in "ACGT"]
        rows: list[list[float]] = []
        for name in group_names:
            row_values: list[float] = []
            for pair in dinucleotides:
                valid_odds = [
                    float(val)
                    for result in grouped[name]
                    if (val := result.dinucleotide_odds.get(pair)) is not None
                ]
                row_values.append(float(np.mean(valid_odds)) if valid_odds else float("nan"))
            rows.append(row_values)
        matrix = np.asarray(rows, dtype=float)
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(7.2, max(2.6, 0.58 * len(group_names))), constrained_layout=True)
            image = axis.imshow(matrix, cmap="BrBG", vmin=0.65, vmax=1.35, aspect="auto")
            axis.set_xticks(range(len(dinucleotides)), dinucleotides, rotation=45, ha="right")
            axis.set_yticks(range(len(group_names)), [f"{name} (n={len(grouped[name])})" for name in group_names])
            axis.set_xlabel("Dinucleotide")
            axis.set_ylabel(self._format_group_label(group_key))
            axis.set_title(title)
            for row_index in range(matrix.shape[0]):
                for column_index in range(matrix.shape[1]):
                    axis.text(
                        column_index,
                        row_index,
                        f"{matrix[row_index, column_index]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=5.5,
                    )
            colorbar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
            colorbar.set_label("Observed/expected ratio")
            return figure

    def rscu_heatmap(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str,
        title: str = "Mean relative synonymous codon usage",
    ) -> Any:
        """Plot group-mean RSCU values for all available sense codons."""

        if not results:
            raise ValueError("results must be non-empty.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        grouped: dict[str, list[AnalysisResult]] = defaultdict(list)
        for result in results:
            grouped[str(result.metadata.get(group_key, "Unknown"))].append(result)
        group_names = sorted(grouped)
        codons = sorted({codon for result in results for codon in result.rscu})
        matrix = np.asarray(
            [
                [np.mean([result.rscu.get(codon, 0.0) for result in grouped[name]]) for codon in codons]
                for name in group_names
            ],
            dtype=float,
        )
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(10.0, max(2.7, 0.58 * len(group_names))), constrained_layout=True)
            image = axis.imshow(matrix, cmap="viridis", vmin=0.0, vmax=max(2.0, float(matrix.max())), aspect="auto")
            axis.set_xticks(range(len(codons)), codons, rotation=90)
            axis.set_yticks(range(len(group_names)), [f"{name} (n={len(grouped[name])})" for name in group_names])
            axis.set_xlabel("Codon")
            axis.set_ylabel(self._format_group_label(group_key))
            axis.set_title(title)
            colorbar = figure.colorbar(image, ax=axis, fraction=0.018, pad=0.02)
            colorbar.set_label("Mean RSCU")
            return figure

    def evolutionary_diagnostics(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str,
        title: str = "Evolutionary codon-usage diagnostics",
    ) -> Any:
        """Create ENC-GC3, neutrality, and PR2 panels by metadata group."""

        if not results:
            raise ValueError("results must be non-empty.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        from .metrics.evolutionary import EvolutionaryMetrics

        with mpl.rc_context(self._RC_STYLE):
            figure, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), constrained_layout=True)
            group_names = sorted({str(result.metadata.get(group_key, "Unknown")) for result in results})
            for index, group in enumerate(group_names):
                selected = [result for result in results if str(result.metadata.get(group_key, "Unknown")) == group]
                color = self.COLORS[index % len(self.COLORS)]
                marker = self.MARKERS[index % len(self.MARKERS)]
                common = {
                    "s": 25,
                    "color": color,
                    "marker": marker,
                    "alpha": 0.75,
                    "edgecolor": "white",
                    "linewidth": 0.4,
                    "label": f"{group} (n={len(selected)})",
                }
                axes[0].scatter(
                    [result.metrics["gc3s"] for result in selected],
                    [result.metrics["enc"] for result in selected],
                    **common,
                )
                axes[1].scatter(
                    [result.metrics["gc3"] for result in selected],
                    [(result.metrics["gc1"] + result.metrics["gc2"]) / 2 for result in selected],
                    **common,
                )
                selected_gc3 = np.asarray([result.metrics["gc3"] for result in selected], dtype=float)
                selected_gc12 = np.asarray(
                    [(result.metrics["gc1"] + result.metrics["gc2"]) / 2 for result in selected],
                    dtype=float,
                )
                if len(selected) >= 2 and np.ptp(selected_gc3) > 0:
                    slope, intercept = np.polyfit(selected_gc3, selected_gc12, 1)
                    trend = np.linspace(float(selected_gc3.min()), float(selected_gc3.max()), 100)
                    axes[1].plot(trend, intercept + slope * trend, color=color, linewidth=1.0, linestyle="--")
                axes[2].scatter(
                    [result.metrics["at_bias"] for result in selected],
                    [result.metrics["gc_bias"] for result in selected],
                    **common,
                )

            grid = np.linspace(0.01, 0.99, 200)
            axes[0].plot(
                grid,
                [EvolutionaryMetrics.expected_enc(float(value)) for value in grid],
                color="black",
                linewidth=1.0,
                linestyle="--",
                label="Mutation-only expectation",
            )
            axes[2].axhline(0.5, color="black", linewidth=0.8, linestyle="--")
            axes[2].axvline(0.5, color="black", linewidth=0.8, linestyle="--")
            axes[0].set(xlabel="GC3s", ylabel="Effective number of codons", title="ENC-GC3s")
            axes[1].set(xlabel="GC3", ylabel="GC12", title="Neutrality")
            axes[2].set(xlabel="A3/(A3+T3)", ylabel="G3/(G3+C3)", title="PR2")
            for index, axis in enumerate(axes):
                axis.text(-0.16, 1.08, chr(65 + index), transform=axis.transAxes, fontweight="bold", fontsize=11)
                self._clean_axes(axis)
            handles, labels = axes[0].get_legend_handles_labels()
            figure.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.02),
                ncol=min(3, len(labels)),
                frameon=False,
            )
            figure.suptitle(title, fontsize=11, fontweight="bold")
            return figure

    def rscu_profiles(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str,
        title: str = "Relative synonymous codon usage profiles",
    ) -> Any:
        """Plot group-mean 59-codon RSCU profiles with standard errors.

        Codons are arranged by amino-acid family and colored by their third
        nucleotide. Horizontal reference lines identify the conventional
        underrepresentation (0.6) and preference (1.6) thresholds.
        """

        if not results:
            raise ValueError("results must be non-empty.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        code = self._resolve_genetic_code(results)
        codon_rows = [
            (amino_acid, codon)
            for amino_acid, family in sorted(code.synonymous_codons.items())
            if amino_acid != "*" and len(family) > 1
            for codon in sorted(family)
        ]
        groups = sorted({str(result.metadata.get(group_key, "Unknown")) for result in results})
        base_colors = {"A": "#E69F00", "C": "#0072B2", "G": "#009E73", "T": "#CC79A7"}
        positions = np.arange(len(codon_rows))
        group_label = self._format_group_label(group_key)
        with mpl.rc_context(self._RC_STYLE):
            figure, axes = plt.subplots(
                len(groups),
                1,
                figsize=(11.0, 2.55 * len(groups)),
                sharex=True,
                constrained_layout=True,
                squeeze=False,
            )
            for panel, group in enumerate(groups):
                axis = axes[panel, 0]
                selected = [result for result in results if str(result.metadata.get(group_key, "Unknown")) == group]
                means = []
                errors = []
                for _, codon in codon_rows:
                    values = np.asarray([result.rscu.get(codon, 0.0) for result in selected], dtype=float)
                    means.append(float(values.mean()))
                    errors.append(float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0)
                axis.bar(
                    positions,
                    means,
                    yerr=errors,
                    color=[base_colors[codon[2]] for _, codon in codon_rows],
                    edgecolor="white",
                    linewidth=0.2,
                    error_kw={"elinewidth": 0.45, "capsize": 1.0, "capthick": 0.45},
                )
                axis.axhline(0.6, color="#666666", linestyle=":", linewidth=0.8)
                axis.axhline(1.6, color="#B2182B", linestyle="--", linewidth=0.8)
                axis.set_ylabel("Mean RSCU")
                axis.set_title(f"{group_label} {group} (n={len(selected)})", loc="left", fontweight="bold")
                self._clean_axes(axis)
                family_starts: dict[str, int] = {}
                for index, (amino_acid, _) in enumerate(codon_rows):
                    family_starts.setdefault(amino_acid, index)
                boundaries = [index - 0.5 for index in family_starts.values() if index]
                for boundary in boundaries:
                    axis.axvline(boundary, color="#D9D9D9", linewidth=0.4, zorder=0)
            axes[-1, 0].set_xticks(positions, [codon for _, codon in codon_rows], rotation=90)
            axes[-1, 0].set_xlabel("Codon (bar color indicates third nucleotide)")
            figure.suptitle(title, fontsize=11, fontweight="bold")
            return figure

    def dinucleotide_profiles(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str,
        title: str = "Dinucleotide observed/expected profiles",
    ) -> Any:
        """Plot all 16 group-mean dinucleotide O/E ratios with SEM bars."""

        if not results:
            raise ValueError("results must be non-empty.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        pairs = [left + right for left in "ACGT" for right in "ACGT"]
        groups = sorted({str(result.metadata.get(group_key, "Unknown")) for result in results})
        positions = np.arange(len(pairs), dtype=float)
        offsets = np.linspace(-0.18, 0.18, len(groups)) if len(groups) > 1 else np.asarray([0.0])
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(8.2, 3.9), constrained_layout=True)
            for index, (group, offset) in enumerate(zip(groups, offsets, strict=True)):
                selected = [result for result in results if str(result.metadata.get(group_key, "Unknown")) == group]
                means = []
                errors = []
                for pair in pairs:
                    valid_odds = [
                        float(val)
                        for result in selected
                        if (val := result.dinucleotide_odds.get(pair)) is not None
                    ]
                    if valid_odds:
                        values = np.asarray(valid_odds, dtype=float)
                        means.append(float(values.mean()))
                        errors.append(float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0)
                    else:
                        means.append(float("nan"))
                        errors.append(0.0)
                axis.errorbar(
                    positions + offset,
                    means,
                    yerr=errors,
                    color=self.COLORS[index % len(self.COLORS)],
                    marker=self.MARKERS[index % len(self.MARKERS)],
                    markersize=4,
                    linewidth=1.0,
                    capsize=2,
                    label=f"{group} (n={len(selected)})",
                )
            axis.axhline(1.25, color="#B2182B", linestyle="--", linewidth=0.9, label="Overrepresented (>1.25)")
            axis.axhline(0.78, color="#666666", linestyle=":", linewidth=0.9, label="Underrepresented (<0.78)")
            axis.set_xticks(positions, pairs)
            axis.set(xlabel="Dinucleotide", ylabel="Observed/expected ratio", title=title)
            axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
            self._clean_axes(axis)
            return figure

    def composition_overview(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str,
        title: str = "Nucleotide composition and codon bias",
    ) -> Any:
        """Create four panels summarizing composition, positional bias, and ENC."""

        if not results:
            raise ValueError("results must be non-empty.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        groups = sorted({str(result.metadata.get(group_key, "Unknown")) for result in results})

        def significance_label(samples: list[list[float]]) -> str:
            """Return an overall Kruskal-Wallis significance label when possible."""

            non_empty = [sample for sample in samples if sample]
            if len(non_empty) < 2 or len({value for sample in non_empty for value in sample}) <= 1:
                return ""
            try:
                from scipy.stats import kruskal

                p_value = float(kruskal(*non_empty).pvalue)
            except (ImportError, ValueError):
                return ""
            if p_value < 0.0001:
                return "****"
            if p_value < 0.001:
                return "***"
            if p_value < 0.01:
                return "**"
            if p_value < 0.05:
                return "*"
            return "ns"

        def grouped_bars(axis: Any, keys: list[str], labels: list[str], ylabel: str) -> None:
            positions = np.arange(len(keys), dtype=float)
            width = 0.72 / len(groups)
            samples_by_key: dict[str, list[list[float]]] = {key: [] for key in keys}
            upper_by_key: dict[str, float] = {key: 0.0 for key in keys}
            for group_index, group in enumerate(groups):
                selected = [result for result in results if str(result.metadata.get(group_key, "Unknown")) == group]
                means = []
                errors = []
                for key in keys:
                    values = np.asarray([float(result.metrics[key]) * 100 for result in selected], dtype=float)
                    means.append(float(values.mean()))
                    errors.append(float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0)
                    samples_by_key[key].append(values.tolist())
                    upper_by_key[key] = max(upper_by_key[key], means[-1] + errors[-1])
                offset = (group_index - (len(groups) - 1) / 2) * width
                axis.bar(
                    positions + offset,
                    means,
                    width=width,
                    yerr=errors,
                    color=self.COLORS[group_index % len(self.COLORS)],
                    alpha=0.82,
                    error_kw={"elinewidth": 0.7, "capsize": 2},
                    label=f"{group} (n={len(selected)})",
                )
            span = max(upper_by_key.values(), default=1.0)
            for position, key in zip(positions, keys, strict=True):
                label = significance_label(samples_by_key[key])
                if label:
                    axis.text(position, upper_by_key[key] + span * 0.035, label, ha="center", va="bottom", fontsize=7)
            axis.set_xticks(positions, labels)
            axis.set_ylabel(ylabel)
            self._clean_axes(axis)

        with mpl.rc_context(self._RC_STYLE):
            figure, axes = plt.subplots(2, 2, figsize=(8.2, 6.5))
            figure.subplots_adjust(left=0.09, right=0.985, top=0.87, bottom=0.18, hspace=0.50, wspace=0.30)

            grouped_bars(axes[0, 0], ["a", "t", "g", "c"], ["A", "T", "G", "C"], "Composition (%)")
            axes[0, 0].set_title("Overall nucleotide composition")
            grouped_bars(axes[0, 1], ["at1", "at2", "at3"], ["AT1", "AT2", "AT3"], "AT content (%)")
            axes[0, 1].set_title("Codon-position AT content")
            grouped_bars(axes[1, 0], ["gc", "gc3", "gc3s"], ["GC", "GC3", "GC3s"], "GC content (%)")
            axes[1, 0].set_title("GC composition")

            random = np.random.default_rng(1)
            enc_axis = axes[1, 1]
            enc_values = [
                [result.metrics["enc"] for result in results if str(result.metadata.get(group_key, "Unknown")) == group]
                for group in groups
            ]
            boxes = enc_axis.boxplot(enc_values, patch_artist=True, widths=0.55, showfliers=False)
            for index, patch in enumerate(boxes["boxes"]):
                patch.set_facecolor(self.COLORS[index % len(self.COLORS)])
                patch.set_alpha(0.34)
            for index, values in enumerate(enc_values, start=1):
                enc_axis.scatter(
                    np.full(len(values), index) + random.uniform(-0.11, 0.11, len(values)),
                    values,
                    color=self.COLORS[(index - 1) % len(self.COLORS)],
                    s=16,
                    alpha=0.68,
                    edgecolor="white",
                    linewidth=0.3,
                )
            enc_axis.set_xticks(
                range(1, len(groups) + 1),
                [f"{group}\n(n={len(values)})" for group, values in zip(groups, enc_values, strict=True)],
            )
            enc_axis.set(
                xlabel=self._format_group_label(group_key),
                ylabel="Effective number of codons",
                title="Codon usage bias",
            )
            enc_label = significance_label([[float(value) for value in values] for values in enc_values])
            if enc_label:
                enc_upper = max((max(values) for values in enc_values if values), default=1.0)
                enc_annotation_y = enc_upper + max(enc_upper, 1.0) * 0.035
                enc_axis.text(
                    (len(groups) + 1) / 2,
                    enc_annotation_y,
                    enc_label,
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
                enc_axis.set_ylim(top=enc_annotation_y + max(enc_upper, 1.0) * 0.05)
            self._clean_axes(enc_axis)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            figure.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.055),
                ncol=len(groups),
                frameon=False,
            )
            figure.suptitle(title, fontsize=11, fontweight="bold")
            figure.text(
                0.995,
                0.012,
                "Overall Kruskal-Wallis: ns ≥ 0.05; * < 0.05; ** < 0.01; *** < 0.001; **** < 0.0001",
                ha="right",
                va="bottom",
                fontsize=6,
                color="#4D4D4D",
            )
            for index, axis in enumerate(axes.flat):
                axis.text(-0.14, 1.07, chr(65 + index), transform=axis.transAxes, fontweight="bold", fontsize=11)
            return figure

    def lda_evaluation(
        self,
        analysis: dict[str, Any],
        groups: list[str],
        *,
        title: str = "Linear discriminant analysis",
        group_label: str = "Class",
    ) -> Any:
        """Plot an LDA projection beside its held-out confusion matrix."""

        projection = analysis.get("projection", [])
        if not projection or len(projection) != len(groups):
            raise ValueError("LDA projection and groups must have equal non-zero lengths.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        classes = [str(value) for value in analysis["classes"]]
        coordinates = np.asarray(projection, dtype=float)
        if coordinates.shape[1] == 1:
            coordinates = np.column_stack([coordinates[:, 0], np.zeros(len(coordinates))])
        with mpl.rc_context(self._RC_STYLE):
            figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), constrained_layout=True)
            for index, group in enumerate(classes):
                selected = np.asarray([position for position, value in enumerate(groups) if str(value) == group])
                axes[0].scatter(
                    coordinates[selected, 0],
                    coordinates[selected, 1],
                    color=self.COLORS[index % len(self.COLORS)],
                    marker=self.MARKERS[index % len(self.MARKERS)],
                    s=28,
                    alpha=0.78,
                    edgecolor="white",
                    linewidth=0.4,
                    label=f"{group} (n={len(selected)})",
                )
            axes[0].axhline(0, color="#BDBDBD", linewidth=0.6)
            axes[0].axvline(0, color="#BDBDBD", linewidth=0.6)
            axes[0].set(xlabel="LD1", ylabel="LD2", title="All-sample projection")
            axes[0].legend(frameon=False, title=group_label)
            self._clean_axes(axes[0])

            matrix = np.asarray(analysis["confusion_matrix"], dtype=float)
            image = axes[1].imshow(matrix, cmap="Blues", vmin=0)
            axes[1].set_xticks(range(len(classes)), classes)
            axes[1].set_yticks(range(len(classes)), classes)
            axes[1].set(
                xlabel=f"Predicted {group_label.lower()}",
                ylabel=f"True {group_label.lower()}",
                title=f"Held-out accuracy: {analysis['accuracy'] * 100:.1f}%",
            )
            for row in range(matrix.shape[0]):
                for column in range(matrix.shape[1]):
                    axes[1].text(column, row, f"{int(matrix[row, column])}", ha="center", va="center", fontsize=9)
            figure.colorbar(image, ax=axes[1], fraction=0.045, pad=0.03, label="Test samples")
            figure.suptitle(title, fontsize=11, fontweight="bold")
            for index, axis in enumerate(axes):
                axis.text(-0.16, 1.08, chr(65 + index), transform=axis.transAxes, fontweight="bold", fontsize=11)
            return figure

    def host_adaptation(
        self,
        rows: list[dict[str, Any]],
        *,
        metrics: list[str],
        group_key: str,
        host_key: str,
        title: str = "Host adaptation",
    ) -> Any:
        """Plot host metrics by group with observations, means, and SEM."""

        if not rows or not metrics:
            raise ValueError("rows and metrics must be non-empty.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        groups = sorted({str(row[group_key]) for row in rows})
        hosts = list(dict.fromkeys(str(row[host_key]) for row in rows))
        random = np.random.default_rng(1)
        host_positions = np.arange(len(hosts), dtype=float)
        offsets = np.linspace(-0.22, 0.22, len(groups)) if len(groups) > 1 else np.asarray([0.0])
        with mpl.rc_context(self._RC_STYLE):
            figure, axes = plt.subplots(1, len(metrics), figsize=(4.4 * len(metrics), 3.8), constrained_layout=True)
            axes = np.atleast_1d(axes)
            for panel, metric in enumerate(metrics):
                axis = axes[panel]
                for index, (group, offset) in enumerate(zip(groups, offsets, strict=True)):
                    means = []
                    errors = []
                    for host_position, host in enumerate(hosts):
                        valid_values = [
                            float(row[metric])
                            for row in rows
                            if str(row[group_key]) == group
                            and str(row[host_key]) == host
                            and row.get(metric) is not None
                        ]
                        values = np.asarray(valid_values, dtype=float)
                        means.append(float(values.mean()) if len(values) else float("nan"))
                        errors.append(
                            float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0
                        )
                        if len(values):
                            axis.scatter(
                                np.full(len(values), host_position + offset)
                                + random.uniform(-0.035, 0.035, len(values)),
                                values,
                                color=self.COLORS[index % len(self.COLORS)],
                                s=10,
                                alpha=0.25,
                                linewidth=0,
                            )
                    axis.errorbar(
                        host_positions + offset,
                        means,
                        yerr=errors,
                        color=self.COLORS[index % len(self.COLORS)],
                        marker=self.MARKERS[index % len(self.MARKERS)],
                        linewidth=1.0,
                        markersize=5,
                        capsize=2,
                        label=f"{group}",
                    )
                axis.set_xticks(host_positions, hosts, rotation=25, ha="right")
                axis.set(xlabel="Host", ylabel=self.METRIC_LABELS.get(metric.lower(), metric), title=metric)
                self._clean_axes(axis)
                axis.text(-0.15, 1.08, chr(65 + panel), transform=axis.transAxes, fontweight="bold", fontsize=11)
            axes[0].legend(frameon=False, title=self._format_group_label(group_key))
            figure.suptitle(title, fontsize=11, fontweight="bold")
            return figure

    def bland_altman_validation(
        self,
        panels: list[dict[str, Any]],
        *,
        title: str = "Method Validation: Bland-Altman and Residual Agreement",
    ) -> Any:
        """Create multi-panel Bland-Altman and residual agreement plots.

        Each dictionary in ``panels`` must supply:
        - ``metric``: str metric label (e.g. 'CAI', 'ENC', 'RSCU', 'GC3s')
        - ``reference``: list[float] reference or benchmark values
        - ``tool``: list[float] CodonKit calculated values
        """

        if not panels:
            raise ValueError("panels must be non-empty.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        columns = min(2, len(panels))
        rows = math.ceil(len(panels) / columns)
        with mpl.rc_context(self._RC_STYLE):
            figure, axes = plt.subplots(
                rows,
                columns,
                figsize=(7.2, 3.2 * rows),
                constrained_layout=True,
                squeeze=False,
            )
            for index, panel in enumerate(panels):
                axis = axes.flat[index]
                ref = np.asarray(panel["reference"], dtype=float)
                tool = np.asarray(panel["tool"], dtype=float)
                if len(ref) != len(tool) or len(ref) < 3:
                    plt.close(figure)
                    raise ValueError("reference and tool must contain at least three matching observations.")
                means = (ref + tool) / 2.0
                diffs = tool - ref
                bias = float(diffs.mean())
                sd = float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0
                upper_loa = bias + 1.96 * sd
                lower_loa = bias - 1.96 * sd

                correlation = np.corrcoef(ref, tool)[0, 1] if len(ref) > 1 else 1.0
                r_squared = float(correlation**2)

                axis.scatter(means, diffs, s=16, color="#0072B2", alpha=0.7, edgecolor="white", linewidth=0.3)
                axis.axhline(bias, color="#D55E00", linewidth=1.2, linestyle="-", label=f"Mean bias: {bias:+.4f}")
                axis.axhline(
                    upper_loa, color="#009E73", linewidth=1.0, linestyle="--", label=f"+1.96 SD: {upper_loa:+.4f}"
                )
                axis.axhline(
                    lower_loa, color="#009E73", linewidth=1.0, linestyle="--", label=f"-1.96 SD: {lower_loa:+.4f}"
                )

                metric_name = panel.get("metric", f"Metric {index + 1}")
                axis.set_xlabel(f"Mean ({metric_name})")
                axis.set_ylabel("Difference (CodonKit - Ref)")
                axis.set_title(f"{metric_name} (R² = {r_squared:.4f}, n = {len(ref)})")
                axis.legend(frameon=False, fontsize=6.5, loc="upper right")
                self._clean_axes(axis)

            for axis in axes.flat[len(panels) :]:
                axis.set_visible(False)

            figure.suptitle(title, fontsize=11, fontweight="bold")
            for index, axis in enumerate(axes.flat[: len(panels)]):
                axis.text(-0.15, 1.08, chr(65 + index), transform=axis.transAxes, fontweight="bold", fontsize=11)
            return figure

    def repeated_cv_distribution(
        self,
        lda_output: dict[str, Any],
        *,
        title: str = "Repeated Grouped Cross-Validation Distributions",
    ) -> Any:
        """Plot fold-level accuracy distributions across repeated CV iterations."""

        fold_results = lda_output.get("fold_results", [])
        if not fold_results:
            raise ValueError("lda_output must contain non-empty 'fold_results'.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(6.5, 3.6), constrained_layout=True)

            metrics = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced Accuracy"), ("macro_f1", "Macro F1")]
            positions = np.arange(len(metrics))
            data = [[float(row[key]) * 100 for row in fold_results] for key, _ in metrics]

            boxes = axis.boxplot(data, positions=positions, patch_artist=True, widths=0.45, showfliers=False)
            for idx, patch in enumerate(boxes["boxes"]):
                patch.set_facecolor(self.COLORS[idx % len(self.COLORS)])
                patch.set_alpha(0.4)
                patch.set_edgecolor(self.COLORS[idx % len(self.COLORS)])

            random = np.random.default_rng(1)
            for idx, values in enumerate(data):
                jitter = random.uniform(-0.1, 0.1, len(values))
                axis.scatter(
                    positions[idx] + jitter,
                    values,
                    s=14,
                    color=self.COLORS[idx % len(self.COLORS)],
                    alpha=0.6,
                    edgecolor="white",
                    linewidth=0.3,
                )

            summary = lda_output.get("summary", {})
            for idx, (key, _metric_label) in enumerate(metrics):
                if key in summary:
                    mean_val = summary[key]["mean"] * 100
                    sd_val = summary[key]["sd"] * 100
                    axis.text(
                        positions[idx],
                        min([min(d) for d in data]) - 3.0,
                        f"Mean: {mean_val:.1f}%\nSD: ±{sd_val:.1f}%",
                        ha="center",
                        va="top",
                        fontsize=7,
                    )

            axis.set_xticks(positions, [label for _, label in metrics])
            axis.set_ylabel("Held-Out Performance (%)")
            folds = lda_output.get("folds", 5)
            repeats = lda_output.get("repeats", 20)
            subtitle = f"({folds}-fold Stratified Grouped LDA, {repeats} repeats, n={len(fold_results)} folds)"
            axis.set_title(f"{title}\n{subtitle}")
            self._clean_axes(axis)
            return figure

    def coa_biplot(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str = "genotype",
        max_codons: int = 12,
        title: str = "Correspondence analysis of synonymous codon usage",
    ) -> Any:
        """Plot a 59-codon correspondence-analysis biplot of samples and top codons."""

        if len(results) < 3:
            raise ValueError("Correspondence analysis requires at least three sequences.")
        if max_codons < 1:
            raise ValueError("max_codons must be positive.")
        plt, np = self._matplotlib()
        mpl = self._mpl()
        from .comparative import ComparativeAnalyzer

        code = self._resolve_genetic_code(results)
        codons = _degenerate_codons(code)
        matrix = [[max(0.0, float(result.rscu.get(codon, 0.0))) for codon in codons] for result in results]
        coa = ComparativeAnalyzer().correspondence_analysis(matrix, components=2)
        row_coords = np.asarray(coa["row_coordinates"], dtype=float)
        col_coords = np.asarray(coa["column_coordinates"], dtype=float)
        explained = [float(val) for val in coa["explained_inertia"]]
        if row_coords.ndim != 2 or row_coords.shape[1] < 2 or col_coords.ndim != 2 or col_coords.shape[1] < 2:
            raise ValueError("Correspondence analysis could not estimate two axes.")
        sample_radius = float(np.max(np.abs(row_coords[:, :2])))
        if sample_radius < 1e-12:
            raise ValueError("Correspondence analysis requires synonymous codon variation across sequences.")

        base_colors = {"A": "#E69F00", "C": "#0072B2", "G": "#009E73", "T": "#CC79A7"}
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(7.4, 5.5), constrained_layout=True)
            groups = sorted({str(result.metadata.get(group_key, "Unknown")) for result in results})
            group_handles: list[Any] = []
            for index, group in enumerate(groups):
                selected = [
                    pos
                    for pos, result in enumerate(results)
                    if str(result.metadata.get(group_key, "Unknown")) == group
                ]
                handle = axis.scatter(
                    row_coords[selected, 0],
                    row_coords[selected, 1],
                    color=self.COLORS[index % len(self.COLORS)],
                    marker=self.MARKERS[index % len(self.MARKERS)],
                    s=30,
                    alpha=0.80,
                    edgecolor="white",
                    linewidth=0.45,
                    label=f"{group} (n={len(selected)})",
                    zorder=3,
                )
                group_handles.append(handle)

            strength = np.linalg.norm(col_coords[:, :2], axis=1)
            selected_codons = np.argsort(strength)[-min(max_codons, len(codons)) :]
            codon_radius = max(float(np.max(strength[selected_codons])), 1e-12)
            scale = 0.75 * sample_radius / codon_radius
            scaled_points: list[tuple[float, float]] = []
            codon_labels: list[Any] = []
            present_bases: set[str] = set()
            for position in selected_codons:
                codon = codons[int(position)]
                third_base = codon[2]
                present_bases.add(third_base)
                x_val, y_val = col_coords[int(position), :2] * scale
                scaled_points.append((float(x_val), float(y_val)))
                color = base_colors[third_base]
                axis.annotate(
                    "",
                    xy=(x_val, y_val),
                    xytext=(0.0, 0.0),
                    arrowprops={"arrowstyle": "->", "color": color, "linewidth": 0.85, "alpha": 0.78},
                    zorder=2,
                )
                axis.scatter(
                    [x_val],
                    [y_val],
                    marker="D",
                    s=18,
                    color=color,
                    edgecolor="black",
                    linewidth=0.35,
                    zorder=4,
                )
                codon_labels.append(
                    axis.text(
                        x_val * 1.06,
                        y_val * 1.06,
                        codon,
                        fontsize=6.3,
                        fontweight="bold",
                        color=color,
                        ha="center",
                        va="bottom" if y_val >= 0 else "top",
                        zorder=5,
                    )
                )

            x_extent = [*row_coords[:, 0], *(pt[0] * 1.08 for pt in scaled_points)]
            y_extent = [*row_coords[:, 1], *(pt[1] * 1.08 for pt in scaled_points)]
            x_span = max(float(max(x_extent) - min(x_extent)), 1e-3)
            y_span = max(float(max(y_extent) - min(y_extent)), 1e-3)
            axis.set_xlim(float(min(x_extent)) - 0.10 * x_span, float(max(x_extent)) + 0.10 * x_span)
            axis.set_ylim(float(min(y_extent)) - 0.10 * y_span, float(max(y_extent)) + 0.16 * y_span)

            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            placed_boxes: list[Any] = []
            ordered_labels = sorted(codon_labels, key=lambda lbl: lbl.get_position()[1], reverse=True)
            for label in ordered_labels:
                orig_x, orig_y = axis.transData.transform(label.get_position())
                direction = -1 if label.get_position()[1] >= 0 else 1
                for attempt in range(18):
                    shifted = axis.transData.inverted().transform((orig_x, orig_y + direction * 7.5 * attempt))
                    label.set_position((float(shifted[0]), float(shifted[1])))
                    box = label.get_window_extent(renderer=renderer).expanded(1.08, 1.15)
                    if not any(box.overlaps(prev) for prev in placed_boxes):
                        placed_boxes.append(box)
                        break

            axis.axhline(0, color="#BDBDBD", linewidth=0.6, zorder=0)
            axis.axvline(0, color="#BDBDBD", linewidth=0.6, zorder=0)
            axis.set_xlabel(f"Axis 1 ({explained[0] * 100:.1f}% inertia)")
            axis.set_ylabel(f"Axis 2 ({explained[1] * 100:.1f}% inertia)")
            axis.set_title(title)
            group_legend = axis.legend(
                handles=group_handles,
                frameon=False,
                title=self._format_group_label(group_key),
                loc="upper right",
            )
            axis.add_artist(group_legend)
            base_handles = [
                axis.scatter(
                    [],
                    [],
                    marker="D",
                    s=20,
                    color=base_colors[base],
                    edgecolor="black",
                    linewidth=0.35,
                    label=f"{base}3",
                )
                for base in ("A", "C", "G", "T")
                if base in present_bases
            ]
            if base_handles:
                axis.legend(handles=base_handles, frameon=False, title="Codon 3rd base", loc="lower left", ncol=2)
            self._clean_axes(axis)
            return figure

    def rscu_clustermap(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str = "genotype",
        method: str = "average",
        metric: str = "euclidean",
        title: str = "Hierarchically clustered 59-codon RSCU heatmap",
    ) -> Any:
        """Plot a two-way hierarchically clustered 59-codon RSCU heatmap with group strip."""

        if len(results) < 2:
            raise ValueError("RSCU clustermap requires at least two sequences.")
        try:
            from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
        except ImportError as exc:
            raise OptionalDependencyError(
                "Hierarchical clustermaps require CodonKit[analysis] with SciPy."
            ) from exc
        plt, np = self._matplotlib()
        mpl = self._mpl()
        from matplotlib.patches import Patch

        code = self._resolve_genetic_code(results)
        codons = _degenerate_codons(code)
        matrix = np.asarray(
            [[float(result.rscu.get(codon, 0.0)) for codon in codons] for result in results],
            dtype=float,
        )
        row_link = linkage(matrix, method=method, metric=metric)
        col_link = linkage(matrix.T, method=method, metric=metric)
        row_order = [int(idx) for idx in leaves_list(row_link)]
        col_order = [int(idx) for idx in leaves_list(col_link)]
        ordered_matrix = matrix[np.ix_(row_order, col_order)]
        ordered_results = [results[idx] for idx in row_order]
        ordered_codons = [codons[idx] for idx in col_order]

        group_values = [str(res.metadata.get(group_key, "Unknown")) for res in ordered_results]
        unique_groups = sorted(set(group_values))
        palette = {grp: self.COLORS[idx % len(self.COLORS)] for idx, grp in enumerate(unique_groups)}
        rgb_strip = np.asarray([[mpl.colors.to_rgb(palette[grp])] for grp in group_values], dtype=float)

        fig_height = max(4.8, min(11.5, 2.4 + 0.22 * len(ordered_results)))
        with mpl.rc_context(self._RC_STYLE):
            figure = plt.figure(figsize=(11.4, fig_height))
            grid = figure.add_gridspec(
                2,
                3,
                width_ratios=(1.25, 0.20, 6.8),
                height_ratios=(1.25, max(3.2, fig_height - 1.5)),
                hspace=0.04,
                wspace=0.03,
            )
            figure.subplots_adjust(left=0.04, right=0.88, top=0.86, bottom=0.14)

            ax_corner = figure.add_subplot(grid[0, 0:2])
            ax_corner.axis("off")
            cax = ax_corner.inset_axes([0.08, 0.36, 0.82, 0.22])

            ax_col_dendro = figure.add_subplot(grid[0, 2])
            if float(np.max(col_link[:, 2])) > 0.0:
                dendrogram(
                    col_link,
                    ax=ax_col_dendro,
                    orientation="top",
                    no_labels=True,
                    color_threshold=0.0,
                    above_threshold_color="#4D4D4D",
                )
                ax_col_dendro.set_xlim(0.0, 10.0 * len(ordered_codons))
            else:
                ax_col_dendro.set_xlim(0.0, 10.0 * len(ordered_codons))
                ax_col_dendro.set_ylim(0.0, 1.0)
            ax_col_dendro.axis("off")

            ax_row_dendro = figure.add_subplot(grid[1, 0])
            if float(np.max(row_link[:, 2])) > 0.0:
                dendrogram(
                    row_link,
                    ax=ax_row_dendro,
                    orientation="left",
                    no_labels=True,
                    color_threshold=0.0,
                    above_threshold_color="#4D4D4D",
                )
                ax_row_dendro.set_ylim(10.0 * len(ordered_results), 0.0)
            else:
                ax_row_dendro.set_xlim(1.0, 0.0)
                ax_row_dendro.set_ylim(10.0 * len(ordered_results), 0.0)
            ax_row_dendro.axis("off")

            ax_strip = figure.add_subplot(grid[1, 1])
            ax_strip.imshow(rgb_strip, aspect="auto", interpolation="nearest")
            ax_strip.set_xticks([0], [self._format_group_label(group_key)], rotation=90, fontsize=6.8)
            ax_strip.set_yticks([])
            for spine in ax_strip.spines.values():
                spine.set_visible(False)

            ax_heatmap = figure.add_subplot(grid[1, 2])
            vmax = max(2.0, float(ordered_matrix.max())) if ordered_matrix.size else 2.0
            image = ax_heatmap.imshow(
                ordered_matrix,
                cmap="viridis",
                vmin=0.0,
                vmax=vmax,
                aspect="auto",
                interpolation="nearest",
            )
            ax_heatmap.set_xticks(range(len(ordered_codons)), ordered_codons, rotation=90, fontsize=6.3)
            ax_heatmap.set_xlabel("Synonymous codon")
            if len(ordered_results) <= 45:
                ax_heatmap.yaxis.tick_right()
                ax_heatmap.yaxis.set_label_position("right")
                ax_heatmap.set_yticks(
                    range(len(ordered_results)),
                    [res.identifier for res in ordered_results],
                    fontsize=6.5,
                )
            else:
                ax_heatmap.set_yticks([])
                ax_heatmap.yaxis.set_label_position("right")
                ax_heatmap.set_ylabel(f"Sequences (n={len(ordered_results)})")

            colorbar = figure.colorbar(image, cax=cax, orientation="horizontal")
            colorbar.set_label("RSCU", fontsize=7.0)
            cax.tick_params(labelsize=6.2)

            group_counts = Counter(group_values)
            legend_handles = [
                Patch(facecolor=palette[grp], edgecolor="none", label=f"{grp} (n={group_counts[grp]})")
                for grp in unique_groups
            ]
            figure.legend(
                handles=legend_handles,
                title=self._format_group_label(group_key),
                frameon=False,
                loc="upper center",
                bbox_to_anchor=(0.53, 0.945),
                ncol=min(4, len(unique_groups)),
                fontsize=7.0,
                title_fontsize=7.5,
            )
            figure.suptitle(title, y=0.985, fontsize=11, fontweight="bold")
            return figure

    def positional_dinucleotides(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str = "genotype",
        pairs: Sequence[str] = ("CG", "TA", "TG", "CA"),
        null_summary: Mapping[str, Mapping[str, float | None]] | None = None,
        title: str = "Positional dinucleotide observed/expected profiles",
    ) -> Any:
        """Plot Overall, Pos 1-2, Pos 2-3, and Pos 3-1 (bridge) dinucleotide O/E across groups."""

        if not results:
            raise ValueError("results must be non-empty.")
        normalized_pairs = [pair.upper().replace("U", "T") for pair in pairs]
        if not normalized_pairs or any(len(pair) != 2 or set(pair) - set("ACGT") for pair in normalized_pairs):
            raise ValueError("pairs must contain one or more valid two-letter A/C/G/T dinucleotides.")
        plt, np = self._matplotlib()
        mpl = self._mpl()

        groups = sorted({str(result.metadata.get(group_key, "Unknown")) for result in results})
        categories = [
            ("overall", "Overall"),
            ("pos12", "Pos 1-2"),
            ("pos23", "Pos 2-3"),
            ("bridge", "Pos 3-1\n(bridge)"),
        ]
        x_positions = np.arange(len(categories), dtype=float)
        offsets = np.linspace(-0.16, 0.16, len(groups)) if len(groups) > 1 else np.asarray([0.0])

        if len(normalized_pairs) <= 3:
            rows, cols = 1, len(normalized_pairs)
            figsize = (3.4 * cols, 3.7)
        else:
            cols = 2
            rows = math.ceil(len(normalized_pairs) / cols)
            figsize = (8.0, 3.0 * rows)

        with mpl.rc_context(self._RC_STYLE):
            figure, axes = plt.subplots(rows, cols, figsize=figsize, constrained_layout=True, squeeze=False)
            for panel_idx, pair in enumerate(normalized_pairs):
                axis = axes.flat[panel_idx]
                if null_summary and pair in null_summary:
                    pair_null = null_summary[pair]
                    ci_low = pair_null.get("ci_low")
                    ci_high = pair_null.get("ci_high")
                    if ci_low is not None and ci_high is not None:
                        axis.axhspan(
                            float(ci_low),
                            float(ci_high),
                            color="#9E9E9E",
                            alpha=0.22,
                            zorder=0,
                            label="95% shuffle null",
                        )
                for grp_idx, (group, offset) in enumerate(zip(groups, offsets, strict=True)):
                    selected = [
                        res for res in results if str(res.metadata.get(group_key, "Unknown")) == group
                    ]
                    per_result = [_extract_positional_dinucleotide_oe(res, pair) for res in selected]
                    means: list[float] = []
                    sems: list[float] = []
                    for cat_key, _ in categories:
                        valid = [
                            float(val)
                            for entry in per_result
                            if (val := entry.get(cat_key)) is not None and math.isfinite(float(val))
                        ]
                        if valid:
                            arr = np.asarray(valid, dtype=float)
                            means.append(float(arr.mean()))
                            sems.append(float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0)
                        else:
                            means.append(float("nan"))
                            sems.append(0.0)
                    axis.errorbar(
                        x_positions + offset,
                        means,
                        yerr=sems,
                        color=self.COLORS[grp_idx % len(self.COLORS)],
                        marker=self.MARKERS[grp_idx % len(self.MARKERS)],
                        markersize=4.5,
                        linewidth=1.05,
                        capsize=2.0,
                        label=f"{group} (n={len(selected)})",
                        zorder=3,
                    )
                axis.axhline(1.25, color="#B2182B", linestyle="--", linewidth=0.85, label="Overrepresented (>1.25)")
                axis.axhline(0.78, color="#666666", linestyle=":", linewidth=0.85, label="Underrepresented (<0.78)")
                axis.axhline(1.0, color="#D9D9D9", linestyle="-", linewidth=0.5, zorder=0)
                axis.set_xticks(x_positions, [label for _, label in categories])
                axis.set_ylabel("Observed/expected ratio")
                display_pair = "CpG (CG)" if pair == "CG" else "UpA (TA)" if pair == "TA" else pair
                axis.set_title(display_pair, fontweight="bold")
                if len(normalized_pairs) > 1:
                    axis.text(
                        -0.15,
                        1.06,
                        chr(65 + panel_idx),
                        transform=axis.transAxes,
                        fontweight="bold",
                        fontsize=10,
                    )
                self._clean_axes(axis)

            for extra_axis in axes.flat[len(normalized_pairs) :]:
                extra_axis.set_visible(False)

            handles, labels = axes.flat[0].get_legend_handles_labels()
            dedup: dict[str, Any] = {}
            for handle, label in zip(handles, labels, strict=True):
                dedup.setdefault(label, handle)
            figure.legend(
                list(dedup.values()),
                list(dedup.keys()),
                frameon=False,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.04),
                ncol=min(4, len(dedup)),
            )
            figure.suptitle(title, fontsize=11, fontweight="bold")
            return figure

    def metagene_ramp(
        self,
        results: list[AnalysisResult],
        *,
        group_key: str = "genotype",
        max_codons: int = 50,
        window_key: str = "cai",
        title: str = "5' to 3' metagene adaptation profile",
    ) -> Any:
        """Plot 5'-to-3' group-mean sliding-window adaptation trajectory with ±1 SEM ribbon."""

        if not results:
            raise ValueError("results must be non-empty.")
        if max_codons < 1:
            raise ValueError("max_codons must be positive.")
        grouped_series: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        group_seq_counts: dict[str, int] = Counter()
        for result in results:
            windows = result.sliding_windows.get(window_key, [])
            if not windows:
                continue
            per_pos: dict[int, list[float]] = defaultdict(list)
            for item in windows:
                start_pos = int(round(float(item.get("start_codon", 0))))
                metric_val = item.get(window_key, item.get("value"))
                if 1 <= start_pos <= max_codons and metric_val is not None and math.isfinite(float(metric_val)):
                    per_pos[start_pos].append(float(metric_val))
            if not per_pos:
                continue
            group = str(result.metadata.get(group_key, "Unknown"))
            group_seq_counts[group] += 1
            for pos, vals in per_pos.items():
                grouped_series[group][pos].append(sum(vals) / len(vals))

        if not grouped_series:
            raise ValueError(
                f"Metagene ramp requires at least one result with sliding_windows[{window_key!r}] "
                f"within the first {max_codons} codons."
            )

        plt, np = self._matplotlib()
        mpl = self._mpl()
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(7.4, 4.0), constrained_layout=True)
            for idx, group in enumerate(sorted(grouped_series)):
                pos_map = grouped_series[group]
                xs = np.asarray(sorted(pos_map), dtype=float)
                means = np.asarray([float(np.mean(pos_map[int(pos)])) for pos in xs], dtype=float)
                sems = np.asarray(
                    [
                        float(np.std(pos_map[int(pos)], ddof=1) / math.sqrt(len(pos_map[int(pos)])))
                        if len(pos_map[int(pos)]) > 1
                        else 0.0
                        for pos in xs
                    ],
                    dtype=float,
                )
                color = self.COLORS[idx % len(self.COLORS)]
                marker = self.MARKERS[idx % len(self.MARKERS)] if len(xs) <= 25 else None
                axis.plot(
                    xs,
                    means,
                    color=color,
                    linewidth=1.5,
                    marker=marker,
                    markersize=3.5,
                    label=f"{group} (n={group_seq_counts[group]})",
                    zorder=3,
                )
                axis.fill_between(xs, means - sems, means + sems, color=color, alpha=0.20, linewidth=0, zorder=2)

            ylabel = self.METRIC_LABELS.get(
                window_key.lower(),
                window_key.upper()
                if window_key.lower() in {"cai", "tai", "enc", "fop", "cbi", "rcdi"}
                else window_key.replace("_", " "),
            )
            axis.set(xlabel="Starting codon position (5' to 3')", ylabel=ylabel, title=title)
            axis.legend(frameon=False, title=self._format_group_label(group_key))
            self._clean_axes(axis)
            return figure

    def optimal_codon_volcano(
        self,
        optimal_analysis: Mapping[str, Any],
        *,
        title: str = "Putative optimal codon discovery (ΔRSCU)",
    ) -> Any:
        """Plot ΔRSCU versus -log10(FDR q-value) highlighting GC/AT ending and optimal codons."""

        codons_data = list(optimal_analysis.get("codons", []))
        if not codons_data:
            raise ValueError("optimal_analysis must contain a non-empty 'codons' collection.")
        alpha = float(optimal_analysis.get("alpha", 0.05))
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1.")
        plt, _ = self._matplotlib()
        mpl = self._mpl()

        parsed_rows: list[dict[str, Any]] = []
        for row in codons_data:
            codon = str(row["codon"]).upper().replace("U", "T")
            delta = float(row["delta_rscu"])
            raw_q = row.get("q_value")
            q_val = float(raw_q) if raw_q is not None and math.isfinite(float(raw_q)) else 1.0
            neg_log10_q = -math.log10(max(q_val, 1e-300))
            parsed_rows.append(
                {
                    "codon": codon,
                    "delta_rscu": delta,
                    "neg_log10_q": neg_log10_q,
                    "optimal": bool(row.get("optimal", False)),
                    "gc_ending": codon[-1] in {"C", "G"},
                }
            )

        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
            specs = (
                (True, "#0072B2", "o", "GC-ending (C/G)"),
                (False, "#D55E00", "s", "AT-ending (A/T)"),
            )
            for gc_flag, color, marker, label in specs:
                non_opt = [r for r in parsed_rows if r["gc_ending"] == gc_flag and not r["optimal"]]
                opt_pts = [r for r in parsed_rows if r["gc_ending"] == gc_flag and r["optimal"]]
                if non_opt:
                    axis.scatter(
                        [r["delta_rscu"] for r in non_opt],
                        [r["neg_log10_q"] for r in non_opt],
                        color=color,
                        marker=marker,
                        s=26,
                        alpha=0.62,
                        edgecolor="white",
                        linewidth=0.4,
                        label=label,
                        zorder=2,
                    )
                if opt_pts:
                    axis.scatter(
                        [r["delta_rscu"] for r in opt_pts],
                        [r["neg_log10_q"] for r in opt_pts],
                        color=color,
                        marker=marker,
                        s=62,
                        alpha=0.92,
                        edgecolor="black",
                        linewidth=0.95,
                        label=f"{label} (optimal)" if not non_opt else None,
                        zorder=4,
                    )

            if any(r["optimal"] for r in parsed_rows):
                axis.scatter(
                    [],
                    [],
                    color="#EAEAEA",
                    marker="o",
                    s=58,
                    edgecolor="black",
                    linewidth=0.95,
                    label="Putative optimal",
                )

            threshold_y = -math.log10(alpha)
            axis.axvline(0.0, color="#666666", linestyle="--", linewidth=0.85, zorder=1)
            axis.axhline(
                threshold_y,
                color="#B2182B",
                linestyle="--",
                linewidth=0.85,
                zorder=1,
                label=f"FDR α = {alpha:g}",
            )

            all_x = [r["delta_rscu"] for r in parsed_rows] + [0.0]
            all_y = [r["neg_log10_q"] for r in parsed_rows] + [threshold_y]
            x_span = max(max(all_x) - min(all_x), 0.2)
            y_span = max(max(all_y) - min(all_y), 1.0)
            axis.set_xlim(min(all_x) - 0.08 * x_span, max(all_x) + 0.10 * x_span)
            axis.set_ylim(-0.04 * y_span, max(all_y) + 0.16 * y_span)

            text_labels: list[Any] = []
            for row in parsed_rows:
                if row["optimal"]:
                    text_labels.append(
                        axis.text(
                            row["delta_rscu"],
                            row["neg_log10_q"] + 0.025 * y_span,
                            row["codon"],
                            fontsize=6.5,
                            fontweight="bold",
                            ha="center",
                            va="bottom",
                            zorder=5,
                        )
                    )
            if text_labels:
                figure.canvas.draw()
                renderer = figure.canvas.get_renderer()
                placed: list[Any] = []
                for lbl in sorted(text_labels, key=lambda item: item.get_position()[1], reverse=True):
                    orig_x, orig_y = axis.transData.transform(lbl.get_position())
                    for attempt in range(14):
                        shifted = axis.transData.inverted().transform((orig_x, orig_y + 6.5 * attempt))
                        lbl.set_position((float(shifted[0]), float(shifted[1])))
                        box = lbl.get_window_extent(renderer=renderer).expanded(1.06, 1.12)
                        if not any(box.overlaps(prev) for prev in placed):
                            placed.append(box)
                            break

            axis.set(xlabel="ΔRSCU (high − low expression)", ylabel="-log10(FDR q-value)", title=title)
            axis.legend(frameon=False, loc="best")
            self._clean_axes(axis)
            return figure

    def optimization_summary(
        self,
        opt_result: Any,
        *,
        window: int = 15,
        title: str = "Synonymous sequence design trade-offs",
    ) -> Any:
        """Plot candidate GC-vs-CAI trade-offs, sliding-window GC%, and wild-type comparison."""

        candidates = list(getattr(opt_result, "candidates", []))
        source_sequence = str(getattr(opt_result, "source_sequence", ""))
        if not candidates or not source_sequence:
            raise ValueError("opt_result must contain source_sequence and at least one candidate.")
        if window < 1:
            raise ValueError("window must be positive.")
        plt, np = self._matplotlib()
        mpl = self._mpl()

        code = GeneticCode.from_ncbi(int(getattr(opt_result, "genetic_code", 1)))
        wt_codons, wt_metrics = _optimization_wildtype_metrics(opt_result)
        top = min(candidates, key=lambda item: int(item.rank))
        top_codons = _sense_codons_from_sequence(str(top.sequence), code)
        wt_x, wt_gc_win = _sliding_gc_percent(wt_codons, window)
        top_x, top_gc_win = _sliding_gc_percent(top_codons, window)

        with mpl.rc_context(self._RC_STYLE):
            figure = plt.figure(figsize=(11.2, 3.8), constrained_layout=True)
            grid = figure.add_gridspec(1, 3, width_ratios=(1.05, 1.15, 1.05))
            ax_scatter = figure.add_subplot(grid[0, 0])
            ax_window = figure.add_subplot(grid[0, 1])
            ax_bars = figure.add_subplot(grid[0, 2])

            others = [cand for cand in candidates if cand is not top]
            if others:
                ax_scatter.scatter(
                    [float(cand.gc) * 100.0 for cand in others],
                    [float(cand.cai) for cand in others],
                    color=self.COLORS[0],
                    marker="o",
                    s=34,
                    alpha=0.78,
                    edgecolor="white",
                    linewidth=0.45,
                    label="Candidates",
                    zorder=3,
                )
            ax_scatter.scatter(
                [float(top.gc) * 100.0],
                [float(top.cai)],
                color=self.COLORS[1],
                marker="D",
                s=76,
                edgecolor="black",
                linewidth=0.9,
                label="Rank 1",
                zorder=5,
            )
            for cand in candidates:
                ax_scatter.annotate(
                    f"#{cand.rank}",
                    (float(cand.gc) * 100.0, float(cand.cai)),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=6.2,
                    color="#333333",
                )
            config = getattr(opt_result, "config", None)
            target_gc = getattr(config, "target_gc", None)
            if isinstance(target_gc, (int, float)):
                ax_scatter.axvline(
                    float(target_gc) * 100.0,
                    color="#009E73",
                    linestyle="--",
                    linewidth=0.85,
                    label="Target GC",
                )
            ax_scatter.set(xlabel="GC (%)", ylabel="CAI", title="Candidate trade-offs")
            ax_scatter.legend(frameon=False, loc="best")
            self._clean_axes(ax_scatter)

            ax_window.plot(
                wt_x,
                wt_gc_win,
                color="#7A7A7A",
                linestyle="--",
                linewidth=1.2,
                label="Wild-type",
            )
            ax_window.plot(
                top_x,
                top_gc_win,
                color=self.COLORS[0],
                linestyle="-",
                linewidth=1.5,
                label="Rank 1",
            )
            eff_win = min(window, max(1, len(wt_codons)))
            ax_window.set(
                xlabel="Starting codon",
                ylabel="Window GC (%)",
                title=f"Sliding-window GC (w={eff_win})",
            )
            ax_window.legend(frameon=False, loc="best")
            self._clean_axes(ax_window)

            metric_labels = ["CAI", "GC", "CpG O/E", "UpA O/E"]
            wt_vals = [wt_metrics["cai"], wt_metrics["gc"], wt_metrics["cpg"], wt_metrics["upa"]]
            top_vals = [
                float(top.cai),
                float(top.gc),
                float(top.cpg_representation),
                float(top.upa_representation),
            ]
            bar_x = np.arange(len(metric_labels), dtype=float)
            bar_w = 0.35
            wt_bars = ax_bars.bar(
                bar_x - bar_w / 2, wt_vals, width=bar_w, color="#7A7A7A", alpha=0.85, label="Wild-type"
            )
            top_bars = ax_bars.bar(
                bar_x + bar_w / 2, top_vals, width=bar_w, color=self.COLORS[0], alpha=0.90, label="Rank 1"
            )
            ax_bars.bar_label(wt_bars, fmt="%.2f", padding=2, fontsize=5.8)
            ax_bars.bar_label(top_bars, fmt="%.2f", padding=2, fontsize=5.8)
            upper_bar = max([*wt_vals, *top_vals, 1.0])
            ax_bars.set_ylim(0.0, upper_bar * 1.20)
            ax_bars.set_xticks(bar_x, metric_labels)
            ax_bars.set(ylabel="Metric value", title="Wild-type vs. Rank 1")
            ax_bars.legend(frameon=False, loc="upper right")
            self._clean_axes(ax_bars)

            for panel_idx, panel_ax in enumerate((ax_scatter, ax_window, ax_bars)):
                panel_ax.text(
                    -0.15,
                    1.07,
                    chr(65 + panel_idx),
                    transform=panel_ax.transAxes,
                    fontweight="bold",
                    fontsize=11,
                )
            figure.suptitle(title, fontsize=11, fontweight="bold")
            return figure

    def save(self, figure: Any, path: str | Path, *, dpi: int = 600) -> Path:
        """Save a publication figure as PNG, TIFF, PDF, or SVG."""

        destination = Path(path)
        if destination.suffix.lower() not in {".png", ".tif", ".tiff", ".pdf", ".svg"}:
            raise ValueError("Publication figures must use PNG, TIFF, PDF, or SVG.")
        mpl = self._mpl()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with mpl.rc_context(self._RC_STYLE):
            figure.savefig(destination, dpi=dpi, bbox_inches="tight", facecolor="white")
        return destination
