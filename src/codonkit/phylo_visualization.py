"""
CodonKit ETE3 Phylogenetic Visualization

This module converts ETE3 tree objects into publication-ready Matplotlib
figures. ETE3 supplies topology parsing, rooting, traversal, pruning, and node
metadata; Matplotlib supplies stable headless rendering to PNG and vector PDF
without requiring ETE3's optional Qt graphical stack.

The plotting methods preserve branch lengths, show optional support values,
use colorblind-safe group encodings, and distinguish deterministic time-tree
and lineage-through-time outputs from Bayesian chronograms or skyline plots.

Classes:
    - ETE3TreePlotter: Rectangular ML trees, time-scaled trees, root-to-tip
      regressions, and lineage-through-time trajectory figures.

:Created: July 20, 2026
:Updated: July 20, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .exceptions import OptionalDependencyError


class ETE3TreePlotter:
    """Render ETE3 phylogenies with consistent publication styling."""

    COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#7A7A7A", "#D55E00")
    MARKERS = ("o", "s", "^", "D", "P", "X")
    _RC_STYLE: dict[str, Any] = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }

    @staticmethod
    def _matplotlib() -> tuple[Any, Any]:
        """Import Matplotlib only when a plot is requested."""

        try:
            import matplotlib as mpl
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise OptionalDependencyError(
                "Phylogenetic plotting requires matplotlib; install the 'plot' extra."
            ) from exc
        return plt, mpl

    @staticmethod
    def _import_ete3() -> Any:
        """Import ETE3 Tree with Python >= 3.13 cgi compatibility."""
        import sys
        import types

        if "cgi" not in sys.modules:
            dummy_cgi = types.ModuleType("cgi")

            def _escape(text: str, quote: bool = True) -> str:
                return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

            setattr(dummy_cgi, "escape", _escape)  # noqa: B010
            sys.modules["cgi"] = dummy_cgi
        from ete3 import Tree

        return Tree

    @classmethod
    def _tree(cls, tree: str | Path | Any) -> Any:
        """Load or copy a tree through ETE3."""

        try:
            Tree = cls._import_ete3()
        except (ImportError, ModuleNotFoundError) as exc:
            raise OptionalDependencyError("Tree plotting requires ete3; install the 'phylo' extra.") from exc
        tree_object: Any = tree
        if hasattr(tree_object, "traverse"):
            return tree_object.copy(method="deepcopy")
        try:
            return Tree(str(tree), format=0)
        except Exception:
            return Tree(str(tree), format=1)

    @staticmethod
    def _coordinates(tree: Any, *, time_scaled: bool = False) -> tuple[dict[Any, float], dict[Any, float]]:
        """Calculate rectangular-tree x/y coordinates for all ETE3 nodes."""

        leaves = list(tree.iter_leaves())
        y = {leaf: float(len(leaves) - index - 1) for index, leaf in enumerate(leaves)}
        for node in tree.traverse("postorder"):
            if not node.is_leaf():
                y[node] = sum(y[child] for child in node.children) / len(node.children)
        if time_scaled:
            if any(not hasattr(node, "calendar_date") for node in tree.traverse()):
                raise ValueError("Every tree node must contain calendar_date for time-tree plotting.")
            x = {node: float(node.calendar_date) for node in tree.traverse()}
        else:
            x = {node: float(tree.get_distance(node)) for node in tree.traverse()}
        return x, y

    @staticmethod
    def _clean_axis(axis: Any) -> None:
        """Apply an open, outward-spine publication style."""

        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_position(("outward", 5))
        axis.spines["bottom"].set_position(("outward", 5))

    def tree(
        self,
        tree: str | Path | Any,
        *,
        groups: Mapping[str, str] | None = None,
        title: str = "Maximum-likelihood phylogeny",
        show_support: bool = True,
        minimum_support: float = 70.0,
        time_scaled: bool = False,
        label_tips: bool = True,
        align_tip_labels: bool = True,
        tip_font_size: float = 7.0,
        support_font_size: float = 6.5,
    ) -> Any:
        """Plot a branch-length or calendar-time rectangular phylogeny.

        Parameters:
            tree: Newick path/string or ETE3 tree.
            groups: Optional mapping from leaf name to genotype/group.
            show_support: Label internal support at or above ``minimum_support``.
            time_scaled: Use each node's ``calendar_date`` feature for x.
            label_tips: Show leaf names; disable for dense overview trees.
            align_tip_labels: Place names in one right-hand column connected
                to their terminal nodes by dotted leader lines.
            tip_font_size: Tip-label size in points. The default remains
                legible when a dense tree is reproduced at journal width.
            support_font_size: Internal branch-support label size in points.
        """

        loaded = self._tree(tree)
        if len(loaded) < 2:
            raise ValueError("A plotted phylogeny must contain at least two leaves.")
        plt, mpl = self._matplotlib()
        if tip_font_size <= 0 or support_font_size <= 0:
            raise ValueError("Tree label font sizes must be positive.")
        height = max(4.5, min(14.0, len(loaded) * (0.16 if label_tips else 0.08)))
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(9.2, height), constrained_layout=True)
            x, y = self._coordinates(loaded, time_scaled=time_scaled)
            x_span = max(x.values()) - min(x.values())
            label_x = max(x.values()) + max(x_span * 0.025, 1e-6)
            known_groups = (
                sorted({groups.get(leaf.name, "Unknown") for leaf in loaded.iter_leaves()}) if groups else []
            )
            palette = {group: self.COLORS[index % len(self.COLORS)] for index, group in enumerate(known_groups)}
            for node in loaded.traverse("preorder"):
                if node.is_leaf():
                    continue
                child_y = [y[child] for child in node.children]
                axis.plot([x[node], x[node]], [min(child_y), max(child_y)], color="#4D4D4D", linewidth=0.65)
                for child in node.children:
                    axis.plot([x[node], x[child]], [y[child], y[child]], color="#4D4D4D", linewidth=0.65)
                support = float(getattr(node, "support", 0.0))
                support_percent = support * 100 if 0 < support <= 1 else support
                visible_branch = not node.is_root() and abs(x[node] - x[node.up]) >= max(x_span * 0.008, 1e-12)
                if show_support and support_percent >= minimum_support and visible_branch:
                    axis.annotate(
                        f"{support_percent:.0f}",
                        xy=(x[node], y[node]),
                        xytext=(-3, 2),
                        textcoords="offset points",
                        ha="right",
                        va="bottom",
                        fontsize=support_font_size,
                        bbox={"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.75},
                    )
            for leaf in loaded.iter_leaves():
                group = groups.get(leaf.name, "Unknown") if groups else "Samples"
                color = palette.get(group, self.COLORS[0])
                axis.scatter(x[leaf], y[leaf], s=12, color=color, edgecolor="white", linewidth=0.25, zorder=3)
                if label_tips:
                    text_x = label_x if align_tip_labels else x[leaf]
                    if align_tip_labels:
                        axis.plot(
                            [x[leaf], label_x],
                            [y[leaf], y[leaf]],
                            color="#A6A6A6",
                            linestyle=(0, (1.2, 2.0)),
                            linewidth=0.45,
                            zorder=1,
                        )
                    axis.annotate(
                        leaf.name,
                        (text_x, y[leaf]),
                        xytext=(3, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=tip_font_size,
                        color=color,
                    )
            if groups:
                handles = [
                    axis.scatter([], [], s=18, color=palette[group], label=group, edgecolor="white", linewidth=0.3)
                    for group in known_groups
                ]
                axis.legend(
                    handles=handles,
                    title="Group",
                    frameon=False,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 1.005),
                    ncol=len(handles),
                    columnspacing=1.4,
                    handletextpad=0.45,
                    borderaxespad=0.0,
                    fontsize=8,
                    title_fontsize=8,
                )
            axis.set_yticks([])
            axis.set_xlabel("Calendar year" if time_scaled else "Substitutions per site")
            axis.set_title(title, fontweight="bold", pad=50 if groups else 10)
            self._clean_axis(axis)
            axis.spines["left"].set_visible(False)
        return figure

    def temporal_signal(
        self,
        analysis: Any,
        *,
        groups: Mapping[str, str] | None = None,
        title: str = "Root-to-tip temporal signal",
    ) -> Any:
        """Plot root-to-tip regression with sample identities and group encoding."""

        plt, mpl = self._matplotlib()
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(5.2, 3.8), constrained_layout=True)
            names = sorted(analysis.sample_dates, key=lambda key: analysis.sample_dates[key])
            known_groups = sorted({groups.get(name, "Unknown") for name in names}) if groups else ["Samples"]
            palette = {group: self.COLORS[index % len(self.COLORS)] for index, group in enumerate(known_groups)}
            for index, group in enumerate(known_groups):
                selected = [name for name in names if (groups.get(name, "Unknown") if groups else "Samples") == group]
                axis.scatter(
                    [analysis.sample_dates[name] for name in selected],
                    [analysis.root_to_tip[name] for name in selected],
                    color=palette[group],
                    marker=self.MARKERS[index % len(self.MARKERS)],
                    s=26,
                    alpha=0.78,
                    edgecolor="white",
                    linewidth=0.35,
                    label=f"{group} (n={len(selected)})",
                )
            limits = [min(analysis.sample_dates.values()), max(analysis.sample_dates.values())]
            axis.plot(
                limits,
                [analysis.intercept + analysis.rate * value for value in limits],
                color="#222222",
                linestyle="--",
                linewidth=1.0,
            )
            axis.text(
                0.02,
                0.98,
                f"rate = {analysis.rate:.3g} substitutions/site/year\n"
                f"R² = {analysis.r_squared:.3f}; p = {analysis.p_value:.3g}\n"
                f"fitted root = {analysis.root_date:.1f}",
                transform=axis.transAxes,
                va="top",
                fontsize=7,
            )
            axis.set(xlabel="Sampling year", ylabel="Root-to-tip divergence", title=title)
            axis.legend(frameon=False, loc="lower right", fontsize=7)
            self._clean_axis(axis)
        return figure

    def lineage_through_time(
        self,
        trajectories: Mapping[str, Mapping[str, Sequence[float]]],
        *,
        title: str = "Lineage-through-time trajectories",
        normalize: bool = True,
    ) -> Any:
        """Plot deterministic dated-tree lineage trajectories.

        This figure is an exploratory demographic proxy. It does not estimate
        effective population size and its lines are not Bayesian posterior
        medians or highest-posterior-density intervals.
        """

        if not trajectories:
            raise ValueError("At least one trajectory is required.")
        validated: list[tuple[str, list[float], list[float]]] = []
        for label, values in trajectories.items():
            times = list(values["time"])
            lineages = list(values["lineages"])
            if len(times) != len(lineages) or len(times) < 2:
                raise ValueError(f"Trajectory {label!r} has invalid time/lineage arrays.")
            validated.append((label, times, lineages))
        plt, mpl = self._matplotlib()
        with mpl.rc_context(self._RC_STYLE):
            figure, axis = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
            for index, (label, times, lineages) in enumerate(validated):
                denominator = max(lineages) if normalize else 1.0
                plotted = [value / denominator if denominator else 0.0 for value in lineages]
                axis.plot(
                    times,
                    plotted,
                    color=self.COLORS[index % len(self.COLORS)],
                    linestyle=("-", "--", "-.", ":")[index % 4],
                    linewidth=1.4,
                    label=label,
                )
            axis.set_xlabel("Calendar year")
            axis.set_ylabel("Relative lineages" if normalize else "Lineages")
            axis.set_title(title, fontweight="bold")
            axis.legend(
                frameon=False,
                loc="upper left",
                bbox_to_anchor=(1.01, 1.0),
                ncol=1,
                fontsize=7,
            )
            self._clean_axis(axis)
        return figure

    def tree_with_heatmap(
        self,
        tree: str | Path | Any,
        results: Sequence[Any],
        *,
        metrics: Sequence[str] = ("gc3s", "enc", "cpg_representation", "upa_representation"),
        groups: Mapping[str, str] | None = None,
        time_scaled: bool = False,
        standardize: bool = True,
        title: str = "Phylogeny and codon-usage trait matrix",
    ) -> Any:
        """Plot a rectangular phylogeny aligned tip-by-tip with a codon-usage trait heatmap."""

        if not metrics:
            raise ValueError("At least one metric is required for tree_with_heatmap.")
        loaded = self._tree(tree)
        if len(loaded) < 2:
            raise ValueError("A plotted phylogeny must contain at least two leaves.")
        result_by_id = {str(result.identifier): result for result in results}
        leaves = list(loaded.iter_leaves())
        matched_count = sum(1 for leaf in leaves if leaf.name in result_by_id)
        if matched_count < 2:
            raise ValueError("At least two tree leaves must match supplied analysis results.")

        plt, mpl = self._matplotlib()
        try:
            import numpy as np
        except ImportError as exc:
            raise OptionalDependencyError(
                "Phylogenetic trait heatmaps require numpy; install the 'phylo' extra."
            ) from exc

        metric_labels = {
            "gc": "GC",
            "gc1": "GC1",
            "gc2": "GC2",
            "gc3": "GC3",
            "gc3s": "GC3s",
            "enc": "ENC",
            "cai": "CAI",
            "rcdi": "RCDI",
            "fop": "Fop",
            "cbi": "CBI",
            "cpg_representation": "CpG O/E",
            "upa_representation": "UpA O/E",
        }

        n_leaves = len(leaves)
        ordered_leaves_by_y = list(reversed(leaves))
        raw_matrix = np.full((n_leaves, len(metrics)), np.nan, dtype=float)
        for row_idx, leaf in enumerate(ordered_leaves_by_y):
            res = result_by_id.get(leaf.name)
            if res is None:
                continue
            res_metrics = getattr(res, "metrics", {}) or {}
            res_dinuc = getattr(res, "dinucleotide_odds", {}) or {}
            for col_idx, metric in enumerate(metrics):
                val = res_metrics.get(metric)
                if val is None and metric == "cpg_representation":
                    val = res_dinuc.get("CG")
                elif val is None and metric == "upa_representation":
                    val = res_dinuc.get("TA")
                elif val is None and metric in res_dinuc:
                    val = res_dinuc.get(metric)
                if val is not None and isinstance(val, (int, float)) and np.isfinite(float(val)):
                    raw_matrix[row_idx, col_idx] = float(val)

        if standardize:
            plot_matrix = np.full_like(raw_matrix, np.nan)
            for col_idx in range(len(metrics)):
                col = raw_matrix[:, col_idx]
                finite_mask = np.isfinite(col)
                finite_vals = col[finite_mask]
                if len(finite_vals) > 1:
                    mean_val = float(finite_vals.mean())
                    sd_val = float(finite_vals.std(ddof=1))
                    plot_matrix[finite_mask, col_idx] = (
                        (finite_vals - mean_val) / sd_val if sd_val > 0 else 0.0
                    )
                elif len(finite_vals) == 1:
                    plot_matrix[finite_mask, col_idx] = 0.0
        else:
            plot_matrix = raw_matrix.copy()

        height = max(4.4, min(14.0, n_leaves * 0.24 + 1.6))
        width = max(8.8, 6.2 + 0.58 * len(metrics))
        with mpl.rc_context(self._RC_STYLE):
            figure = plt.figure(figsize=(width, height), constrained_layout=True)
            grid = figure.add_gridspec(
                1,
                2,
                width_ratios=(2.2, max(1.0, 0.38 * len(metrics))),
            )
            ax_tree = figure.add_subplot(grid[0, 0])
            ax_heat = figure.add_subplot(grid[0, 1], sharey=ax_tree)

            x, y = self._coordinates(loaded, time_scaled=time_scaled)
            x_min, x_max = min(x.values()), max(x.values())
            x_span = max(x_max - x_min, 1e-6)
            label_x = x_max + 0.025 * x_span
            known_groups = sorted({groups.get(leaf.name, "Unknown") for leaf in leaves}) if groups else []
            palette = {grp: self.COLORS[idx % len(self.COLORS)] for idx, grp in enumerate(known_groups)}

            for node in loaded.traverse("preorder"):
                if node.is_leaf():
                    continue
                child_y = [y[child] for child in node.children]
                ax_tree.plot([x[node], x[node]], [min(child_y), max(child_y)], color="#4D4D4D", linewidth=0.65)
                for child in node.children:
                    ax_tree.plot([x[node], x[child]], [y[child], y[child]], color="#4D4D4D", linewidth=0.65)

            for leaf in leaves:
                group = groups.get(leaf.name, "Unknown") if groups else "Samples"
                color = palette.get(group, self.COLORS[0])
                ax_tree.scatter(x[leaf], y[leaf], s=14, color=color, edgecolor="white", linewidth=0.25, zorder=3)
                ax_tree.plot(
                    [x[leaf], label_x],
                    [y[leaf], y[leaf]],
                    color="#A6A6A6",
                    linestyle=(0, (1.2, 2.0)),
                    linewidth=0.45,
                    zorder=1,
                )
                ax_tree.annotate(
                    leaf.name,
                    (label_x, y[leaf]),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left",
                    fontsize=7.0,
                    color=color,
                )

            ax_tree.set_xlim(x_min - 0.03 * x_span, x_max + 0.38 * x_span)
            ax_tree.set_ylim(-0.5, float(n_leaves) - 0.5)
            ax_tree.set_yticks([])
            ax_tree.set_xlabel("Calendar year" if time_scaled else "Substitutions per site")
            self._clean_axis(ax_tree)
            ax_tree.spines["left"].set_visible(False)

            if groups:
                handles = [
                    ax_tree.scatter(
                        [], [], s=18, color=palette[grp], label=grp, edgecolor="white", linewidth=0.3
                    )
                    for grp in known_groups
                ]
                ax_tree.legend(
                    handles=handles,
                    title="Group",
                    frameon=False,
                    loc="lower left",
                    bbox_to_anchor=(0.0, 1.01),
                    ncol=min(4, len(handles)),
                    fontsize=7.0,
                    title_fontsize=7.5,
                )

            if standardize:
                cmap = mpl.colormaps["RdBu_r"].with_extremes(bad="#EAEAEA")
                finite_abs = np.abs(plot_matrix[np.isfinite(plot_matrix)])
                vmax = max(2.0, float(finite_abs.max())) if finite_abs.size else 2.0
                vmin = -vmax
                cbar_label = "Trait Z-score"
            else:
                cmap = mpl.colormaps["viridis"].with_extremes(bad="#EAEAEA")
                finite_raw = plot_matrix[np.isfinite(plot_matrix)]
                vmin = float(finite_raw.min()) if finite_raw.size else 0.0
                vmax = float(finite_raw.max()) if finite_raw.size else 1.0
                if vmin == vmax:
                    vmax = vmin + 1.0
                cbar_label = "Trait value"

            image = ax_heat.imshow(
                plot_matrix,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                aspect="auto",
                origin="lower",
                interpolation="nearest",
                extent=(-0.5, len(metrics) - 0.5, -0.5, float(n_leaves) - 0.5),
            )
            display_labels = [metric_labels.get(m, m.replace("_", " ")) for m in metrics]
            ax_heat.set_xticks(range(len(metrics)), display_labels, rotation=35, ha="right")
            ax_heat.tick_params(axis="y", left=False, labelleft=False)
            for spine in ax_heat.spines.values():
                spine.set_visible(False)

            if n_leaves <= 35 and len(metrics) <= 6:
                span = max(vmax - vmin, 1e-9)
                for row_idx in range(n_leaves):
                    for col_idx in range(len(metrics)):
                        val = plot_matrix[row_idx, col_idx]
                        if not np.isfinite(val):
                            continue
                        if standardize:
                            text_color = "white" if abs(val) > 0.58 * vmax else "black"
                            formatted = f"{val:+.2f}"
                        else:
                            rel = (val - vmin) / span
                            text_color = "white" if rel < 0.42 else "black"
                            formatted = f"{val:.2f}"
                        ax_heat.text(
                            col_idx,
                            row_idx,
                            formatted,
                            ha="center",
                            va="center",
                            fontsize=6.2,
                            color=text_color,
                        )

            colorbar = figure.colorbar(image, ax=ax_heat, fraction=0.05, pad=0.03)
            colorbar.set_label(cbar_label)
            figure.suptitle(title, fontsize=11, fontweight="bold")
        return figure

    @staticmethod
    def save(figure: Any, destination: str | Path, *, dpi: int = 600) -> Path:
        """Save a figure with a transparent vector or high-resolution raster backend."""

        _, mpl = ETE3TreePlotter._matplotlib()
        output = Path(destination)
        output.parent.mkdir(parents=True, exist_ok=True)
        with mpl.rc_context(ETE3TreePlotter._RC_STYLE):
            figure.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
        return output
