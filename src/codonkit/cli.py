"""
CodonKit Command-Line Interface

This module provides commands for coding-sequence analysis,
multi-host comparison, reference construction/cataloging, and constrained
optimization or deoptimization. It also exposes MAFFT/trimAL/IQ-TREE/FastTree
phylogenetics with ETE3-backed static tree and temporal-diagnostic figures.
CLI workflows use the same public Python API as direct Python calls and write
reproducible, structured output directories.

Commands:
    - analyze: Analyze one sequence or a batch input file.
    - compare: Compare sequences against multiple host reference profiles.
    - optimize: Generate ranked synonymous sequence candidates.
    - phylogeny: Align sequences, infer an ML tree, and optionally time-scale it.
    - reference: Build, inspect, list, or validate codon reference profiles.

Functions:
    - build_parser: Construct the documented argument parser.
    - main: Execute the requested subcommand and return a process status.

:Created: July 20, 2026
:Updated: July 20, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

import argparse
import csv
import functools
import inspect
import json
import shlex
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .__version__ import __author__, __version__
from .aggregation import CDSAggregator
from .analyzer import AnalysisConfig, analyzer_from_reference_files
from .comparative import ComparativeAnalyzer
from .exceptions import CodonKitError, OptionalDependencyError, SequenceValidationError
from .genetic_code import GeneticCode
from .metrics.adaptation import AdaptationMetrics
from .models import AnalysisResult, ValidationConfig
from .optimizer import CodonOptimizer, OptimizationConfig
from .parsers import SequenceParser
from .phylo_visualization import ETE3TreePlotter
from .phylogenetics import PhylogeneticAnalyzer, TemporalAnalyzer
from .references import ReferenceManager
from .reporting import ReportGenerator
from .visualization import PlotManager, PublicationPlotManager


@dataclass(slots=True)
class _TraitRecord:
    """Lightweight AnalysisResult-compatible trait carrier reconstructed from JSON."""

    identifier: str
    metrics: dict[str, Any] = field(default_factory=dict)
    dinucleotide_odds: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level parser and its subcommands."""

    parser = argparse.ArgumentParser(
        prog="codonkit",
        description="Codon usage, host adaptation, evolutionary analysis, and synonymous sequence design.",
    )
    parser.add_argument("--version", action="version", version=f"CodonKit {__version__} ({__author__})")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="Analyze a sequence or supported batch file.")
    _add_analysis_arguments(analyze)
    analyze.set_defaults(handler=_run_analyze)

    compare = subparsers.add_parser("compare", help="Compare sequences against multiple host references.")
    _add_analysis_arguments(compare)
    compare.set_defaults(handler=_run_analyze)

    phylogeny = subparsers.add_parser("phylogeny", help="Infer and visualize a maximum-likelihood phylogeny.")
    phylogeny.add_argument("input", help="Input FASTA or supported sequence file.")
    phylogeny.add_argument("--format", choices=("fasta", "genbank", "csv", "tsv", "zip"))
    phylogeny.add_argument("--metadata", help="CSV/TSV metadata joined by identifier.")
    phylogeny.add_argument("--metadata-id-column", default="identifier")
    phylogeny.add_argument("--group-key", default="group", help="Metadata field used to color tips.")
    phylogeny.add_argument("--date-key", help="Metadata field containing decimal sampling years.")
    phylogeny.add_argument("--temporal", action="store_true", help="Run deterministic temporal diagnostics.")
    phylogeny.add_argument(
        "--permutations",
        type=int,
        default=0,
        help="Number of date-randomization permutations for --temporal.",
    )
    phylogeny.add_argument(
        "--strata-key",
        help="Metadata field used to stratify temporal date permutations (e.g. genotype).",
    )
    phylogeny.add_argument("--seed", type=int, default=1, help="Random seed for temporal permutations.")
    phylogeny.add_argument("--output", "-o", default="codonkit_phylogeny")
    phylogeny.add_argument("--tree-method", choices=("iqtree", "fasttree"), default="iqtree")
    phylogeny.add_argument("--align-method", choices=("auto", "linsi", "einsi", "fftnsi", "fftns"), default="auto")
    phylogeny.add_argument(
        "--align-mode",
        choices=("nucleotide", "codon", "protein"),
        default="nucleotide",
        help="Alignment space for phylogenetic inference (default: nucleotide).",
    )
    phylogeny.add_argument(
        "--trait-results",
        help="Optional analysis.json file to render tree_with_heatmap figures.",
    )
    phylogeny.add_argument("--model", default="MFP", help="IQ-TREE model or ModelFinder setting.")
    phylogeny.add_argument("--bootstrap", type=int, default=1000)
    phylogeny.add_argument("--threads", type=int, default=1)
    phylogeny.add_argument("--no-trim", action="store_true", help="Skip trimAL alignment trimming.")
    phylogeny.set_defaults(handler=_run_phylogeny)

    optimize = subparsers.add_parser("optimize", help="Optimize or deoptimize a coding sequence.")
    optimize.add_argument("input", help="Input FASTA path or pasted coding sequence.")
    optimize.add_argument("--reference", required=True, help="Reference profile JSON/CSV/TSV.")
    optimize.add_argument("--output", "-o", default="codonkit_optimization", help="Output directory.")
    optimize.add_argument(
        "--direction",
        choices=("optimize", "deoptimize", "match", "harmonize"),
        default="optimize",
    )
    optimize.add_argument(
        "--donor-reference",
        help="Donor reference profile required for --direction harmonize.",
    )
    optimize.add_argument(
        "--preset",
        choices=("ecoli_expression", "mammalian_mrna", "golden_gate", "viral_cpg_deoptimize"),
        help="Named sequence-design preset.",
    )
    optimize.add_argument(
        "--penalize-5prime-structure",
        action="store_true",
        help="Penalize strong 5' mRNA secondary structure.",
    )
    optimize.add_argument(
        "--plots",
        action="store_true",
        help="Write optimization_summary.png and optimization_summary.pdf figures.",
    )
    optimize.add_argument("--candidates", type=int, default=5)
    optimize.add_argument("--iterations", type=int, default=5000)
    optimize.add_argument("--seed", type=int, default=1)
    optimize.add_argument(
        "--genetic-code",
        type=int,
        default=None,
        help="NCBI genetic code table ID (default: sequence annotation or reference profile code).",
    )
    optimize.add_argument("--target-gc", type=float)
    optimize.add_argument("--gc-tolerance", type=float, default=0.05)
    optimize.add_argument("--avoid-motif", action="append", default=[])
    optimize.add_argument("--preserve-motif", action="append", default=[])
    optimize.add_argument("--remove-site", action="append", default=[])
    optimize.add_argument("--add-site", action="append", default=[])
    optimize.add_argument("--max-homopolymer", type=int, default=6)
    optimize.add_argument("--target-cpg", type=float)
    optimize.add_argument("--target-upa", type=float)
    optimize.set_defaults(handler=_run_optimize)

    reference = subparsers.add_parser("reference", help="Build or inspect reference profiles.")
    reference_sub = reference.add_subparsers(dest="reference_command", required=True)
    reference_list = reference_sub.add_parser("list", help="List bundled profiles.")
    reference_list.set_defaults(handler=_run_reference_list)
    reference_build = reference_sub.add_parser("build", help="Build a profile from CDS, Kazusa, or CoCoPUTs input.")
    reference_build.add_argument("input")
    reference_build.add_argument("--name", required=True)
    reference_build.add_argument("--output", "-o", required=True)
    reference_build.add_argument(
        "--input-format",
        choices=("cds", "kazusa", "cocoputs"),
        default="cds",
        help="Reference input format (default: cds).",
    )
    reference_build.add_argument(
        "--species",
        help="Optional species filter for CoCoPUTs tables.",
    )
    reference_build.add_argument("--source", default="user CDS set")
    reference_build.add_argument("--reference-version", default="1")
    reference_build.add_argument(
        "--genetic-code",
        type=int,
        default=None,
        help="NCBI genetic code table ID (default: sequence annotation or 1).",
    )
    reference_build.set_defaults(handler=_run_reference_build)
    reference_show = reference_sub.add_parser("show", help="Validate and print a profile.")
    reference_show.add_argument("input")
    reference_show.set_defaults(handler=_run_reference_show)
    reference_trna = reference_sub.add_parser(
        "trna-weights",
        help="Derive tAI codon weights from a 2-column CSV/TSV of anticodon or codon counts.",
    )
    reference_trna.add_argument("input", help="Two-column CSV/TSV of anticodon or codon counts.")
    reference_trna.add_argument("--output", "-o", required=True, help="Output JSON weights file.")
    reference_trna.add_argument(
        "--kingdom",
        choices=("eukaryote", "bacteria"),
        default="eukaryote",
        help="Wobble-pairing kingdom rules (default: eukaryote).",
    )
    reference_trna.add_argument(
        "--input-key",
        choices=("anticodon", "codon"),
        default="anticodon",
        help="Identifier type in the first column (default: anticodon).",
    )
    reference_trna.add_argument("--genetic-code", type=int, default=1)
    reference_trna.set_defaults(handler=_run_reference_trna_weights)
    return parser


def _add_analysis_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach shared sequence-analysis options to a subcommand parser."""

    parser.add_argument("input", help="FASTA, GenBank, CSV/TSV, ZIP, or pasted sequence.")
    parser.add_argument("--format", choices=("fasta", "genbank", "csv", "tsv", "zip"))
    parser.add_argument("--gff", help="Optional GFF3 annotation file when input is a genome FASTA.")
    parser.add_argument("--threads", type=int, default=1, help="Worker processes for batch analysis.")
    parser.add_argument("--metadata", help="CSV/TSV metadata joined to sequence identifiers.")
    parser.add_argument("--metadata-id-column", default="identifier")
    parser.add_argument("--aggregate-by", help="Metadata field identifying isolates for genome-wide CDS pooling.")
    parser.add_argument("--gene-key", default="gene", help="Metadata field containing gene names.")
    parser.add_argument(
        "--focus-gene",
        action="append",
        default=[],
        help="Gene to report separately during aggregation; repeat as needed.",
    )
    parser.add_argument("--reference", help="Target reference profile JSON/CSV/TSV.")
    parser.add_argument(
        "--host", action="append", default=[], help="Host reference profile; repeat for multiple hosts."
    )
    parser.add_argument("--output", "-o", default="codonkit_results", help="Output directory.")
    parser.add_argument("--formats", default="json,csv,html", help="Comma-separated json,csv,tsv,xlsx,html,pdf.")
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Write static figures and optional self-contained interactive HTML.",
    )
    parser.add_argument(
        "--plot-formats",
        default="png",
        help="Comma-separated plot formats: png,pdf,svg,tif,tiff,html (default: png).",
    )
    parser.add_argument(
        "--plot-group-key",
        default="genotype",
        help="Metadata field used to group publication plots (default: genotype).",
    )
    parser.add_argument(
        "--rscu-preference-threshold",
        type=float,
        default=1.6,
        help="Group-mean RSCU threshold used by the preferred-codon UpSet plot (default: 1.6).",
    )
    parser.add_argument(
        "--upset-max-intersections",
        type=int,
        default=20,
        help="Maximum number of preferred-codon intersections to display (default: 20).",
    )
    parser.add_argument(
        "--genetic-code",
        type=int,
        default=None,
        help="NCBI genetic code table ID (default: sequence annotation or 1).",
    )
    parser.add_argument("--frame", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--no-require-start", action="store_true")
    parser.add_argument("--no-require-stop", action="store_true")
    parser.add_argument("--ambiguous", choices=("reject", "skip", "allow"), default="reject")
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--simulate-cai", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--lenient", action="store_true", help="Return invalid reports instead of stopping at validation errors."
    )


def _load_trait_records(path: str | Path) -> list[_TraitRecord]:
    """Load serialized AnalysisResult JSON records into lightweight trait objects."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("--trait-results must reference a non-empty JSON array of analysis results.")
    records: list[_TraitRecord] = []
    for item in payload:
        if not isinstance(item, dict) or "identifier" not in item:
            raise ValueError("Each entry in --trait-results JSON must contain an 'identifier'.")
        records.append(
            _TraitRecord(
                identifier=str(item["identifier"]),
                metrics=dict(item.get("metrics") or {}),
                dinucleotide_odds=dict(item.get("dinucleotide_odds") or {}),
                metadata=dict(item.get("metadata") or {}),
            )
        )
    return records


def _run_phylogeny(args: argparse.Namespace) -> int:
    """Run alignment, ML inference, ETE3 plotting, and optional temporal analysis."""

    if args.temporal and not args.date_key:
        raise ValueError("--date-key is required with --temporal.")
    parser = SequenceParser()
    records = parser.parse(args.input, fmt=args.format)
    if args.metadata:
        records = parser.attach_metadata(records, args.metadata, identifier_column=args.metadata_id_column)
    output = Path(args.output)
    run = PhylogeneticAnalyzer().run(
        records,
        output / "inference",
        name="phylogeny",
        align_method=args.align_method,
        align_mode=args.align_mode,
        tree_method=args.tree_method,
        trim=not args.no_trim,
        trim_required=not args.no_trim,
        model=args.model,
        bootstrap=args.bootstrap,
        threads=args.threads,
    )
    groups = {record.identifier: str(record.metadata.get(args.group_key, "Unknown")) for record in records}
    plotter = ETE3TreePlotter()
    plt, _ = plotter._matplotlib()
    figures = output / "figures"
    tree_figure = plotter.tree(run.tree, groups=groups, title="Maximum-likelihood phylogeny")
    try:
        for suffix in ("png", "pdf"):
            plotter.save(tree_figure, figures / f"phylogeny.{suffix}", dpi=600)
    finally:
        plt.close(tree_figure)
    report: dict[str, object] = {"phylogeny": run.to_dict()}
    dated_tree: Any = None
    if args.temporal:
        if not args.date_key:
            raise ValueError("--date-key is required with --temporal.")
        dates: dict[str, float] = {}
        for record in records:
            try:
                dates[record.identifier] = float(record.metadata[args.date_key])
            except (KeyError, TypeError, ValueError):
                continue
        temporal = TemporalAnalyzer()
        strata = (
            {record.identifier: str(record.metadata.get(args.strata_key, "Unknown")) for record in records}
            if args.strata_key
            else None
        )
        signal = temporal.temporal_signal(
            run.tree,
            dates,
            strata=strata,
            optimize_root=True,
            permutations=args.permutations,
            random_seed=args.seed,
        )
        dated_tree = temporal.date_tree(run.tree, signal)
        time_figure = plotter.tree(
            dated_tree,
            groups=groups,
            title="Exploratory strict-clock time tree",
            time_scaled=True,
        )
        signal_figure = plotter.temporal_signal(signal, groups=groups)
        trajectory_figure = plotter.lineage_through_time(
            {"All samples": temporal.lineage_through_time(dated_tree)}
        )
        try:
            for stem, figure in (
                ("time_tree", time_figure),
                ("temporal_signal", signal_figure),
                ("lineage_through_time", trajectory_figure),
            ):
                for suffix in ("png", "pdf"):
                    plotter.save(figure, figures / f"{stem}.{suffix}", dpi=600)
        finally:
            for figure in (time_figure, signal_figure, trajectory_figure):
                plt.close(figure)
        dated_tree.write(
            format=1,
            features=["calendar_date", "observed_date", "fitted_date"],
            outfile=str(output / "inference" / "phylogeny.dated.nwk"),
        )
        report["temporal_signal"] = signal.to_dict()
        report["temporal_warning"] = (
            "Root-to-tip strict-clock and LTT outputs are exploratory, deterministic estimates."
        )
    if args.trait_results:
        trait_records = _load_trait_records(args.trait_results)
        effective_groups = dict(groups)
        for trait_rec in trait_records:
            is_unknown = effective_groups.get(trait_rec.identifier, "Unknown") == "Unknown"
            if is_unknown and args.group_key in trait_rec.metadata:
                effective_groups[trait_rec.identifier] = str(trait_rec.metadata[args.group_key])
        heatmap_fig = plotter.tree_with_heatmap(
            dated_tree if dated_tree is not None else run.tree,
            trait_records,
            groups=effective_groups,
            time_scaled=dated_tree is not None,
        )
        try:
            for suffix in ("png", "pdf"):
                plotter.save(heatmap_fig, figures / f"tree_with_heatmap.{suffix}", dpi=600)
        finally:
            plt.close(heatmap_fig)
        report["trait_heatmap"] = {
            "source": str(args.trait_results),
            "figures": ["figures/tree_with_heatmap.png", "figures/tree_with_heatmap.pdf"],
        }
    output.mkdir(parents=True, exist_ok=True)
    (output / "phylogeny.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Phylogenetic analysis complete; results: {output}")
    return 0


def _run_analyze(args: argparse.Namespace) -> int:
    """Execute analysis or multi-host comparison and write selected outputs."""

    if getattr(args, "command", None) == "compare" and not args.host:
        raise ValueError("At least one --host profile is required for 'codonkit compare'.")
    if args.focus_gene and not args.aggregate_by:
        raise ValueError("--focus-gene requires --aggregate-by.")
    formats = {item.strip().lower() for item in args.formats.split(",") if item.strip()}
    supported = {"json", "csv", "tsv", "xlsx", "html", "pdf"}
    unknown = formats - supported
    if unknown:
        raise ValueError(f"Unsupported output formats: {', '.join(sorted(unknown))}")

    validation_kwargs: dict[str, Any] = {
        "reading_frame": args.frame,
        "require_start": not args.no_require_start,
        "require_stop": not args.no_require_stop,
        "ambiguous_policy": args.ambiguous,
        "allow_partial": args.partial,
    }
    if args.genetic_code is not None:
        validation_kwargs["genetic_code"] = args.genetic_code
    validation = ValidationConfig(**validation_kwargs)
    config = AnalysisConfig(
        validation=validation,
        sliding_window=args.window,
        sliding_step=args.step,
        simulate_cai=args.simulate_cai,
        random_seed=args.seed,
        strict=not args.lenient,
        threads=args.threads,
    )
    analyzer = analyzer_from_reference_files(args.reference, args.host, config=config)
    parser = SequenceParser()
    if getattr(args, "gff", None):
        records = parser.parse_gff_fasta(args.input, args.gff)
    else:
        records = parser.parse(args.input, fmt=args.format)
    if not records:
        raise SequenceValidationError("No sequence records were found in input.")
    if args.metadata:
        records = parser.attach_metadata(records, args.metadata, identifier_column=args.metadata_id_column)

    output = Path(args.output)
    reporter = ReportGenerator()
    focus_plot_targets: list[tuple[Path, list[AnalysisResult]]] = []
    if args.aggregate_by:
        isolate_results = CDSAggregator(analyzer).analyze(
            records,
            isolate_key=args.aggregate_by,
            gene_key=args.gene_key,
            focus_genes=tuple(args.focus_gene),
        )
        output.mkdir(parents=True, exist_ok=True)
        genome_results = [result.genome_result for result in isolate_results]
        gene_results = [gene_result for result in isolate_results for gene_result in result.gene_results]
        _write_result_set(reporter, genome_results, output / "genome_wide", formats)
        _write_result_set(reporter, gene_results, output / "per_gene", formats)
        for focus_gene in args.focus_gene:
            focused = [
                gene_result for result in isolate_results for gene_result in result.focus_gene_results[focus_gene]
            ]
            safe_name = "".join(
                character if character.isalnum() or character in "-_" else "_" for character in focus_gene
            )
            focus_output = output / f"focus_{safe_name}"
            _write_result_set(reporter, focused, focus_output, formats)
            focus_plot_targets.append((focus_output, focused))
        (output / "aggregation.json").write_text(
            json.dumps([result.to_dict() for result in isolate_results], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        results = genome_results
        analyzed_message = f"Aggregated {len(gene_results)} CDS(s) across {len(genome_results)} isolate(s)"
    else:
        results = analyzer.analyze_many(records, threads=args.threads)
        output.mkdir(parents=True, exist_ok=True)
        _write_result_set(reporter, results, output, formats)
        analyzed_message = f"Analyzed {len(results)} sequence(s)"

    if args.plots:
        plot_formats = {item.strip().lower() for item in args.plot_formats.split(",") if item.strip()}
        _write_plots(
            results,
            output / ("genome_wide" if args.aggregate_by else ""),
            group_key=args.plot_group_key,
            formats=plot_formats,
            rscu_preference_threshold=args.rscu_preference_threshold,
            upset_max_intersections=args.upset_max_intersections,
        )
        for focus_output, focused in focus_plot_targets:
            _write_plots(
                focused,
                focus_output,
                group_key=args.plot_group_key,
                formats=plot_formats,
                rscu_preference_threshold=args.rscu_preference_threshold,
                upset_max_intersections=args.upset_max_intersections,
            )
    (output / "command.txt").write_text(" ".join(shlex.quote(item) for item in sys.argv) + "\n", encoding="utf-8")
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{analyzed_message}; results: {output}")
    return 0


def _write_result_set(
    reporter: ReportGenerator,
    results: list[AnalysisResult],
    output: Path,
    formats: set[str],
) -> None:
    """Write one consistently named result set in selected formats."""

    output.mkdir(parents=True, exist_ok=True)
    writers = {
        "json": lambda: reporter.write_json(results, output / "analysis.json"),
        "csv": lambda: reporter.write_table(results, output / "summary.csv"),
        "tsv": lambda: reporter.write_table(results, output / "summary.tsv"),
        "xlsx": lambda: reporter.write_excel(results, output / "analysis.xlsx"),
        "html": lambda: reporter.write_html(results, output / "report.html"),
        "pdf": lambda: reporter.write_pdf(results, output / "report.pdf"),
    }
    for output_format in sorted(formats):
        writers[output_format]()


def _write_plots(
    results: list[AnalysisResult],
    output: Path,
    *,
    group_key: str = "genotype",
    formats: set[str] | None = None,
    rscu_preference_threshold: float = 1.6,
    upset_max_intersections: int = 20,
) -> None:
    """Write interactive and publication-ready plots for a result set.

    Static outputs use Matplotlib and require no browser. Optional interactive
    HTML uses Plotly only when explicitly requested and embeds its JavaScript;
    it does not require Kaleido, Chrome automation, or internet access.
    """

    selected_formats = formats or {"png"}
    supported_formats = {"png", "pdf", "svg", "tif", "tiff", "html"}
    unknown_formats = selected_formats - supported_formats
    if unknown_formats:
        raise ValueError(f"Unsupported plot formats: {', '.join(sorted(unknown_formats))}")

    output.mkdir(parents=True, exist_ok=True)
    generated: dict[str, list[str]] = {}
    skipped: dict[str, str] = {}
    if "html" in selected_formats:
        interactive = PlotManager()
        interactive_figures = {
            "rscu_heatmap_interactive": interactive.rscu_heatmap(results),
            "enc_gc3_interactive": interactive.enc_gc3(results),
            "neutrality_interactive": interactive.neutrality(results),
            "parity_rule_2_interactive": interactive.parity_rule_2(results),
        }
        if len(results) >= 3:
            try:
                interactive_figures["coa_interactive"] = interactive.coa_biplot(results, group_key=group_key)
            except (ValueError, OptionalDependencyError) as exc:
                skipped["coa_interactive"] = str(exc)
        else:
            skipped["coa_interactive"] = "Correspondence analysis requires at least three sequences."
        for result in results:
            if result.sliding_windows.get("cai"):
                safe_identifier = "".join(
                    character if character.isalnum() or character in "-_" else "_"
                    for character in result.identifier
                )
                interactive_figures[f"{safe_identifier}_sliding_cai_interactive"] = interactive.sliding_cai(result)
        for stem, figure in interactive_figures.items():
            destination = interactive.save(figure, output / f"{stem}.html")
            generated[stem] = [destination.name]

    static_formats = selected_formats - {"html"}
    if static_formats:
        publication = PublicationPlotManager()
        try:
            intersections = publication.codon_preference_intersections(
                results,
                group_key=group_key,
                threshold=rscu_preference_threshold,
            )
        except ValueError as exc:
            intersections = None
            skipped["codon_preference_upset"] = str(exc)
        if intersections is not None:
            with (output / "codon_preference_intersections.tsv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.writer(handle, delimiter="\t")
                writer.writerow(["rank", "size", "groups", "codons", "group_key", "rscu_threshold"])
                for intersection in intersections["intersections"]:
                    writer.writerow(
                        [
                            intersection["rank"],
                            intersection["size"],
                            ";".join(intersection["groups"]),
                            ";".join(intersection["codons"]),
                            group_key,
                            rscu_preference_threshold,
                        ]
                    )
        figure_builders: dict[str, Callable[[], Any]] = {
            "rscu_heatmap": lambda: publication.rscu_heatmap(results, group_key=group_key),
            "rscu_profiles": lambda: publication.rscu_profiles(results, group_key=group_key),
            "rscu_similarity_heatmap": lambda: publication.rscu_similarity_heatmap(
                results, group_key=group_key
            ),
            "evolutionary_diagnostics": lambda: publication.evolutionary_diagnostics(results, group_key=group_key),
            "composition_overview": lambda: publication.composition_overview(results, group_key=group_key),
            "dinucleotide_profiles": lambda: publication.dinucleotide_profiles(results, group_key=group_key),
            "dinucleotide_heatmap": lambda: publication.dinucleotide_heatmap(results, group_key=group_key),
            "positional_dinucleotides": lambda: publication.positional_dinucleotides(results, group_key=group_key),
        }
        if intersections is not None:
            figure_builders["codon_preference_upset"] = lambda: publication.codon_preference_upset(
                results,
                group_key=group_key,
                threshold=rscu_preference_threshold,
                max_intersections=upset_max_intersections,
            )
        if len(results) >= 3:
            figure_builders["rscu_pca_biplot"] = lambda: publication.rscu_pca_biplot(
                results, group_key=group_key
            )
            figure_builders["coa_biplot"] = lambda: publication.coa_biplot(results, group_key=group_key)
            figure_builders["rscu_clustermap"] = lambda: publication.rscu_clustermap(
                results, group_key=group_key
            )
            figure_builders["metric_correlation_heatmap"] = lambda: publication.metric_correlation_heatmap(results)
        else:
            skipped["rscu_pca_biplot"] = "RSCU PCA requires at least three sequences."
            skipped["coa_biplot"] = "Correspondence analysis requires at least three sequences."
            skipped["rscu_clustermap"] = "RSCU clustermap requires at least three sequences."
            skipped["metric_correlation_heatmap"] = "Metric correlations require at least three sequences."
        if any(result.sliding_windows.get("cai") for result in results):
            figure_builders["metagene_ramp"] = lambda: publication.metagene_ramp(results, group_key=group_key)
        else:
            skipped["metagene_ramp"] = "Metagene ramp requires sliding-window CAI profiles."
        if len(results) >= 8:
            figure_builders["optimal_codon_volcano"] = lambda: publication.optimal_codon_volcano(
                ComparativeAnalyzer().identify_optimal_codons(results)
            )
        else:
            skipped["optimal_codon_volcano"] = "Optimal codon volcano requires at least eight sequences."
        if any(result.host_comparisons for result in results):
            figure_builders["host_adaptation_landscape"] = lambda: publication.host_adaptation_landscape(
                results, group_key=group_key
            )
        else:
            skipped["host_adaptation_landscape"] = "No host references were supplied."
        for result in results:
            if result.sliding_windows.get("cai"):
                safe_identifier = "".join(
                    character if character.isalnum() or character in "-_" else "_"
                    for character in result.identifier
                )
                figure_builders[f"{safe_identifier}_sliding_cai"] = functools.partial(
                    publication.sliding_cai, result
                )
        plt, _ = publication._matplotlib()
        for stem, build_figure in figure_builders.items():
            try:
                figure = build_figure()
            except (ValueError, OptionalDependencyError) as exc:
                skipped[stem] = str(exc)
                continue
            try:
                generated[stem] = []
                for suffix in sorted(static_formats):
                    destination = publication.save(figure, output / f"{stem}.{suffix}", dpi=600)
                    generated[stem].append(destination.name)
            finally:
                plt.close(figure)
    (output / "plot_manifest.json").write_text(
        json.dumps(
            {
                "group_key": group_key,
                "formats": sorted(selected_formats),
                "generated": generated,
                "skipped": skipped,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _build_optimization_config(args: argparse.Namespace) -> OptimizationConfig:
    """Construct OptimizationConfig supporting named presets and optional structure flags."""

    config_cls: Any = OptimizationConfig
    field_names = set(getattr(OptimizationConfig, "__dataclass_fields__", {}).keys())
    from_preset_fn: Any = getattr(OptimizationConfig, "from_preset", None)
    if args.preset and callable(from_preset_fn):
        preset_kwargs: dict[str, Any] = {
            "candidates": args.candidates,
            "iterations": args.iterations,
            "seed": args.seed,
        }
        if args.target_gc is not None:
            preset_kwargs["target_gc"] = args.target_gc
        if args.target_cpg is not None:
            preset_kwargs["target_cpg"] = args.target_cpg
        if args.target_upa is not None:
            preset_kwargs["target_upa"] = args.target_upa
        if args.penalize_5prime_structure:
            preset_kwargs["penalize_5prime_structure"] = True
        sig = inspect.signature(from_preset_fn)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        filtered_kwargs = (
            preset_kwargs
            if accepts_var_kw
            else {k: v for k, v in preset_kwargs.items() if k in sig.parameters}
        )
        config: OptimizationConfig = from_preset_fn(args.preset, **filtered_kwargs)
        if args.direction != "optimize":
            config.direction = args.direction  # type: ignore[assignment]
        if args.avoid_motif:
            config.avoid_motifs = tuple(dict.fromkeys((*config.avoid_motifs, *args.avoid_motif)))
        if args.preserve_motif:
            config.preserve_motifs = tuple(dict.fromkeys((*config.preserve_motifs, *args.preserve_motif)))
        if args.remove_site:
            config.remove_restriction_sites = tuple(
                dict.fromkeys((*config.remove_restriction_sites, *args.remove_site))
            )
        if args.add_site:
            config.add_restriction_sites = tuple(dict.fromkeys((*config.add_restriction_sites, *args.add_site)))
        if args.penalize_5prime_structure and hasattr(config, "penalize_5prime_structure"):
            setattr(config, "penalize_5prime_structure", True)  # noqa: B010
        return config

    kwargs: dict[str, Any] = {
        "direction": args.direction,
        "candidates": args.candidates,
        "iterations": args.iterations,
        "seed": args.seed,
        "target_gc": args.target_gc,
        "gc_tolerance": args.gc_tolerance,
        "avoid_motifs": tuple(args.avoid_motif),
        "preserve_motifs": tuple(args.preserve_motif),
        "remove_restriction_sites": tuple(args.remove_site),
        "add_restriction_sites": tuple(args.add_site),
        "max_homopolymer": args.max_homopolymer,
        "target_cpg": args.target_cpg,
        "target_upa": args.target_upa,
    }
    if "penalize_5prime_structure" in field_names:
        kwargs["penalize_5prime_structure"] = bool(args.penalize_5prime_structure)
    return config_cls(**kwargs)


def _run_optimize(args: argparse.Namespace) -> int:
    """Execute constrained synonymous design for one input record."""

    if args.direction == "harmonize" and not args.donor_reference:
        raise ValueError("--donor-reference is required for --direction harmonize.")
    manager = ReferenceManager()
    profile = manager.load(args.reference)
    donor_profile = manager.load(args.donor_reference, replace=True) if args.donor_reference else None
    records = SequenceParser().parse(args.input)
    if len(records) != 1:
        raise ValueError("Optimization accepts exactly one sequence per invocation.")
    raw_tt = records[0].metadata.get("transl_table")
    annotated_tt = int(str(raw_tt).strip()) if raw_tt is not None and str(raw_tt).strip() != "" else None
    if args.genetic_code is not None:
        if annotated_tt is not None and annotated_tt != args.genetic_code:
            raise SequenceValidationError(
                f"Sequence specifies transl_table={annotated_tt}, which conflicts with "
                f"--genetic-code {args.genetic_code}."
            )
        effective_code = args.genetic_code
    else:
        effective_code = annotated_tt if annotated_tt is not None else profile.genetic_code
    if profile.genetic_code != effective_code:
        raise ValueError(
            f"Reference {profile.name!r} uses genetic code {profile.genetic_code}, "
            f"which conflicts with sequence genetic code {effective_code}."
        )
    if donor_profile is not None and donor_profile.genetic_code != effective_code:
        raise ValueError(
            f"Donor reference {donor_profile.name!r} uses genetic code {donor_profile.genetic_code}, "
            f"which conflicts with sequence genetic code {effective_code}."
        )
    config = _build_optimization_config(args)
    optimizer = CodonOptimizer(
        profile.counts,
        genetic_code=effective_code,
        donor_counts=donor_profile.counts if donor_profile is not None else None,
    )
    result = optimizer.optimize(records[0].sequence, config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "optimization.json").write_text(
        json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    ReportGenerator().write_optimized_fasta(result, output / "optimized.fasta")
    if args.plots:
        pub = PublicationPlotManager()
        plt, _ = pub._matplotlib()
        summary_fig = pub.optimization_summary(result)
        try:
            for suffix in ("png", "pdf"):
                pub.save(summary_fig, output / f"optimization_summary.{suffix}", dpi=600)
        finally:
            plt.close(summary_fig)
    (output / "command.txt").write_text(" ".join(shlex.quote(item) for item in sys.argv) + "\n", encoding="utf-8")
    print(f"Generated {len(result.candidates)} candidate(s); results: {output}")
    return 0


def _run_reference_list(args: argparse.Namespace) -> int:
    """Print the bundled reference catalog."""

    print(json.dumps(ReferenceManager().list(), indent=2))
    return 0


def _run_reference_build(args: argparse.Namespace) -> int:
    """Build and persist a profile from CDS, Kazusa, or CoCoPUTs input."""

    manager = ReferenceManager()
    if args.input_format == "kazusa":
        effective_code = args.genetic_code if args.genetic_code is not None else 1
        profile = manager.from_kazusa(
            args.name,
            args.input,
            genetic_code=effective_code,
            version=args.reference_version,
            source=args.source,
        )
        summary_msg = f"Built Kazusa reference {profile.name!r}: {args.output}"
    elif args.input_format == "cocoputs":
        effective_code = args.genetic_code if args.genetic_code is not None else 1
        profile = manager.from_cocoputs(
            args.name,
            args.input,
            species=args.species,
            genetic_code=effective_code,
            version=args.reference_version,
            source=args.source,
        )
        summary_msg = f"Built CoCoPUTs reference {profile.name!r}: {args.output}"
    else:
        records = SequenceParser().parse(args.input)
        if args.genetic_code is not None:
            effective_code = args.genetic_code
        else:
            annotated_codes = {
                int(str(rec.metadata["transl_table"]).strip())
                for rec in records
                if rec.metadata.get("transl_table") is not None and str(rec.metadata.get("transl_table")).strip() != ""
            }
            if len(annotated_codes) > 1:
                raise SequenceValidationError(
                    f"Cannot build one reference profile from sequences with conflicting transl_table values: "
                    f"{sorted(annotated_codes)}."
                )
            effective_code = next(iter(annotated_codes)) if annotated_codes else 1
        profile = manager.from_sequences(
            args.name,
            records,
            genetic_code=effective_code,
            version=args.reference_version,
            source=args.source,
        )
        summary_msg = f"Built reference {profile.name!r} from {len(records)} sequence(s): {args.output}"
    manager.save(profile.name, args.output)
    print(summary_msg)
    return 0


def _read_two_column_counts(path: str | Path) -> dict[str, float]:
    """Read a headered or headerless two-column CSV/TSV of anticodon or codon counts."""

    source_path = Path(path)
    delimiter = "," if source_path.suffix.lower() == ".csv" else "\t"
    counts: dict[str, float] = {}
    with source_path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.reader(handle, delimiter=delimiter) if row and any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError("tRNA count table is empty.")
    start_idx = 0
    if len(rows[0]) >= 2:
        try:
            float(rows[0][1])
        except ValueError:
            start_idx = 1
    for row in rows[start_idx:]:
        if len(row) < 2:
            raise ValueError(f"Expected at least two columns in tRNA count table row: {row!r}")
        key = row[0].strip().upper()
        if not key:
            continue
        counts[key] = counts.get(key, 0.0) + float(row[1].strip())
    if not counts:
        raise ValueError("No valid tRNA or codon counts were found in input table.")
    return counts


def _run_reference_trna_weights(args: argparse.Namespace) -> int:
    """Calculate tAI codon weights from a 2-column tRNA count table and write JSON."""

    counts = _read_two_column_counts(args.input)
    adaptation = AdaptationMetrics(GeneticCode.from_ncbi(args.genetic_code))
    weights = adaptation.tai_weights_from_trna_counts(counts, kingdom=args.kingdom, input_key=args.input_key)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(weights, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote tRNA adaptation weights ({len(weights)} codons): {destination}")
    return 0


def _run_reference_show(args: argparse.Namespace) -> int:
    """Validate and display a reference profile."""

    manager = ReferenceManager()
    profile = manager.load(args.input)
    print(json.dumps(profile.to_dict(), indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and convert anticipated errors to concise status messages."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (CodonKitError, OSError, ValueError) as exc:
        parser.exit(2, f"codonkit: error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
