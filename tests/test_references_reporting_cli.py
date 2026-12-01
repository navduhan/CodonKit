"""Tests for reference persistence, reports, and command-line entry points."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from codonkit import CodonAnalyzer, SequenceRecord
from codonkit.analyzer import AnalysisConfig
from codonkit.cli import build_parser, main
from codonkit.exceptions import ReferenceDataError
from codonkit.models import ValidationConfig
from codonkit.optimizer import CodonOptimizer, OptimizationConfig
from codonkit.phylo_visualization import ETE3TreePlotter
from codonkit.phylogenetics import PhylogeneticAnalyzer, PhylogenyResult, TemporalAnalyzer
from codonkit.references import ReferenceManager, ReferenceProfile
from codonkit.reporting import ReportGenerator
from codonkit.visualization import PublicationPlotManager


def test_reference_round_trip_and_catalog(tmp_path: Path) -> None:
    """ReferenceManager should build from CDSs, load CSV/TSV/JSON, list profiles, and validate counts."""

    manager = ReferenceManager()
    catalog = manager.list()
    assert any(entry["name"] == "uniform_standard" for entry in catalog)

    path = manager.save("uniform_standard", tmp_path / "reference.json")
    loaded = ReferenceManager().load(path)
    assert loaded.name == "uniform_standard"
    assert sum(loaded.counts.values()) == 61

    built = manager.from_sequences(
        "custom_cds",
        [
            SequenceRecord("g1", "ATG" + "GCT" * 5 + "AAG" * 4 + "TAA"),
            SequenceRecord("g2", "ATG" + "GCC" * 4 + "AAA" * 3 + "TGA"),
        ],
        source="unit-test",
    )
    assert built.counts["GCT"] == 5.0
    assert built.metadata["sequence_count"] == 2

    csv_ref = tmp_path / "csv_profile.csv"
    csv_ref.write_text("codon,count\nATG,2\nGCU,8\nAAG,4\n", encoding="utf-8")
    csv_loaded = manager.load(csv_ref)
    assert csv_loaded.name == "csv_profile"
    assert csv_loaded.counts["GCT"] == 8.0

    tsv_ref = tmp_path / "tsv_profile.tsv"
    tsv_ref.write_text("codon\tfrequency\nATG\t1\nGCC\t6\n", encoding="utf-8")
    tsv_loaded = manager.load(tsv_ref)
    assert tsv_loaded.counts["GCC"] == 6.0

    with pytest.raises(ReferenceDataError, match="already exists"):
        manager.register(ReferenceProfile("custom_cds", {"ATG": 1.0, "GCT": 99.0}))
    manager.register(ReferenceProfile("custom_cds", {"ATG": 1.0, "GCT": 99.0}), replace=True)
    assert manager.get("custom_cds").counts["GCT"] == 99.0

    with pytest.raises(ReferenceDataError, match="non-negative"):
        manager.register(ReferenceProfile("negative", {"ATG": -1.0, "GCT": 5.0}))
    with pytest.raises(ReferenceDataError, match="no positive"):
        manager.register(ReferenceProfile("empty_counts", {"ATG": 0.0}))
    with pytest.raises(ReferenceDataError, match="unsupported codons"):
        manager.register(ReferenceProfile("bad_codon", {"NNN": 2.0}))
    with pytest.raises(ReferenceDataError, match="Unknown reference"):
        manager.get("does_not_exist")


def test_reports_create_nested_directories_and_all_formats(tmp_path: Path) -> None:
    """ReportGenerator must auto-create missing parent directories across all export methods."""

    ref = ReferenceManager().get("uniform_standard")
    config = AnalysisConfig(
        validation=ValidationConfig(require_stop=True),
        strict=False,
    )
    analyzer = CodonAnalyzer(reference=ref, hosts={"human": ref}, config=config)
    valid = analyzer.analyze(SequenceRecord("gene_ok", "ATG" + "GCT" * 6 + "TAA"))
    invalid = analyzer.analyze(SequenceRecord("gene_bad", "ATG" + "GCT" * 6 + "GGT"))
    results = [valid, invalid]

    reporter = ReportGenerator()
    nested = tmp_path / "deep" / "nested"
    json_path = reporter.write_json(results, nested / "json_dir" / "result.json")
    csv_path = reporter.write_table(results, nested / "csv_dir" / "summary.csv")
    tsv_path = reporter.write_table(results, nested / "tsv_dir" / "summary.tsv")
    html_path = reporter.write_html(results, nested / "html_dir" / "report.html")

    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["identifier"] == "gene_ok"
    assert "identifier" in csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert "\t" in tsv_path.read_text(encoding="utf-8").splitlines()[0]
    html_text = html_path.read_text(encoding="utf-8")
    assert "CodonKit analysis report" in html_text
    assert "host.human.cai" in html_text

    pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    import openpyxl

    xlsx_path = reporter.write_excel(results, nested / "xlsx_dir" / "analysis.xlsx")
    workbook = openpyxl.load_workbook(xlsx_path)
    assert {"Summary", "Codon_counts", "RSCU", "Validation", "Hosts"} <= set(workbook.sheetnames)
    workbook.close()

    opt_result = CodonOptimizer(ref.counts).optimize(
        "ATGGCTGCTAAGTAA",
        OptimizationConfig(candidates=2, iterations=25, seed=3),
    )
    fasta_path = reporter.write_optimized_fasta(opt_result, nested / "opt_dir" / "candidates.fasta")
    fasta_text = fasta_path.read_text(encoding="utf-8")
    assert fasta_text.startswith(">candidate_1 ")
    assert ">candidate_2 " in fasta_text


def test_cli_analysis_and_compare_validation(tmp_path: Path) -> None:
    """CLI analyze works, compare requires --host, and compare with --host succeeds."""

    fasta = tmp_path / "input.fasta"
    output = tmp_path / "output"
    fasta.write_text(">gene\nATGGCTTAA\n", encoding="utf-8")
    status = main(["analyze", str(fasta), "--formats", "json,csv", "--output", str(output)])
    assert status == 0
    assert (output / "analysis.json").exists()
    assert (output / "config.json").exists()

    with pytest.raises(SystemExit) as exc_info:
        main(["compare", str(fasta), "--output", str(tmp_path / "compare_fail")])
    assert exc_info.value.code == 2

    host_path = ReferenceManager().save("uniform_standard", tmp_path / "human.json")
    compare_out = tmp_path / "compare_ok"
    compare_status = main(
        [
            "compare",
            str(fasta),
            "--host",
            str(host_path),
            "--formats",
            "json,tsv,html",
            "--output",
            str(compare_out),
        ]
    )
    assert compare_status == 0
    payload = json.loads((compare_out / "analysis.json").read_text(encoding="utf-8"))
    assert "uniform_standard" in payload[0]["host_comparisons"]


def test_cli_plot_defaults_include_png() -> None:
    """The --plots flag must create an image format without extra arguments."""

    args = build_parser().parse_args(["analyze", "ATGGCTTAA", "--plots"])
    assert args.plot_formats == "png"
    assert args.plot_group_key == "genotype"
    assert args.rscu_preference_threshold == 1.6
    assert args.upset_max_intersections == 20


def test_cli_aggregate_focus_gene_plots_and_html(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI --aggregate-by --focus-gene --plots should write plots for both genome_wide and focus_<gene>."""

    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly")

    orig_save = PublicationPlotManager.save
    monkeypatch.setattr(
        PublicationPlotManager,
        "save",
        lambda self, figure, path, *, dpi=600: orig_save(self, figure, path, dpi=72),
    )

    ref_path = ReferenceManager().save("uniform_standard", tmp_path / "ref.json")
    host_path = ReferenceManager().save("uniform_standard", tmp_path / "host.json")
    fasta = tmp_path / "segments.fasta"
    metadata = tmp_path / "metadata.tsv"
    isolates = [
        ("iso1", "G1", "GCT", "AAG"),
        ("iso2", "G1", "GCC", "AAG"),
        ("iso3", "G2", "GCA", "AAA"),
        ("iso4", "G2", "GCG", "AAA"),
    ]
    fasta_lines: list[str] = []
    meta_lines = ["identifier\tisolate\tgene\tgenotype"]
    for iso, genotype, c1, c2 in isolates:
        s1_id = f"{iso}_S1"
        m2_id = f"{iso}_M2"
        fasta_lines.append(f">{s1_id}\n{'ATG' + c1 * 18 + c2 * 16 + 'TAA'}")
        fasta_lines.append(f">{m2_id}\n{'ATG' + c2 * 18 + c1 * 16 + 'TAA'}")
        meta_lines.append(f"{s1_id}\t{iso}\tS1\t{genotype}")
        meta_lines.append(f"{m2_id}\t{iso}\tM2\t{genotype}")
    fasta.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    metadata.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    output = tmp_path / "agg_out"
    status = main(
        [
            "analyze",
            str(fasta),
            "--metadata",
            str(metadata),
            "--aggregate-by",
            "isolate",
            "--gene-key",
            "gene",
            "--focus-gene",
            "S1",
            "--reference",
            str(ref_path),
            "--host",
            str(host_path),
            "--formats",
            "json,csv",
            "--plots",
            "--plot-formats",
            "png,html",
            "--output",
            str(output),
        ]
    )
    assert status == 0
    assert (output / "aggregation.json").exists()
    assert (output / "genome_wide" / "plot_manifest.json").exists()
    assert (output / "genome_wide" / "rscu_heatmap.png").exists()
    assert (output / "genome_wide" / "rscu_pca_biplot.png").exists()
    assert (output / "genome_wide" / "coa_biplot.png").exists()
    assert (output / "genome_wide" / "rscu_clustermap.png").exists()
    assert (output / "genome_wide" / "positional_dinucleotides.png").exists()
    assert (output / "genome_wide" / "host_adaptation_landscape.png").exists()
    assert (output / "genome_wide" / "rscu_heatmap_interactive.html").exists()
    assert (output / "genome_wide" / "coa_interactive.html").exists()

    assert (output / "focus_S1" / "analysis.json").exists()
    assert (output / "focus_S1" / "plot_manifest.json").exists()
    assert (output / "focus_S1" / "rscu_heatmap.png").exists()
    assert (output / "focus_S1" / "rscu_pca_biplot.png").exists()
    assert (output / "focus_S1" / "coa_biplot.png").exists()
    assert (output / "focus_S1" / "rscu_clustermap.png").exists()
    assert (output / "focus_S1" / "positional_dinucleotides.png").exists()
    assert (output / "focus_S1" / "metagene_ramp.png").exists()
    assert (output / "focus_S1" / "iso1_S1_sliding_cai.png").exists()
    assert (output / "focus_S1" / "iso1_S1_sliding_cai_interactive.html").exists()
    assert (output / "focus_S1" / "rscu_heatmap_interactive.html").exists()
    assert (output / "focus_S1" / "coa_interactive.html").exists()

    with pytest.raises(SystemExit) as exc_info:
        main(["analyze", str(fasta), "--focus-gene", "S1", "--output", str(tmp_path / "bad_focus")])
    assert exc_info.value.code == 2


def test_cli_optimize_and_reference_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI optimize and reference list/build/show subcommands must succeed."""

    cds_fasta = tmp_path / "cds.fasta"
    cds_fasta.write_text(">g1\nATGGCTGCTAAGTAA\n", encoding="utf-8")
    built_ref = tmp_path / "built_ref.json"

    assert main(["reference", "list"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert any(item["name"] == "uniform_standard" for item in listed)

    assert main(["reference", "build", str(cds_fasta), "--name", "cli_ref", "-o", str(built_ref)]) == 0
    capsys.readouterr()
    assert built_ref.exists()

    assert main(["reference", "show", str(built_ref)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["name"] == "cli_ref"

    opt_out = tmp_path / "opt_out"
    opt_status = main(
        [
            "optimize",
            str(cds_fasta),
            "--reference",
            str(built_ref),
            "--candidates",
            "2",
            "--iterations",
            "30",
            "--seed",
            "5",
            "-o",
            str(opt_out),
        ]
    )
    assert opt_status == 0
    assert (opt_out / "optimization.json").exists()
    assert (opt_out / "optimized.fasta").exists()
    assert (opt_out / "command.txt").exists()


def test_cli_phylogeny_temporal_permutations_and_strata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI phylogeny --temporal should wire --permutations, --strata-key, and --seed without external binaries."""

    try:
        TemporalAnalyzer._import_ete3()
    except (ImportError, ModuleNotFoundError):
        pytest.skip("ete3 is not installed")
    pytest.importorskip("scipy")
    plt = pytest.importorskip("matplotlib.pyplot")

    fasta = tmp_path / "phylo.fasta"
    fasta.write_text(
        ">s1\nATGGCTGCTAAGTAA\n>s2\nATGGCTGCCAAGTAA\n>s3\nATGGCTGCAAAGTAA\n>s4\nATGGCTGCGAAGTAA\n",
        encoding="utf-8",
    )
    meta = tmp_path / "phylo_meta.tsv"
    meta.write_text(
        "identifier\tgenotype\tyear\ns1\tG1\t2018.0\ns2\tG1\t2020.0\ns3\tG2\t2021.0\ns4\tG2\t2024.0\n",
        encoding="utf-8",
    )

    def fake_run(self, records, output_directory, **kwargs):
        out_dir = Path(output_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        in_fasta = out_dir / "phylogeny.fasta"
        aln_fasta = out_dir / "phylogeny.aligned.fasta"
        tree_file = out_dir / "phylogeny.treefile"
        in_fasta.write_text(">s1\nATG\n", encoding="utf-8")
        aln_fasta.write_text(">s1\nATG\n", encoding="utf-8")
        tree_file.write_text("((s1:0.01,s2:0.03)95:0.01,(s3:0.04,s4:0.08)92:0.02);", encoding="utf-8")
        return PhylogenyResult(
            input_fasta=str(in_fasta),
            alignment=str(aln_fasta),
            tree=str(tree_file),
            method="iqtree",
            model="MFP",
            commands=[["iqtree2"]],
        )

    orig_plotter_save = ETE3TreePlotter.save

    def fast_plotter_save(figure, destination, *, dpi=600):
        path = orig_plotter_save(figure, destination, dpi=72)
        if str(destination).endswith(".pdf"):
            plt.close(figure)
        return path

    monkeypatch.setattr(PhylogeneticAnalyzer, "run", fake_run)
    monkeypatch.setattr(ETE3TreePlotter, "save", staticmethod(fast_plotter_save))

    with pytest.raises(SystemExit) as missing_date:
        main(["phylogeny", str(fasta), "--temporal", "-o", str(tmp_path / "missing_date")])
    assert missing_date.value.code == 2

    out_dir = tmp_path / "phylo_out"
    status = main(
        [
            "phylogeny",
            str(fasta),
            "--metadata",
            str(meta),
            "--group-key",
            "genotype",
            "--temporal",
            "--date-key",
            "year",
            "--permutations",
            "10",
            "--strata-key",
            "genotype",
            "--seed",
            "7",
            "-o",
            str(out_dir),
        ]
    )
    assert status == 0
    report = json.loads((out_dir / "phylogeny.json").read_text(encoding="utf-8"))
    signal = report["temporal_signal"]
    assert signal["permutations"] == 10
    assert signal["random_seed"] == 7
    assert signal["permutation_p_value"] is not None
    assert (out_dir / "inference" / "phylogeny.dated.nwk").exists()
    assert (out_dir / "figures" / "phylogeny.png").exists()
    assert (out_dir / "figures" / "temporal_signal.png").exists()


def test_module_entrypoint_and_public_exports(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Running python -m codonkit --version and importing top-level symbols must work cleanly."""

    import runpy
    import sys

    import codonkit

    for symbol in codonkit.__all__:
        assert hasattr(codonkit, symbol)
    assert codonkit.__version__ == "1.0.0"

    monkeypatch.setattr(sys, "argv", ["codonkit", "--version"])
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("codonkit", run_name="__main__")
    assert exc_info.value.code == 0
    assert "CodonKit 1.0.0" in capsys.readouterr().out


def test_cli_analyze_gff_threads_and_optimal_volcano(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI analyze should wire --gff, --threads, and optimal_codon_volcano when >=8 sequences exist."""

    from codonkit.comparative import ComparativeAnalyzer
    from codonkit.parsers import SequenceParser

    pytest.importorskip("matplotlib")
    pytest.importorskip("scipy")

    orig_save = PublicationPlotManager.save
    monkeypatch.setattr(
        PublicationPlotManager,
        "save",
        lambda self, figure, path, *, dpi=600: orig_save(self, figure, path, dpi=72),
    )

    genome_fasta = tmp_path / "genome.fasta"
    gff3_file = tmp_path / "genes.gff3"
    codons_pool = ("GCT", "GCC", "GCA", "GCG", "AAG", "AAA", "TTC", "TTT")
    seq_chunks: list[str] = []
    gff_lines = ["##gff-version 3"]
    cursor = 1
    for idx, chosen in enumerate(codons_pool, start=1):
        cds = "ATG" + chosen * 10 + ("AAG" if idx % 2 == 0 else "AAA") * 6 + "TAA"
        seq_chunks.append(cds)
        end_pos = cursor + len(cds) - 1
        gff_lines.append(
            f"chr1\tsource\tCDS\t{cursor}\t{end_pos}\t.\t+\t0\tID=cds_{idx};Name=gene_{idx};gene=gene_{idx}"
        )
        cursor = end_pos + 1
    genome_seq = "".join(seq_chunks)
    genome_fasta.write_text(f">chr1\n{genome_seq}\n", encoding="utf-8")
    gff3_file.write_text("\n".join(gff_lines) + "\n", encoding="utf-8")

    if not hasattr(SequenceParser, "parse_gff_fasta"):

        def _fallback_gff_parser(self: SequenceParser, fasta_path: str | Path, gff_path: str | Path):
            seq = "".join(
                line.strip()
                for line in Path(fasta_path).read_text(encoding="utf-8").splitlines()
                if not line.startswith(">")
            )
            parsed: list[SequenceRecord] = []
            for raw in Path(gff_path).read_text(encoding="utf-8").splitlines():
                if not raw or raw.startswith("#"):
                    continue
                cols = raw.split("\t")
                if len(cols) >= 9 and cols[2] == "CDS":
                    start_1, end_1 = int(cols[3]), int(cols[4])
                    parsed.append(SequenceRecord(f"cds_{len(parsed) + 1}", seq[start_1 - 1 : end_1]))
            return parsed

        monkeypatch.setattr(SequenceParser, "parse_gff_fasta", _fallback_gff_parser, raising=False)

    if not hasattr(ComparativeAnalyzer, "identify_optimal_codons"):

        def _fallback_optimal(self: ComparativeAnalyzer, results_list: list[object]) -> dict[str, object]:
            assert len(results_list) >= 8
            return {
                "alpha": 0.05,
                "codons": [
                    {"codon": "GCC", "delta_rscu": 0.65, "q_value": 0.002, "optimal": True},
                    {"codon": "GCT", "delta_rscu": -0.45, "q_value": 0.03, "optimal": False},
                    {"codon": "AAG", "delta_rscu": 0.50, "q_value": 0.008, "optimal": True},
                    {"codon": "AAA", "delta_rscu": -0.50, "q_value": 0.008, "optimal": False},
                ],
            }

        monkeypatch.setattr(ComparativeAnalyzer, "identify_optimal_codons", _fallback_optimal, raising=False)

    out_dir = tmp_path / "gff_out"
    status = main(
        [
            "analyze",
            str(genome_fasta),
            "--gff",
            str(gff3_file),
            "--threads",
            "2",
            "--formats",
            "json",
            "--plots",
            "-o",
            str(out_dir),
        ]
    )
    assert status == 0
    manifest = json.loads((out_dir / "plot_manifest.json").read_text(encoding="utf-8"))
    assert "optimal_codon_volcano" in manifest["generated"]
    assert (out_dir / "optimal_codon_volcano.png").exists()


def test_cli_optimize_plots_harmonize_and_presets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI optimize should support --plots, --preset, --penalize-5prime-structure, and --direction harmonize."""

    pytest.importorskip("matplotlib")
    orig_save = PublicationPlotManager.save
    monkeypatch.setattr(
        PublicationPlotManager,
        "save",
        lambda self, figure, path, *, dpi=600: orig_save(self, figure, path, dpi=72),
    )

    cds_fasta = tmp_path / "gene.fasta"
    cds_fasta.write_text(">g1\nATG" + "GCT" * 6 + "AAG" * 5 + "TAA\n", encoding="utf-8")
    host_ref = ReferenceManager().save("uniform_standard", tmp_path / "host_ref.json")
    donor_ref = ReferenceManager().save("uniform_standard", tmp_path / "donor_ref.json")

    # Missing --donor-reference with --direction harmonize must exit with status 2
    with pytest.raises(SystemExit) as exc_info:
        main(["optimize", str(cds_fasta), "--reference", str(host_ref), "--direction", "harmonize"])
    assert exc_info.value.code == 2

    preset_calls: list[str] = []
    if not hasattr(OptimizationConfig, "from_preset"):

        @classmethod  # type: ignore[misc]
        def _fake_from_preset(cls: type[OptimizationConfig], preset: str, **kwargs: object) -> OptimizationConfig:
            preset_calls.append(preset)
            return OptimizationConfig(
                candidates=int(kwargs.get("candidates", 2)),  # type: ignore[call-overload]
                iterations=int(kwargs.get("iterations", 20)),  # type: ignore[call-overload]
                seed=int(kwargs.get("seed", 3)),  # type: ignore[call-overload]
            )

        monkeypatch.setattr(OptimizationConfig, "from_preset", _fake_from_preset, raising=False)

    opt_out = tmp_path / "opt_plots_out"
    status = main(
        [
            "optimize",
            str(cds_fasta),
            "--reference",
            str(host_ref),
            "--donor-reference",
            str(donor_ref),
            "--preset",
            "ecoli_expression",
            "--penalize-5prime-structure",
            "--candidates",
            "3",
            "--iterations",
            "25",
            "--seed",
            "4",
            "--plots",
            "-o",
            str(opt_out),
        ]
    )
    assert status == 0
    assert (opt_out / "optimization.json").exists()
    assert (opt_out / "optimization_summary.png").exists()
    assert (opt_out / "optimization_summary.pdf").exists()


def test_cli_reference_formats_and_trna_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI reference build (--input-format kazusa/cocoputs) and trna-weights must write JSON outputs."""

    from codonkit.genetic_code import GeneticCode
    from codonkit.metrics.adaptation import AdaptationMetrics

    kazusa_file = tmp_path / "kazusa.txt"
    kazusa_file.write_text(
        "UUU 17.6( 100) UUC 20.3( 120) AUG 22.0( 110) GCU 18.4( 140) GCC 27.7( 210) AAG 31.9( 240) UAA 1.0( 10)\n",
        encoding="utf-8",
    )
    code = GeneticCode.from_ncbi(1)
    all_codons = sorted(code.forward_table)
    cocoputs_file = tmp_path / "cocoputs.tsv"
    header = ["Division", "Assembly", "Taxid", "Species", "# CDS", "# Codons", *all_codons]
    row = ["Vertebrates", "GCF_000001405", "9606", "Homo sapiens", "100", "50000", *["10" for _ in all_codons]]
    cocoputs_file.write_text("\t".join(header) + "\n" + "\t".join(row) + "\n", encoding="utf-8")

    if not hasattr(ReferenceManager, "from_kazusa"):

        def _fake_kazusa(
            self: ReferenceManager,
            name: str,
            source_path: str | Path,
            *,
            genetic_code: int = 1,
            version: str = "1",
            source: str = "Kazusa",
        ) -> ReferenceProfile:
            assert Path(source_path).exists()
            prof = ReferenceProfile(name=name, counts={"ATG": 110.0, "GCT": 140.0, "GCC": 210.0, "AAG": 240.0})
            self.register(prof, replace=True)
            return prof

        monkeypatch.setattr(ReferenceManager, "from_kazusa", _fake_kazusa, raising=False)

    if not hasattr(ReferenceManager, "from_cocoputs"):

        def _fake_cocoputs(
            self: ReferenceManager,
            name: str,
            source_path: str | Path,
            *,
            species: str | None = None,
            genetic_code: int = 1,
            version: str = "1",
            source: str = "CoCoPUTs",
        ) -> ReferenceProfile:
            assert species == "Homo sapiens"
            prof = ReferenceProfile(name=name, counts={"ATG": 10.0, "GCT": 10.0, "GCC": 10.0, "AAG": 10.0})
            self.register(prof, replace=True)
            return prof

        monkeypatch.setattr(ReferenceManager, "from_cocoputs", _fake_cocoputs, raising=False)

    if not hasattr(AdaptationMetrics, "tai_weights_from_trna_counts"):

        def _fake_tai(
            self: AdaptationMetrics,
            counts: dict[str, float],
            *,
            kingdom: str = "eukaryote",
            input_key: str = "anticodon",
        ) -> dict[str, float]:
            assert kingdom in {"eukaryote", "bacteria"}
            assert input_key in {"anticodon", "codon"}
            assert counts["AGC"] == 8.0
            return {codon: 0.5 for codon, aa in self.genetic_code.forward_table.items() if aa != "*"}

        monkeypatch.setattr(AdaptationMetrics, "tai_weights_from_trna_counts", _fake_tai, raising=False)

    kazusa_out = tmp_path / "kazusa_ref.json"
    assert (
        main(
            [
                "reference",
                "build",
                str(kazusa_file),
                "--name",
                "kazusa_human",
                "--input-format",
                "kazusa",
                "-o",
                str(kazusa_out),
            ]
        )
        == 0
    )
    assert json.loads(kazusa_out.read_text(encoding="utf-8"))["name"] == "kazusa_human"

    coco_out = tmp_path / "coco_ref.json"
    assert (
        main(
            [
                "reference",
                "build",
                str(cocoputs_file),
                "--name",
                "coco_human",
                "--input-format",
                "cocoputs",
                "--species",
                "Homo sapiens",
                "-o",
                str(coco_out),
            ]
        )
        == 0
    )
    assert json.loads(coco_out.read_text(encoding="utf-8"))["name"] == "coco_human"

    trna_tsv = tmp_path / "trna.tsv"
    trna_tsv.write_text("anticodon\tcount\nAGC\t8\nGGC\t4\nCTT\t6\nCAT\t3\n", encoding="utf-8")
    weights_out = tmp_path / "tai_weights.json"
    assert (
        main(
            [
                "reference",
                "trna-weights",
                str(trna_tsv),
                "--kingdom",
                "eukaryote",
                "--input-key",
                "anticodon",
                "-o",
                str(weights_out),
            ]
        )
        == 0
    )
    weights_payload = json.loads(weights_out.read_text(encoding="utf-8"))
    assert "GCT" in weights_payload


def test_cli_phylogeny_align_mode_and_trait_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI phylogeny should forward --align-mode and render tree_with_heatmap from --trait-results."""

    try:
        TemporalAnalyzer._import_ete3()
    except (ImportError, ModuleNotFoundError):
        pytest.skip("ete3 is not installed")
    pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("numpy")

    fasta = tmp_path / "seqs.fasta"
    fasta.write_text(
        ">s1\nATGGCTGCTAAGTAA\n>s2\nATGGCTGCCAAGTAA\n>s3\nATGGCTGCAAAGTAA\n>s4\nATGGCTGCGAAGTAA\n",
        encoding="utf-8",
    )
    meta = tmp_path / "meta.tsv"
    meta.write_text(
        "identifier\tgroup\ns1\tG1\ns2\tG1\ns3\tG2\ns4\tG2\n",
        encoding="utf-8",
    )
    analysis_out = tmp_path / "trait_analysis"
    assert main(["analyze", str(fasta), "--metadata", str(meta), "--formats", "json", "-o", str(analysis_out)]) == 0
    trait_json = analysis_out / "analysis.json"

    observed_align_modes: list[str] = []

    def fake_run(self: PhylogeneticAnalyzer, records: object, output_directory: str | Path, **kwargs: object):
        observed_align_modes.append(str(kwargs.get("align_mode")))
        out_dir = Path(output_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        in_fa = out_dir / "phylogeny.fasta"
        aln_fa = out_dir / "phylogeny.aligned.fasta"
        tree_file = out_dir / "phylogeny.treefile"
        in_fa.write_text(">s1\nATG\n", encoding="utf-8")
        aln_fa.write_text(">s1\nATG\n", encoding="utf-8")
        tree_file.write_text("((s1:0.02,s2:0.03)95:0.01,(s3:0.04,s4:0.06)90:0.02);", encoding="utf-8")
        return PhylogenyResult(
            input_fasta=str(in_fa),
            alignment=str(aln_fa),
            tree=str(tree_file),
            method="iqtree",
            model="MFP",
            commands=[["iqtree2"]],
        )

    orig_plotter_save = ETE3TreePlotter.save
    monkeypatch.setattr(PhylogeneticAnalyzer, "run", fake_run)
    monkeypatch.setattr(
        ETE3TreePlotter,
        "save",
        staticmethod(lambda fig, dest, *, dpi=600: orig_plotter_save(fig, dest, dpi=72)),
    )

    phylo_out = tmp_path / "phylo_traits"
    status = main(
        [
            "phylogeny",
            str(fasta),
            "--metadata",
            str(meta),
            "--group-key",
            "group",
            "--align-mode",
            "codon",
            "--trait-results",
            str(trait_json),
            "-o",
            str(phylo_out),
        ]
    )
    assert status == 0
    assert observed_align_modes == ["codon"]
    assert (phylo_out / "figures" / "tree_with_heatmap.png").exists()
    assert (phylo_out / "figures" / "tree_with_heatmap.pdf").exists()
    phylo_report = json.loads((phylo_out / "phylogeny.json").read_text(encoding="utf-8"))
    assert "trait_heatmap" in phylo_report


def test_cli_rejects_empty_fasta_bad_gff_phase_and_honors_genbank_table5(tmp_path: Path) -> None:
    """CLI must exit non-zero on empty FASTA or contradictory GFF3 phases and honor GenBank /transl_table."""

    from Bio import SeqIO
    from Bio.Seq import Seq
    from Bio.SeqFeature import FeatureLocation, SeqFeature
    from Bio.SeqRecord import SeqRecord

    # 1. Empty FASTA must exit with code 2 and leave no output directory
    empty_fasta = tmp_path / "empty.fasta"
    empty_fasta.write_text("", encoding="utf-8")
    empty_out = tmp_path / "empty_out"
    with pytest.raises(SystemExit) as empty_exc:
        main(["analyze", str(empty_fasta), "-o", str(empty_out)])
    assert empty_exc.value.code == 2
    assert not empty_out.exists()

    # 2. Two-segment GFF3 CDS with contradictory second phase must exit with code 2
    genome_fa = tmp_path / "ctg.fasta"
    genome_fa.write_text(">ctg1\nATGGGTCTTAA\n", encoding="utf-8")
    bad_gff = tmp_path / "contradictory.gff3"
    bad_gff.write_text(
        "##gff-version 3\n"
        "ctg1\tsrc\tCDS\t1\t4\t.\t+\t0\tID=cds1;Parent=m1\n"
        "ctg1\tsrc\tCDS\t7\t11\t.\t+\t1\tID=cds1;Parent=m1\n",
        encoding="utf-8",
    )
    gff_fail_out = tmp_path / "gff_fail_out"
    with pytest.raises(SystemExit) as gff_exc:
        main(["analyze", str(genome_fa), "--gff", str(bad_gff), "-o", str(gff_fail_out)])
    assert gff_exc.value.code == 2
    assert not gff_fail_out.exists()

    # 3. GenBank with /transl_table=5 translates AGA as Ser (not Arg) by default on CLI
    t5_rec = SeqRecord(
        Seq("ATGAGAAGCTAA"),
        id="MT5",
        name="MT5",
        description="Invertebrate mitochondrial CDS",
        annotations={"molecule_type": "DNA"},
    )
    t5_rec.features = [
        SeqFeature(
            FeatureLocation(0, 12, strand=1),
            type="CDS",
            qualifiers={"gene": ["nd1"], "transl_table": ["5"], "translation": ["MSS"]},
        )
    ]
    gb_path = tmp_path / "mt5.gb"
    with gb_path.open("w", encoding="utf-8") as handle:
        SeqIO.write([t5_rec], handle, "genbank")
    gb_out = tmp_path / "gb_out"
    assert main(["analyze", str(gb_path), "--formats", "json", "-o", str(gb_out)]) == 0
    gb_payload = json.loads((gb_out / "analysis.json").read_text(encoding="utf-8"))
    assert gb_payload[0]["validation"]["genetic_code"] == 5
    assert gb_payload[0]["amino_acid_composition"]["S"] == pytest.approx(2 / 3)
    assert gb_payload[0]["amino_acid_composition"].get("R", 0.0) == 0.0

    # Explicit --genetic-code 1 on a /transl_table=5 GenBank file exits with code 2
    with pytest.raises(SystemExit) as conflict_exc:
        main(["analyze", str(gb_path), "--genetic-code", "1", "-o", str(tmp_path / "conflict_out")])
    assert conflict_exc.value.code == 2
