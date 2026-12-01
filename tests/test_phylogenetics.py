"""Unit tests for phylogenetic orchestration, temporal analysis, and tree plotting."""

from __future__ import annotations

import shutil
import sys
import types
from pathlib import Path
from typing import Any

if "cgi" not in sys.modules:
    dummy_cgi = types.ModuleType("cgi")

    def _escape(text: str, quote: bool = True) -> str:
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    setattr(dummy_cgi, "escape", _escape)  # noqa: B010
    sys.modules["cgi"] = dummy_cgi

import pytest

from codonkit.exceptions import OptionalDependencyError
from codonkit.models import SequenceRecord
from codonkit.phylo_visualization import ETE3TreePlotter
from codonkit.phylogenetics import (
    PhylogeneticAnalyzer,
    PhylogeneticComparator,
    TemporalAnalyzer,
)


def test_write_fasta_wraps_sequences_and_validates_inputs(tmp_path: Path) -> None:
    """FASTA export should wrap lines and reject <3, empty, or duplicate sequences."""

    records = [SequenceRecord(f"sample_{index}", "ATG" * 30) for index in range(3)]
    output = PhylogeneticAnalyzer.write_fasta(records, tmp_path / "records.fasta")
    lines = output.read_text(encoding="utf-8").splitlines()
    assert sum(1 for line in lines if line.startswith(">")) == 3
    assert max(len(line) for line in lines if not line.startswith(">")) == 80

    with pytest.raises(ValueError, match="At least three"):
        PhylogeneticAnalyzer.write_fasta(records[:2], tmp_path / "too_few.fasta")

    duplicates = [SequenceRecord("same", "ATG"), SequenceRecord("same", "ATG"), SequenceRecord("third", "ATG")]
    with pytest.raises(ValueError, match="unique"):
        PhylogeneticAnalyzer.write_fasta(duplicates, tmp_path / "duplicates.fasta")

    empty_seq = [SequenceRecord("s1", "ATG"), SequenceRecord("s2", "   \n "), SequenceRecord("s3", "ATG")]
    with pytest.raises(ValueError, match="empty"):
        PhylogeneticAnalyzer.write_fasta(empty_seq, tmp_path / "empty.fasta")


def test_execute_handles_missing_binary_and_nonzero_exit(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Required executable was not found"):
        PhylogeneticAnalyzer._execute([str(tmp_path / "definitely_missing_binary_xyz123")])

    with pytest.raises(RuntimeError, match="Command failed"):
        PhylogeneticAnalyzer._execute([sys.executable, "-c", "import sys; sys.stderr.write('boom\\n'); sys.exit(2)"])

    captured = tmp_path / "out" / "stdout.txt"
    PhylogeneticAnalyzer._execute([sys.executable, "-c", "print('hello_phylo')"], stdout=captured)
    assert captured.read_text(encoding="utf-8").strip() == "hello_phylo"


def test_align_and_codon_align_thread_codons_onto_protein_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analyzer = PhylogeneticAnalyzer(mafft="mafft")

    with pytest.raises(ValueError, match="Unsupported MAFFT method"):
        analyzer.align("in.fa", "out.fa", method="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="threads"):
        analyzer.align("in.fa", "out.fa", threads=0)

    records = [
        SequenceRecord("seq1", "ATG GCU UUU AAA UAA"),  # M A F K * (RNA normalized + terminal stop stripped)
        SequenceRecord("seq2", "ATG---TTTAAATGA".replace("---", "")),  # M F K *
        SequenceRecord("seq3", "ATGGCTTTGAAGTAG"),  # M A L K *
    ]
    observed_aa_input: dict[str, str] = {}

    def fake_execute(command: list[str], *, stdout: Path | None = None) -> None:
        aa_fasta = Path(command[-1])
        observed_aa_input.update(PhylogeneticAnalyzer._read_fasta_sequences(aa_fasta))
        assert stdout is not None
        stdout.write_text(
            ">seq1\nMAFK\n>seq2\nM-FK\n>seq3\nMALK\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(analyzer, "_execute", fake_execute)
    codon_out, cmd = analyzer.codon_align(records, tmp_path / "codon_aligned.fasta", method="linsi", threads=2)
    assert cmd[:4] == ["mafft", "--localpair", "--maxiterate", "1000"]
    assert observed_aa_input == {"seq1": "MAFK", "seq2": "MFK", "seq3": "MALK"}

    aligned_nt = PhylogeneticAnalyzer._read_fasta_sequences(codon_out)
    assert aligned_nt == {
        "seq1": "ATGGCTTTTAAA",
        "seq2": "ATG---TTTAAA",
        "seq3": "ATGGCTTTGAAG",
    }


def test_codon_align_validation_errors(tmp_path: Path) -> None:
    analyzer = PhylogeneticAnalyzer()

    with pytest.raises(ValueError, match="divisible by 3"):
        analyzer.codon_align(
            [SequenceRecord("a", "ATGG"), SequenceRecord("b", "ATGAAA"), SequenceRecord("c", "ATGCCC")],
            tmp_path / "out.fa",
        )

    with pytest.raises(ValueError, match="internal stop codon"):
        analyzer.codon_align(
            [SequenceRecord("a", "ATGTAAAAA"), SequenceRecord("b", "ATGAAAAAA"), SequenceRecord("c", "ATGCCCCCC")],
            tmp_path / "out.fa",
        )

    with pytest.raises(ValueError, match="ambiguous"):
        analyzer.codon_align(
            [SequenceRecord("a", "ATGNNNAAA"), SequenceRecord("b", "ATGAAAAAA"), SequenceRecord("c", "ATGCCCCCC")],
            tmp_path / "out.fa",
        )

    with pytest.raises(ValueError, match="no sense codons"):
        analyzer.codon_align(
            [SequenceRecord("a", "TAA"), SequenceRecord("b", "ATGAAA"), SequenceRecord("c", "ATGCCC")],
            tmp_path / "out.fa",
        )


def test_trim_optional_fallback_required_error_and_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "input.fasta"
    source.write_text(">a\nATG\n>b\nATG\n>c\nATG\n", encoding="utf-8")
    analyzer = PhylogeneticAnalyzer(trimal="missing_trimal_bin")

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    copied, cmd = analyzer.trim(source, tmp_path / "sub" / "copied.fasta", required=False)
    assert cmd is None
    assert copied.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")

    with pytest.raises(RuntimeError, match="Required executable was not found"):
        analyzer.trim(source, tmp_path / "trimmed.fasta", required=True)

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/local/bin/trimal")
    recorded: list[list[str]] = []
    monkeypatch.setattr(analyzer, "_execute", lambda command, *, stdout=None: recorded.append(command))
    trimmed, trim_cmd = analyzer.trim(source, tmp_path / "trimmed.fasta", mode="gappyout", required=True)
    assert trim_cmd == ["/usr/local/bin/trimal", "-gappyout", "-in", str(source), "-out", str(trimmed), "-fasta"]
    assert recorded == [trim_cmd]


def test_infer_tree_and_run_orchestration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    analyzer = PhylogeneticAnalyzer(mafft="mafft", iqtree="iqtree2", fasttree="FastTree", trimal="trimal")
    executed: list[tuple[list[str], Path | None]] = []

    def fake_execute(command: list[str], *, stdout: Path | None = None) -> None:
        executed.append((command, stdout))
        if command[0] == "mafft" and stdout is not None:
            in_seqs = PhylogeneticAnalyzer._read_fasta_sequences(Path(command[-1]))
            stdout.write_text(
                "".join(f">{k}\n{v}\n" for k, v in in_seqs.items()),
                encoding="utf-8",
            )
        elif command[0].endswith("trimal"):
            out_idx = command.index("-out") + 1
            in_idx = command.index("-in") + 1
            shutil.copyfile(command[in_idx], command[out_idx])
        elif command[0] == "iqtree2":
            prefix = command[command.index("--prefix") + 1]
            Path(f"{prefix}.treefile").write_text("((a:0.1,b:0.1):0.1,c:0.2);\n", encoding="utf-8")
            Path(f"{prefix}.iqtree").write_text("IQ-TREE report\n", encoding="utf-8")
        elif command[0] == "FastTree" and stdout is not None:
            stdout.write_text("((a:0.1,b:0.1):0.1,c:0.2);\n", encoding="utf-8")

    monkeypatch.setattr(analyzer, "_execute", fake_execute)
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/trimal")

    nt_records = [
        SequenceRecord("a", "ATGGCTTTTAAATAA"),
        SequenceRecord("b", "ATGGCTTTTAAGTAA"),
        SequenceRecord("c", "ATGGCTTTCAAATAA"),
    ]
    codon_run = analyzer.run(
        nt_records,
        tmp_path / "codon_run",
        name="gene",
        align_mode="codon",
        tree_method="iqtree",
        bootstrap=1000,
    )
    assert len(codon_run.commands) == 3
    assert Path(codon_run.tree).exists()
    assert codon_run.to_dict()["method"] == "iqtree"

    aa_records = [
        SequenceRecord("a", "MAFK"),
        SequenceRecord("b", "MAFR"),
        SequenceRecord("c", "MALK"),
    ]
    protein_run = analyzer.run(
        aa_records,
        tmp_path / "protein_run",
        name="prot",
        align_mode="protein",
        tree_method="fasttree",
        trim=False,
    )
    assert protein_run.model == "LG/CAT approximation"
    assert protein_run.commands[-1][:2] == ["FastTree", "-lg"]

    with pytest.raises(ValueError, match="at least 1,000"):
        analyzer.infer_tree("aligned.fasta", tmp_path / "result", method="iqtree", bootstrap=999)
    with pytest.raises(ValueError, match="Unsupported tree method"):
        analyzer.infer_tree("aligned.fasta", tmp_path / "result", method="raxml")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported alignment mode"):
        analyzer.run(nt_records, tmp_path / "bad", align_mode="invalid")  # type: ignore[arg-type]


def test_temporal_signal_optimize_root_matches_ete3_set_outgroup_and_strata() -> None:
    ete3 = pytest.importorskip("ete3")
    scipy_stats = pytest.importorskip("scipy.stats")

    # Rooted intentionally on a poor branch so optimize_root must discover the clock root
    newick = "(((a:0.10,b:0.20):0.05,(c:0.30,d:0.40):0.15):0.10,e:0.02);"
    dates = {"a": 2001.0, "b": 2002.0, "c": 2004.5, "d": 2005.5, "e": 1999.5}
    strata = {"a": "G1", "b": "G1", "c": "G2", "d": "G2", "e": "G1"}

    analyzer = TemporalAnalyzer()
    signal = analyzer.temporal_signal(
        newick,
        dates,
        strata=strata,
        midpoint_root=False,
        optimize_root=True,
        permutations=19,
        random_seed=42,
    )
    assert signal.p_value_kind == "stratified_date_randomization"
    assert signal.permutation_p_value is not None
    assert "rate" in signal.to_dict()

    # Brute-force reference via ETE3 deepcopy + set_outgroup on every branch
    base_tree = ete3.Tree(newick, format=0)
    ordered = list(dates)
    date_vals = [dates[name] for name in ordered]
    brute_candidates: list[tuple[float, list[str] | None, Any, dict[str, float]]] = []

    curr_dists = {name: float(base_tree.get_distance(name)) for name in ordered}
    curr_reg = scipy_stats.linregress(date_vals, [curr_dists[name] for name in ordered])
    if curr_reg.slope > 0 and (-curr_reg.intercept / curr_reg.slope) <= min(date_vals):
        brute_candidates.append((float(curr_reg.rvalue**2), None, curr_reg, curr_dists))

    for node in base_tree.traverse("preorder"):
        if node.is_root():
            continue
        leaves = [leaf.name for leaf in node.iter_leaves()]
        copied = base_tree.copy(method="deepcopy")
        target = copied & leaves[0] if len(leaves) == 1 else copied.get_common_ancestor(*leaves)
        copied.set_outgroup(target)
        dists = {name: float(copied.get_distance(name)) for name in ordered}
        reg = scipy_stats.linregress(date_vals, [dists[name] for name in ordered])
        if reg.slope > 0 and (-reg.intercept / reg.slope) <= min(date_vals):
            brute_candidates.append((float(reg.rvalue**2), leaves, reg, dists))

    best_r2, best_leaves, best_reg, best_dists = max(brute_candidates, key=lambda item: item[0])
    assert signal.r_squared == pytest.approx(best_r2, abs=1e-12)
    assert signal.rate == pytest.approx(float(best_reg.slope), abs=1e-12)
    assert signal.root_date == pytest.approx(-float(best_reg.intercept) / float(best_reg.slope), abs=1e-12)
    assert signal.outgroup_leaves == best_leaves
    for tip in ordered:
        assert signal.root_to_tip[tip] == pytest.approx(best_dists[tip], abs=1e-12)

    dated = analyzer.date_tree(newick, signal, midpoint_root=False)
    for node in dated.traverse():
        if not node.is_root():
            assert float(node.up.calendar_date) < float(node.calendar_date)

    trajectory = analyzer.lineage_through_time(dated, points=25)
    assert len(trajectory["time"]) == 25
    assert max(trajectory["lineages"]) >= 2.0


def test_temporal_analyzer_validation_and_optional_dependency_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("ete3")
    pytest.importorskip("scipy")
    analyzer = TemporalAnalyzer()

    with pytest.raises(ValueError, match="at least three tips"):
        analyzer.temporal_signal("((a:0.1,b:0.2):0.1,c:0.3);", {"a": 2020.0, "b": 2020.0, "c": 2020.0})
    with pytest.raises(ValueError, match="negative"):
        analyzer.temporal_signal(
            "((a:0.1,b:0.2):0.1,c:0.3);", {"a": 2000.0, "b": 2001.0, "c": 2002.0}, permutations=-1
        )
    with pytest.raises(ValueError, match="No tested root"):
        analyzer.temporal_signal(
            "((a:0.5,b:0.4):0.3,c:0.01);",
            {"a": 2000.0, "b": 2001.0, "c": 2020.0},
            midpoint_root=False,
            optimize_root=False,
        )

    undated = analyzer.load_tree("((a:0.1,b:0.2):0.1,c:0.3);")
    with pytest.raises(ValueError, match="points"):
        analyzer.lineage_through_time(undated, points=1)
    with pytest.raises(ValueError, match="calendar_date"):
        analyzer.lineage_through_time(undated, points=10)

    def missing_ete3() -> object:
        raise ImportError("No module named ete3")

    monkeypatch.setattr(TemporalAnalyzer, "_import_ete3", staticmethod(missing_ete3))
    with pytest.raises(OptionalDependencyError, match="ete3"):
        TemporalAnalyzer.load_tree("((a:0.1,b:0.2):0.1,c:0.3);")


def test_robinson_foulds_prunes_shared_tips_and_checks_minimum_tips() -> None:
    pytest.importorskip("ete3")
    comparator = PhylogeneticComparator()

    tree_1 = "(((a:0.1,b:0.1):0.2,(c:0.1,d:0.1):0.2):0.1,extra_1:0.3);"
    tree_2 = "(((a:0.2,b:0.2):0.3,(c:0.2,d:0.2):0.1):0.1,extra_2:0.4);"
    tree_3 = "(((a:0.1,c:0.1):0.2,(b:0.1,d:0.1):0.2):0.1,extra_3:0.3);"

    same = comparator.robinson_foulds(tree_1, tree_2)
    assert same["shared_tips"] == 4
    assert same["distance"] == 0
    assert same["normalized_distance"] == 0.0

    different = comparator.robinson_foulds(tree_1, tree_3)
    assert different["distance"] > 0
    assert different["normalized_distance"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="at least four shared tips"):
        comparator.robinson_foulds("((a:0.1,b:0.1):0.1,c:0.2);", "((a:0.1,b:0.1):0.1,c:0.2);")


def test_ete3_tree_plotter_renders_figures_and_preserves_global_rcparams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("ete3")
    mpl = pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    original_font_size = mpl.rcParams["font.size"]
    original_pdf_fonttype = mpl.rcParams["pdf.fonttype"]
    mpl.rcParams["font.size"] = 13.5
    mpl.rcParams["pdf.fonttype"] = 3
    try:
        newick = "((a:0.1,b:0.2)95:0.15,(c:0.25,d:0.35)88:0.2);"
        dates = {"a": 2001.0, "b": 2002.0, "c": 2003.0, "d": 2004.5}
        groups = {"a": "Lineage_1", "b": "Lineage_1", "c": "Lineage_2", "d": "Lineage_2"}

        temporal = TemporalAnalyzer()
        signal = temporal.temporal_signal(newick, dates, optimize_root=True)
        dated = temporal.date_tree(newick, signal)
        ltt = temporal.lineage_through_time(dated, points=30)

        plotter = ETE3TreePlotter()
        ml_fig = plotter.tree(newick, groups=groups, align_tip_labels=True)
        unaligned_fig = plotter.tree(newick, groups=None, align_tip_labels=False, show_support=False)
        time_fig = plotter.tree(dated, groups=groups, time_scaled=True)
        sig_fig = plotter.temporal_signal(signal, groups=groups)
        ltt_fig = plotter.lineage_through_time({"All": ltt}, normalize=False)

        png_out = plotter.save(ml_fig, tmp_path / "figs" / "ml_tree.png", dpi=72)
        pdf_out = plotter.save(time_fig, tmp_path / "figs" / "time_tree.pdf", dpi=72)
        assert png_out.exists() and png_out.stat().st_size > 0
        assert pdf_out.exists() and pdf_out.stat().st_size > 0

        for fig in (ml_fig, unaligned_fig, time_fig, sig_fig, ltt_fig):
            plt.close(fig)

        assert mpl.rcParams["font.size"] == 13.5
        assert mpl.rcParams["pdf.fonttype"] == 3
    finally:
        mpl.rcParams["font.size"] = original_font_size
        mpl.rcParams["pdf.fonttype"] = original_pdf_fonttype

    with pytest.raises(ValueError, match="invalid"):
        ETE3TreePlotter().lineage_through_time({"A": {"time": [1, 2], "lineages": [1]}})
    with pytest.raises(ValueError, match="At least one trajectory"):
        ETE3TreePlotter().lineage_through_time({})
    with pytest.raises(ValueError, match="positive"):
        ETE3TreePlotter().tree("((a:0.1,b:0.2):0.1,c:0.3);", tip_font_size=0)
    with pytest.raises(ValueError, match="calendar_date"):
        ETE3TreePlotter().tree("((a:0.1,b:0.2):0.1,c:0.3);", time_scaled=True)

    monkeypatch.setattr(
        ETE3TreePlotter,
        "_import_ete3",
        staticmethod(lambda: (_ for _ in ()).throw(ImportError("no ete3"))),
    )
    with pytest.raises(OptionalDependencyError, match="ete3"):
        ETE3TreePlotter().tree("((a:0.1,b:0.2):0.1,c:0.3);")
