"""Tests for FASTA, table, GenBank, ZIP, metadata, and duplicate parsing behavior."""

import zipfile
from io import StringIO

import pytest

from codonkit.analyzer import CodonAnalyzer
from codonkit.exceptions import ReferenceDataError, SequenceValidationError
from codonkit.genetic_code import GeneticCode
from codonkit.parsers import SequenceParser
from codonkit.references import ReferenceManager


def test_multifasta_and_descriptions() -> None:
    records = list(SequenceParser().parse_fasta(StringIO(">a first\nATGTAA\n>b\nATGTAG\n")))
    assert [record.identifier for record in records] == ["a", "b"]
    assert records[0].description == "first"


def test_fasta_descriptions_with_apostrophes_and_balanced_quotes() -> None:
    fasta_text = (
        ">seq1 5' partial CDS isolate=iso1 gene=F\n"
        "ATGGCTTAA\n"
        ">seq2 Baker's yeast strain=S288C\n"
        "ATGCCCTAA\n"
        '>seq3 organism="Gallus gallus" gene=HN\n'
        "ATGAAATAA\n"
    )
    records = SequenceParser().parse(fasta_text)
    assert [rec.identifier for rec in records] == ["seq1", "seq2", "seq3"]
    assert records[0].description == "5' partial CDS isolate=iso1 gene=F"
    assert records[0].metadata == {"isolate": "iso1", "gene": "F"}
    assert records[1].metadata == {"strain": "S288C"}
    assert records[2].metadata == {"organism": "Gallus gallus", "gene": "HN"}


def test_duplicate_fasta_identifier_rejected() -> None:
    with pytest.raises(SequenceValidationError, match="Duplicate FASTA"):
        list(SequenceParser().parse_fasta(StringIO(">a\nATG\n>a\nTAA\n")))


def test_direct_sequence() -> None:
    record = SequenceParser().parse("ATGGCTTAA")[0]
    assert record.identifier == "sequence_1"


def test_long_direct_sequence_is_not_treated_as_a_path() -> None:
    sequence = "ATG" + "GCT" * 2000 + "TAA"
    assert SequenceParser().parse(sequence)[0].sequence == sequence


def test_tsv_metadata(tmp_path) -> None:
    path = tmp_path / "records.tsv"
    path.write_text("identifier\tsequence\thost\na\tATGTAA\tchicken\n", encoding="utf-8")
    record = SequenceParser().parse(path)[0]
    assert record.metadata["host"] == "chicken"


def test_attach_metadata_valid_missing_and_duplicate(tmp_path) -> None:
    parser = SequenceParser()
    records = parser.parse(">s1\nATGGCTTAA\n>s2\nATGCCCTAA\n")

    valid_meta = tmp_path / "meta.csv"
    valid_meta.write_text("identifier,host,year\ns1,chicken,2024\ns2,duck,2025\n", encoding="utf-8")
    attached = parser.attach_metadata(records, valid_meta)
    assert attached[0].metadata["host"] == "chicken"
    assert attached[1].metadata["year"] == "2025"

    missing_meta = tmp_path / "missing.csv"
    missing_meta.write_text("identifier,host\ns1,chicken\n", encoding="utf-8")
    with pytest.raises(SequenceValidationError, match="Metadata are missing for: s2"):
        parser.attach_metadata(records, missing_meta)

    dup_meta = tmp_path / "dup.csv"
    dup_meta.write_text("identifier,host\ns1,chicken\ns1,duck\ns2,goose\n", encoding="utf-8")
    with pytest.raises(SequenceValidationError, match="Duplicate metadata identifier: s1"):
        parser.attach_metadata(records, dup_meta)


def test_parse_genbank_disambiguates_duplicate_locus_tags(tmp_path) -> None:
    from Bio import SeqIO
    from Bio.Seq import Seq
    from Bio.SeqFeature import FeatureLocation, SeqFeature
    from Bio.SeqRecord import SeqRecord

    rec1 = SeqRecord(
        Seq("ATGGCTTAAGTGCCCTAAATGAAATAA"),
        id="ISO1",
        name="ISO1",
        description="Isolate 1",
        annotations={"molecule_type": "DNA"},
    )
    rec1.features = [
        SeqFeature(FeatureLocation(0, 9, strand=1), type="CDS", qualifiers={"locus_tag": ["GENE_A"], "gene": ["A"]}),
        SeqFeature(FeatureLocation(9, 18, strand=1), type="CDS", qualifiers={"locus_tag": ["GENE_A"], "gene": ["A"]}),
        SeqFeature(FeatureLocation(18, 27, strand=1), type="CDS", qualifiers={"locus_tag": ["GENE_A"], "gene": ["A"]}),
    ]
    rec2 = SeqRecord(
        Seq("ATGGGGTAA"),
        id="ISO2",
        name="ISO2",
        description="Isolate 2",
        annotations={"molecule_type": "DNA"},
    )
    rec2.features = [
        SeqFeature(FeatureLocation(0, 9, strand=1), type="CDS", qualifiers={"locus_tag": ["GENE_A"], "gene": ["A"]}),
    ]
    gb_path = tmp_path / "multi.gb"
    with gb_path.open("w", encoding="utf-8") as handle:
        SeqIO.write([rec1, rec2], handle, "genbank")

    parsed = SequenceParser().parse(gb_path)
    assert [rec.identifier for rec in parsed] == ["GENE_A", "ISO1_GENE_A", "ISO1_GENE_A_3", "ISO2_GENE_A"]
    assert all(rec.metadata["gene"] == "A" for rec in parsed)
    # Downstream batch analysis succeeds because disambiguated IDs are unique
    results = CodonAnalyzer(
        config=CodonAnalyzer().config.__class__(strict=False)
    ).analyze_many(parsed)
    assert len(results) == 4


def test_parse_zip_supports_fasta_csv_tsv_and_ignores_macos_forks(tmp_path) -> None:
    zip_path = tmp_path / "sequences.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("01_seqs.fasta", ">fa1\nATGGCTTAA\n")
        archive.writestr("02_table.csv", "identifier,sequence,host\ncsv1,ATGCCCTAA,chicken\n")
        archive.writestr("03_table.tsv", "id\tseq\tgenotype\ntsv1\tATGAAATAA\tVII\n")
        # AppleDouble / __MACOSX binary forks that would fail UTF-8 decoding or duplicate checks if read
        archive.writestr("__MACOSX/._01_seqs.fasta", b"\x00\x05\x16\x07\xff\xfe")
        archive.writestr("subdir/._02_table.csv", b"\x00\x05\x16\x07\xff\xfe")

    records = SequenceParser().parse(zip_path)
    assert [rec.identifier for rec in records] == ["fa1", "csv1", "tsv1"]
    assert records[1].metadata["host"] == "chicken"
    assert records[1].metadata["archive_member"] == "02_table.csv"
    assert records[2].metadata["genotype"] == "VII"

    dup_zip = tmp_path / "dup.zip"
    with zipfile.ZipFile(dup_zip, "w") as archive:
        archive.writestr("a.fasta", ">dup_id\nATGGCTTAA\n")
        archive.writestr("b.csv", "identifier,sequence\ndup_id,ATGCCCTAA\n")
    with pytest.raises(SequenceValidationError, match="Duplicate identifier across ZIP members: dup_id"):
        SequenceParser().parse(dup_zip)


def test_parse_gff_fasta_spliced_strands_phases_and_embedded_fasta(tmp_path) -> None:
    # Contig 1 (length 26):
    # + strand spliced CDS: exon1 2..5 ("AATG", phase=1 -> trims 'A' -> "ATG"), exon2 9..14 ("GCTTAA") -> "ATGGCTTAA"
    # Contig 2 (length 14):
    # - strand spliced CDS:
    #   bases 1..6 = "TTAAGC" -> rc = "GCTTAA" (exon2, 3'-most)
    #   bases 7..8 = "NN" (intron)
    #   bases 9..13 = "CATGG" -> rc = "CCATG" (exon1, 5'-most, phase=2 -> trims "CC" -> "ATG")
    #   spliced = "ATGGCTTAA"! Also test IUPAC R/Y complementation on another - feature.
    fasta_path = tmp_path / "genome.fna"
    fasta_path.write_text(
        ">ctg1\nCAATGGGGGGCTTAACCCCCCCCCCCC\n>ctg2\nTTAAGCNNCATGGN\n",
        encoding="utf-8",
    )
    gff_path = tmp_path / "annot.gff3"
    gff_lines = [
        "##gff-version 3",
        "ctg1\tRefSeq\tgene\t2\t15\t.\t+\t.\tID=gene1;Name=G1",
        # Intentionally out-of-order exons on + strand
        (
            "ctg1\tRefSeq\tCDS\t10\t15\t.\t+\t0\t"
            "ID=cds_pos;Parent=mrna1;gene=G1;locus_tag=LT1;product=coat%20protein;transl_table=1"
        ),
        (
            "ctg1\tRefSeq\tCDS\t2\t5\t.\t+\t1\t"
            "ID=cds_pos;Parent=mrna1;gene=G1;locus_tag=LT1;product=coat%20protein;transl_table=1"
        ),
        # Out-of-order exons on - strand (5'-most exon has larger coordinates 9..13 and phase=2)
        "ctg2\tRefSeq\tCDS\t1\t6\t.\t-\t0\tID=cds_pos;Parent=mrna2;gene=G2;protein_id=YP_2",
        "ctg2\tRefSeq\tCDS\t9\t13\t.\t-\t2\tID=cds_pos;Parent=mrna2;gene=G2;protein_id=YP_2",
    ]
    gff_path.write_text("\n".join(gff_lines) + "\n", encoding="utf-8")

    parser = SequenceParser()
    records = parser.parse_gff_fasta(fasta_path, gff_path)
    assert len(records) == 2
    # Duplicate ID 'cds_pos' across contigs is deterministically disambiguated
    assert [r.identifier for r in records] == ["cds_pos", "ctg2_cds_pos"]
    assert records[0].sequence == "ATGGCTTAA"
    assert records[0].metadata["strand"] == "+"
    assert records[0].metadata["product"] == "coat protein"
    assert records[0].metadata["locus_tag"] == "LT1"
    assert records[0].metadata["isolate"] == "ctg1"
    assert records[1].sequence == "ATGGCTTAA"
    assert records[1].metadata["strand"] == "-"
    assert records[1].metadata["protein_id"] == "YP_2"

    # Embedded ##FASTA single-file GFF3 support
    combined_gff = tmp_path / "embedded.gff3"
    combined_gff.write_text(
        "\n".join(gff_lines) + "\n##FASTA\n" + fasta_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    embedded_records = parser.parse_gff_fasta(combined_gff, combined_gff)
    assert [r.sequence for r in embedded_records] == ["ATGGCTTAA", "ATGGCTTAA"]


def test_reference_manager_from_kazusa_and_cocoputs(tmp_path) -> None:
    manager = ReferenceManager()
    kazusa_counts_text = (
        "UUU 17.6(714298)  UCU 15.2(618711)  UAU 12.2(  4956)  UGU 10.6(430311)\n"
        "UUC 20.3(824692)  UCC 17.7(718892)  UAC 15.3(622407)  UAA  0.8( 32100)\n"
    )
    prof_counts = manager.from_kazusa("human_sub", kazusa_counts_text)
    assert len(prof_counts.counts) == 61
    assert "TAA" not in prof_counts.counts
    assert prof_counts.counts["TTT"] == 714298.0
    assert prof_counts.counts["TAT"] == 4956.0
    assert prof_counts.metadata["value_type"] == "count"

    kazusa_freq_file = tmp_path / "kazusa_freq.txt"
    kazusa_freq_file.write_text("UUU 17.6  UUC 20.3  AUG 22.0  UAA 1.0\n", encoding="utf-8")
    prof_freq = manager.from_kazusa("freq_only", kazusa_freq_file)
    assert prof_freq.counts["TTT"] == pytest.approx(17.6)
    assert prof_freq.counts["ATG"] == pytest.approx(22.0)
    assert prof_freq.metadata["value_type"] == "frequency"

    with pytest.raises(ReferenceDataError, match="No valid Kazusa"):
        manager.from_kazusa("bad_kazusa", "not a codon table")

    # CoCoPUTs TSV with 64 codon columns and Species filtering
    code = GeneticCode.from_ncbi(1)
    all_codons = sorted(code.forward_table)
    header = ["Taxid", "Species"] + all_codons
    human_vals = ["9606", "Homo sapiens"] + [str(100 + idx) for idx in range(64)]
    chicken_vals = ["9031", "Gallus gallus"] + [str(200 + idx) for idx in range(64)]
    cocoputs_tsv = tmp_path / "cocoputs.tsv"
    cocoputs_tsv.write_text(
        "\t".join(header) + "\n" + "\t".join(human_vals) + "\n" + "\t".join(chicken_vals) + "\n",
        encoding="utf-8",
    )
    chicken_prof = manager.from_cocoputs("gallus_coco", cocoputs_tsv, species="Gallus gallus")
    assert len(chicken_prof.counts) == 61
    assert "TAA" not in chicken_prof.counts
    assert chicken_prof.counts["AAA"] == pytest.approx(200.0 + all_codons.index("AAA"))

    with pytest.raises(ReferenceDataError, match="was not found"):
        manager.from_cocoputs("missing_sp", cocoputs_tsv, species="Danio rerio")


def test_genbank_transl_table_and_codon_start_regressions(tmp_path) -> None:
    """GenBank parser and analyzer must honor /transl_table, /codon_start, and partial boundaries."""

    from Bio import SeqIO
    from Bio.Seq import Seq
    from Bio.SeqFeature import AfterPosition, BeforePosition, FeatureLocation, SeqFeature
    from Bio.SeqRecord import SeqRecord

    from codonkit.analyzer import AnalysisConfig
    from codonkit.models import ValidationConfig

    # 1. Synthetic CDS annotated for NCBI Table 5 (Invertebrate Mitochondrial):
    #    AGA encodes Ser (S) in table 5, whereas standard table 1 translates AGA as Arg (R).
    table5_rec = SeqRecord(
        Seq("ATGAGAAGCTAA"),
        id="INV_MT1",
        name="INV_MT1",
        description="Synthetic invertebrate mtDNA CDS",
        annotations={"molecule_type": "DNA"},
    )
    table5_rec.features = [
        SeqFeature(
            FeatureLocation(0, 12, strand=1),
            type="CDS",
            qualifiers={
                "gene": ["cox_syn"],
                "transl_table": ["5"],
                "codon_start": ["1"],
                "translation": ["MSS"],
            },
        )
    ]
    gb_table5 = tmp_path / "table5.gb"
    with gb_table5.open("w", encoding="utf-8") as handle:
        SeqIO.write([table5_rec], handle, "genbank")

    parsed_t5 = SequenceParser().parse(gb_table5)
    assert len(parsed_t5) == 1
    assert parsed_t5[0].metadata["transl_table"] == 5
    assert parsed_t5[0].metadata["codon_start"] == 1

    # Default analyzer honors /transl_table=5 and reports Serine (S), zero Arginine (R)
    res_t5 = CodonAnalyzer().analyze_file(gb_table5)[0]
    assert res_t5.validation.is_valid
    assert res_t5.validation.genetic_code == 5
    assert res_t5.metadata["genetic_code"] == 5
    assert res_t5.amino_acid_composition["M"] == pytest.approx(1 / 3)
    assert res_t5.amino_acid_composition["S"] == pytest.approx(2 / 3)
    assert res_t5.amino_acid_composition.get("R", 0.0) == 0.0

    # Explicit conflicting genetic_code=1 must fail rather than silently mis-translating
    strict_code1 = CodonAnalyzer(AnalysisConfig(validation=ValidationConfig(genetic_code=1)))
    with pytest.raises(SequenceValidationError, match="transl_table=5.*conflicts with configured genetic code 1"):
        strict_code1.analyze_file(gb_table5)

    # 2. Partial CDS with /codon_start=2 (<1..>12):
    #    Raw bases "ATGGCTGCTTAA" look like M-A-A-* in frame 0,
    #    but /codon_start=2 means base 1 ('A') is upstream partial,
    #    complete codons are TGG (W), CTG (L), CTT (L), plus trailing 'AA'.
    partial_rec = SeqRecord(
        Seq("ATGGCTGCTTAA"),
        id="PARTIAL1",
        name="PARTIAL1",
        description="5' and 3' partial CDS with codon_start=2",
        annotations={"molecule_type": "DNA"},
    )
    partial_rec.features = [
        SeqFeature(
            FeatureLocation(BeforePosition(0), AfterPosition(12), strand=1),
            type="CDS",
            qualifiers={
                "gene": ["pol_frag"],
                "codon_start": ["2"],
                "translation": ["WLL"],
            },
        )
    ]
    gb_partial = tmp_path / "partial_cs2.gb"
    with gb_partial.open("w", encoding="utf-8") as handle:
        SeqIO.write([partial_rec], handle, "genbank")

    parsed_partial = SequenceParser().parse(gb_partial)
    assert parsed_partial[0].sequence == "TGGCTGCTTAA"
    assert parsed_partial[0].metadata["codon_start"] == 2
    assert parsed_partial[0].metadata["partial_5prime"] is True
    assert parsed_partial[0].metadata["partial_3prime"] is True

    # Default complete-CDS mode rejects partial CDSs explicitly
    with pytest.raises(SequenceValidationError, match="5'-partial"):
        CodonAnalyzer().analyze_file(gb_partial)

    # Partial mode analyzes exact /codon_start=2 codons (TGG=W, CTG=L, CTT=L)
    partial_analyzer = CodonAnalyzer(AnalysisConfig(validation=ValidationConfig(allow_partial=True)))
    res_partial = partial_analyzer.analyze_file(gb_partial)[0]
    assert res_partial.validation.is_valid
    assert res_partial.metrics["sense_codons"] == 3
    assert res_partial.codon_counts["TGG"] == 1
    assert res_partial.codon_counts["CTG"] == 1
    assert res_partial.codon_counts["CTT"] == 1
    assert res_partial.amino_acid_composition["W"] == pytest.approx(1 / 3)
    assert res_partial.amino_acid_composition["L"] == pytest.approx(2 / 3)

    # Invalid /codon_start=4 must be rejected during GenBank parsing
    bad_cs_rec = SeqRecord(
        Seq("ATGGCTTAA"),
        id="BAD_CS",
        name="BAD_CS",
        annotations={"molecule_type": "DNA"},
    )
    bad_cs_rec.features = [
        SeqFeature(FeatureLocation(0, 9, strand=1), type="CDS", qualifiers={"codon_start": ["4"]})
    ]
    gb_bad_cs = tmp_path / "bad_cs.gb"
    with gb_bad_cs.open("w", encoding="utf-8") as handle:
        SeqIO.write([bad_cs_rec], handle, "genbank")
    with pytest.raises(SequenceValidationError, match="Invalid /codon_start"):
        SequenceParser().parse(gb_bad_cs)


def test_gff3_multi_segment_phase_consistency_and_empty_inputs(tmp_path) -> None:
    """GFF3 parser must validate splice-junction phases and reject empty sequence inputs."""

    fasta = tmp_path / "ctg.fa"
    # Exon 1 (1..4): "ATGG" (len=4, phase=0 -> 1 trailing base 'G' -> next segment MUST have phase=2)
    # Intron (5..6): "GT"
    # Exon 2 (7..11): "CTTAA" (len=5, phase=2 -> completes 'G'+'CT'='GCT' followed by 'TAA')
    fasta.write_text(">ctg1\nATGGGTCTTAA\n", encoding="utf-8")

    valid_gff = tmp_path / "valid_split.gff3"
    valid_gff.write_text(
        "##gff-version 3\n"
        "ctg1\tsrc\tCDS\t1\t4\t.\t+\t0\tID=cds1;Parent=tx1\n"
        "ctg1\tsrc\tCDS\t7\t11\t.\t+\t2\tID=cds1;Parent=tx1\n",
        encoding="utf-8",
    )
    recs = SequenceParser().parse_gff_fasta(fasta, valid_gff)
    assert len(recs) == 1
    assert recs[0].sequence == "ATGGCTTAA"

    # Contradictory second phase (phase=0 instead of required phase=2) must fail
    bad_phase_gff = tmp_path / "bad_phase.gff3"
    bad_phase_gff.write_text(
        "##gff-version 3\n"
        "ctg1\tsrc\tCDS\t1\t4\t.\t+\t0\tID=cds1;Parent=tx1\n"
        "ctg1\tsrc\tCDS\t7\t11\t.\t+\t0\tID=cds1;Parent=tx1\n",
        encoding="utf-8",
    )
    with pytest.raises(SequenceValidationError, match="Inconsistent GFF3 CDS phase.*has phase 0, expected 2"):
        SequenceParser().parse_gff_fasta(fasta, bad_phase_gff)

    # Missing phase '.' on a CDS row must also fail per GFF3 specification
    missing_phase_gff = tmp_path / "missing_phase.gff3"
    missing_phase_gff.write_text(
        "##gff-version 3\nctg1\tsrc\tCDS\t1\t9\t.\t+\t.\tID=cds_dot\n",
        encoding="utf-8",
    )
    with pytest.raises(SequenceValidationError, match="Invalid or missing GFF3 CDS phase"):
        SequenceParser().parse_gff_fasta(fasta, missing_phase_gff)

    # Empty FASTA file, whitespace string, and directory path must fail cleanly
    empty_fa = tmp_path / "empty.fasta"
    empty_fa.write_text("", encoding="utf-8")
    with pytest.raises(SequenceValidationError, match="No sequence records"):
        SequenceParser().parse(empty_fa)
    with pytest.raises(SequenceValidationError, match="empty"):
        SequenceParser().parse("   ")
    with pytest.raises(SequenceValidationError, match="directory"):
        SequenceParser().parse(tmp_path)
