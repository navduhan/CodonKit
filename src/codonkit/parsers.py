"""
CodonKit Sequence and Metadata Parsers

This module provides batch-friendly readers for FASTA, GenBank, GFF3, delimited
tables, ZIP archives, open text streams, and directly supplied nucleotide
strings. FASTA and GFF3 parsing are implemented in the standard library;
GenBank parsing uses Biopython when requested.

Features:
    - Duplicate identifier detection across every input source
    - INSDC GenBank /transl_table, /codon_start, and partial-boundary extraction
    - GFF3 strand, coordinate, and multi-segment CDS splice-phase validation
    - Transparent DNA/RNA sequence preservation for later validation
    - Metadata attachment from CSV and TSV files
    - Safe ZIP member inspection without extracting archive contents

Classes:
    - SequenceParser: Unified high-level parser for supported input formats.

:Created: July 20, 2026
:Updated: December 1, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

import csv
import io
import shlex
import urllib.parse
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO, cast

from .exceptions import OptionalDependencyError, ReferenceDataError, SequenceValidationError
from .genetic_code import GeneticCode
from .models import SequenceRecord

_IUPAC_COMPLEMENT = str.maketrans(
    "ACGTRYSWKMBDHVNacgtryswkmbdhvnUu",
    "TGCAYRSWMKVHDBNtgcayrswmkvhdbnAa",
)


@dataclass(slots=True)
class _GffInterval:
    """Store one parsed GFF3 interval row for spliced CDS reconstruction."""

    line_num: int
    seqid: str
    start: int
    end: int
    strand: str
    phase: int
    attributes: dict[str, str]


def _reverse_complement_iupac(sequence: str) -> str:
    """Return reverse-complemented DNA string supporting full IUPAC codes."""

    return sequence.translate(_IUPAC_COMPLEMENT)[::-1]


def _parse_gff_attributes(raw_attributes: str) -> dict[str, str]:
    """Parse GFF3 column-9 key=value pairs with percent-encoding decoded."""

    attrs: dict[str, str] = {}
    if not raw_attributes or raw_attributes.strip() == ".":
        return attrs
    for item in raw_attributes.split(";"):
        token = item.strip()
        if not token or "=" not in token:
            continue
        key, value = token.split("=", 1)
        clean_key = urllib.parse.unquote(key.strip())
        clean_val = urllib.parse.unquote(value.strip())
        if clean_key:
            attrs[clean_key] = clean_val
    return attrs


class SequenceParser:
    """Read supported sequence inputs into consistent sequence records."""

    def parse(self, source: str | Path | TextIO, *, fmt: str | None = None) -> list[SequenceRecord]:
        """Parse a path, text stream, or direct nucleotide sequence.

        Format is inferred from file extensions when omitted. Plain strings
        that do not identify existing paths are treated as pasted sequences
        unless they begin with ``>`` and therefore represent FASTA text.
        Raises :class:`SequenceValidationError` when no sequence records exist.
        """

        if hasattr(source, "read"):
            records = list(self.parse_fasta(cast(TextIO, source)))
            if not records:
                raise SequenceValidationError("No sequence records were found in input stream.")
            return records
        if isinstance(source, str):
            text = source.strip()
            if not text:
                raise SequenceValidationError("Sequence input is empty.")
            if text.startswith(">"):
                records = list(self.parse_fasta(io.StringIO(text)))
                if not records:
                    raise SequenceValidationError("No sequence records were found in FASTA input.")
                return records
            compact = "".join(text.split()).upper()
            if compact and not (set(compact) - set("ACGTURYSWKMBDHVN")):
                return [SequenceRecord(identifier="sequence_1", sequence=text)]
        path = Path(source)
        if path.exists():
            if path.is_dir():
                raise SequenceValidationError(f"Sequence input path is a directory, not a file: {path}")
            inferred = (fmt or path.suffix.lstrip(".")).lower()
            if inferred in {"fa", "fna", "fas", "fasta"}:
                with path.open(encoding="utf-8") as handle:
                    records = list(self.parse_fasta(handle))
            elif inferred in {"gb", "gbk", "genbank"}:
                records = list(self.parse_genbank(path))
            elif inferred in {"csv", "tsv", "txt"}:
                records = list(self.parse_table(path))
            elif inferred == "zip":
                records = list(self.parse_zip(path))
            elif inferred in {"gff", "gff3"}:
                records = self.parse_gff_fasta(path, path)
            else:
                raise ValueError(f"Unsupported sequence input format: {path.suffix or fmt}")
            if not records:
                raise SequenceValidationError(f"No sequence records were found in input file: {path}")
            return records
        return [SequenceRecord(identifier="sequence_1", sequence=str(source))]

    def parse_fasta(self, handle: Iterable[str]) -> Iterator[SequenceRecord]:
        """Yield records from FASTA-formatted text with duplicate checks."""

        identifier: str | None = None
        description = ""
        metadata: dict[str, Any] = {}
        sequence: list[str] = []
        seen: set[str] = set()
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if identifier is not None:
                    yield SequenceRecord(identifier, "".join(sequence), description, metadata)
                header = line[1:].strip()
                if not header:
                    raise SequenceValidationError(f"Empty FASTA header on line {line_number}.")
                fields = header.split(maxsplit=1)
                identifier = fields[0]
                description = fields[1] if len(fields) == 2 else ""
                if identifier in seen:
                    raise SequenceValidationError(f"Duplicate FASTA identifier: {identifier}")
                seen.add(identifier)
                sequence = []
                try:
                    tokens = shlex.split(description)
                except ValueError:
                    tokens = description.split()
                metadata = {
                    key: value
                    for token in tokens
                    if "=" in token
                    for key, value in [token.split("=", 1)]
                    if key
                }
            elif identifier is None:
                raise SequenceValidationError(f"FASTA sequence data precede the first header on line {line_number}.")
            else:
                sequence.append(line)
        if identifier is not None:
            yield SequenceRecord(identifier, "".join(sequence), description, metadata)

    def _parse_table_stream(self, handle: Iterable[str], *, delimiter: str) -> Iterator[SequenceRecord]:
        """Yield records from an open CSV/TSV text stream with duplicate checks."""

        reader = csv.DictReader(handle, delimiter=delimiter)
        normalized = {name.lower(): name for name in (reader.fieldnames or [])}
        id_column = normalized.get("identifier") or normalized.get("id") or normalized.get("name")
        sequence_column = normalized.get("sequence") or normalized.get("seq")
        if not id_column or not sequence_column:
            raise SequenceValidationError("Delimited input requires identifier/id/name and sequence/seq columns.")
        seen: set[str] = set()
        for row in reader:
            identifier = (row.get(id_column) or "").strip()
            if not identifier:
                raise SequenceValidationError("Delimited input contains an empty identifier.")
            if identifier in seen:
                raise SequenceValidationError(f"Duplicate table identifier: {identifier}")
            seen.add(identifier)
            metadata = {key: value for key, value in row.items() if key not in {id_column, sequence_column}}
            yield SequenceRecord(identifier, row.get(sequence_column) or "", metadata=metadata)

    def parse_table(self, path: str | Path) -> Iterator[SequenceRecord]:
        """Yield records from CSV/TSV containing identifier and sequence columns."""

        path = Path(path)
        delimiter = "," if path.suffix.lower() == ".csv" else "\t"
        with path.open(encoding="utf-8", newline="") as handle:
            yield from self._parse_table_stream(handle, delimiter=delimiter)

    @staticmethod
    def _disambiguate_genbank_id(
        identifier: str,
        source_id: str,
        index: int | None,
        seen: set[str],
    ) -> str:
        """Return a deterministic unique GenBank record or CDS identifier."""

        if identifier not in seen:
            return identifier
        prefixed = f"{source_id}_{identifier}"
        if prefixed not in seen:
            return prefixed
        if index is not None:
            indexed = f"{prefixed}_{index}"
            if indexed not in seen:
                return indexed
            base = indexed
        else:
            base = prefixed
        counter = 2
        while f"{base}_{counter}" in seen:
            counter += 1
        return f"{base}_{counter}"

    def parse_genbank(self, path: str | Path) -> Iterator[SequenceRecord]:
        """Yield CDS features, or whole records without CDS, from GenBank input.

        Applies INSDC ``/codon_start`` (1, 2, or 3) offsets to align partial
        coding features to their first complete codon, records ``/transl_table``
        and ``/translation`` qualifiers, and detects ``<`` / ``>`` partial
        feature boundaries across forward, reverse-complement, and joined CDSs.
        """

        try:
            from Bio import SeqIO
            from Bio.SeqFeature import AfterPosition, BeforePosition
        except ImportError as exc:
            raise OptionalDependencyError("GenBank parsing requires CodonKit[io].") from exc
        seen: set[str] = set()
        for source in SeqIO.parse(str(path), "genbank"):
            cds_features = [feature for feature in source.features if feature.type == "CDS"]
            if not cds_features:
                identifier = self._disambiguate_genbank_id(source.id, source.id, None, seen)
                seen.add(identifier)
                yield SequenceRecord(identifier, str(source.seq), source.description, dict(source.annotations))
                continue
            for index, feature in enumerate(cds_features, start=1):
                qualifiers = feature.qualifiers
                product = (qualifiers.get("product") or [""])[0]
                protein_id = (qualifiers.get("protein_id") or [""])[0]
                raw_identifier = (
                    qualifiers.get("locus_tag") or qualifiers.get("protein_id") or [f"{source.id}_CDS{index}"]
                )[0]
                identifier = self._disambiguate_genbank_id(raw_identifier, source.id, index, seen)
                seen.add(identifier)
                gene = (qualifiers.get("gene") or qualifiers.get("locus_tag") or [raw_identifier])[0]

                transl_table: int | None = None
                if "transl_table" in qualifiers and qualifiers["transl_table"]:
                    raw_tt = str(qualifiers["transl_table"][0]).strip()
                    try:
                        transl_table = int(raw_tt)
                    except ValueError as exc:
                        raise SequenceValidationError(
                            f"Invalid /transl_table {raw_tt!r} on GenBank CDS {identifier!r}."
                        ) from exc
                    try:
                        GeneticCode.from_ncbi(transl_table)
                    except ReferenceDataError as exc:
                        raise SequenceValidationError(
                            f"Unsupported /transl_table={transl_table} on GenBank CDS {identifier!r}."
                        ) from exc

                codon_start = 1
                if "codon_start" in qualifiers and qualifiers["codon_start"]:
                    raw_cs = str(qualifiers["codon_start"][0]).strip()
                    if raw_cs not in {"1", "2", "3"}:
                        raise SequenceValidationError(
                            f"Invalid /codon_start {raw_cs!r} on GenBank CDS {identifier!r}; expected 1, 2, or 3."
                        )
                    codon_start = int(raw_cs)

                raw_extracted = str(feature.extract(source.seq))
                if raw_extracted and len(raw_extracted) < codon_start:
                    raise SequenceValidationError(
                        f"GenBank CDS {identifier!r} (length {len(raw_extracted)}) "
                        f"is shorter than /codon_start={codon_start}."
                    )
                framed_sequence = raw_extracted[codon_start - 1 :] if raw_extracted else ""

                parts = list(feature.location.parts) if feature.location is not None else []
                partial_5prime = False
                partial_3prime = False
                if parts:
                    first_part, last_part = parts[0], parts[-1]
                    partial_5prime = (
                        isinstance(first_part.end, AfterPosition)
                        if first_part.strand == -1
                        else isinstance(first_part.start, BeforePosition)
                    )
                    partial_3prime = (
                        isinstance(last_part.start, BeforePosition)
                        if last_part.strand == -1
                        else isinstance(last_part.end, AfterPosition)
                    )

                annotated_translation = "".join(str((qualifiers.get("translation") or [""])[0]).split()).upper()
                has_translation_exception = any(
                    key in qualifiers for key in ("transl_except", "exception", "ribosomal_slippage")
                )
                is_pseudo = "pseudo" in qualifiers or "pseudogene" in qualifiers

                record_metadata: dict[str, Any] = {
                    "source_record": source.id,
                    "isolate": source.id,
                    "gene": gene,
                    "product": product,
                    "protein_id": protein_id,
                    "feature_index": index,
                    "location": str(feature.location),
                    "codon_start": codon_start,
                    "partial_5prime": partial_5prime,
                    "partial_3prime": partial_3prime,
                }
                if transl_table is not None:
                    record_metadata["transl_table"] = transl_table
                if annotated_translation:
                    record_metadata["translation"] = annotated_translation
                if has_translation_exception:
                    record_metadata["has_translation_exception"] = True
                if is_pseudo:
                    record_metadata["pseudo"] = True

                yield SequenceRecord(identifier, framed_sequence, product, record_metadata)

    def attach_metadata(
        self,
        records: list[SequenceRecord],
        path: str | Path,
        *,
        identifier_column: str = "identifier",
    ) -> list[SequenceRecord]:
        """Attach CSV/TSV metadata rows to records by unique identifier."""

        metadata_path = Path(path)
        delimiter = "," if metadata_path.suffix.lower() == ".csv" else "\t"
        with metadata_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter=delimiter))
        if not rows or identifier_column not in rows[0]:
            raise SequenceValidationError(f"Metadata requires a {identifier_column!r} column.")
        metadata_by_id: dict[str, dict[str, str | None]] = {}
        for row in rows:
            identifier = (row.get(identifier_column) or "").strip()
            if not identifier:
                raise SequenceValidationError("Metadata contains an empty identifier.")
            if identifier in metadata_by_id:
                raise SequenceValidationError(f"Duplicate metadata identifier: {identifier}")
            metadata_by_id[identifier] = row
        record_ids = {record.identifier for record in records}
        missing = sorted(record_ids - metadata_by_id.keys())
        if missing:
            raise SequenceValidationError(f"Metadata are missing for: {', '.join(missing)}")
        for record in records:
            record.metadata.update(
                {key: value for key, value in metadata_by_id[record.identifier].items() if key != identifier_column}
            )
        return records

    def parse_zip(self, path: str | Path) -> Iterator[SequenceRecord]:
        """Yield FASTA and delimited records directly from a ZIP archive."""

        fasta_suffixes = {".fa", ".fna", ".fas", ".fasta"}
        table_suffixes = {".csv", ".tsv"}
        seen: set[str] = set()
        with zipfile.ZipFile(path) as archive:
            for member in sorted(archive.namelist()):
                member_path = Path(member)
                suffix = member_path.suffix.lower()
                if (
                    member.endswith("/")
                    or member.startswith("__MACOSX/")
                    or "__MACOSX" in member_path.parts
                    or member_path.name.startswith("._")
                    or suffix not in (fasta_suffixes | table_suffixes)
                ):
                    continue
                with archive.open(member) as binary:
                    newline = "" if suffix in table_suffixes else None
                    with io.TextIOWrapper(binary, encoding="utf-8", newline=newline) as text:
                        records = (
                            self.parse_fasta(text)
                            if suffix in fasta_suffixes
                            else self._parse_table_stream(text, delimiter="," if suffix == ".csv" else "\t")
                        )
                        for record in records:
                            if record.identifier in seen:
                                raise SequenceValidationError(
                                    f"Duplicate identifier across ZIP members: {record.identifier}"
                                )
                            seen.add(record.identifier)
                            record.metadata["archive_member"] = member
                            yield record

    def parse_gff_fasta(
        self,
        fasta_path: str | Path,
        gff_path: str | Path,
        *,
        feature_type: str = "CDS",
    ) -> list[SequenceRecord]:
        """Extract spliced, strand- and phase-validated features from FASTA + GFF3."""

        f_path = Path(fasta_path)
        g_path = Path(gff_path)
        gff_lines: list[tuple[int, str]] = []
        embedded_fasta: list[str] = []
        in_fasta = False
        with g_path.open(encoding="utf-8") as gff_handle:
            for line_num, raw_line in enumerate(gff_handle, start=1):
                stripped = raw_line.strip()
                if in_fasta:
                    embedded_fasta.append(raw_line)
                    continue
                if stripped == "##FASTA":
                    in_fasta = True
                    continue
                if not stripped or stripped.startswith("#"):
                    continue
                gff_lines.append((line_num, raw_line.rstrip("\r\n")))

        if f_path.resolve() == g_path.resolve():
            contig_records = list(self.parse_fasta(embedded_fasta))
        else:
            with f_path.open(encoding="utf-8") as fasta_handle:
                fasta_lines = list(fasta_handle)
            if fasta_lines and fasta_lines[0].lstrip().startswith("##"):
                marker_idx = next(
                    (idx for idx, line in enumerate(fasta_lines) if line.strip() == "##FASTA"),
                    None,
                )
                contig_records = list(self.parse_fasta(fasta_lines[marker_idx + 1 :] if marker_idx is not None else []))
            else:
                contig_records = list(self.parse_fasta(fasta_lines))

        contigs = {rec.identifier: "".join(rec.sequence.split()) for rec in contig_records}
        if not contigs:
            raise SequenceValidationError("No contig sequences were found for GFF3 extraction.")

        grouped: dict[tuple[str, ...], list[_GffInterval]] = {}
        for row_idx, (line_num, line) in enumerate(gff_lines):
            parts = line.split("\t")
            if len(parts) != 9:
                raise SequenceValidationError(f"Malformed GFF3 row on line {line_num}: expected 9 tab columns.")
            seqid, _source, ftype, start_s, end_s, _score, strand_s, phase_s, attr_s = parts
            if ftype != feature_type:
                continue
            if seqid not in contigs:
                raise SequenceValidationError(f"GFF3 line {line_num} references unknown contig {seqid!r}.")
            try:
                start = int(start_s)
                end = int(end_s)
            except ValueError as exc:
                raise SequenceValidationError(f"Invalid GFF3 coordinates on line {line_num}.") from exc
            if start < 1 or end < start or end > len(contigs[seqid]):
                raise SequenceValidationError(
                    f"GFF3 coordinates {start}..{end} out of range for contig {seqid!r} (length {len(contigs[seqid])})."
                )
            if strand_s not in {"+", "-", ".", "?"}:
                raise SequenceValidationError(f"Invalid GFF3 strand {strand_s!r} on line {line_num}.")
            if feature_type == "CDS":
                if phase_s not in {"0", "1", "2"}:
                    raise SequenceValidationError(
                        f"Invalid or missing GFF3 CDS phase {phase_s!r} on line {line_num}; expected 0, 1, or 2."
                    )
                phase = int(phase_s)
            else:
                if phase_s not in {"0", "1", "2", "."}:
                    raise SequenceValidationError(f"Invalid GFF3 phase {phase_s!r} on line {line_num}.")
                phase = int(phase_s) if phase_s in {"0", "1", "2"} else 0

            attrs = _parse_gff_attributes(attr_s)
            parent = attrs.get("Parent", "")
            feat_id = attrs.get("ID", "")
            if parent and feat_id:
                group_key: tuple[str, ...] = ("parent_id", seqid, parent, feat_id)
            elif parent:
                group_key = ("parent", seqid, parent)
            elif feat_id:
                group_key = ("id", seqid, feat_id)
            else:
                group_key = ("row", str(row_idx))
            grouped.setdefault(group_key, []).append(
                _GffInterval(
                    line_num=line_num,
                    seqid=seqid,
                    start=start,
                    end=end,
                    strand=strand_s,
                    phase=phase,
                    attributes=attrs,
                )
            )

        records: list[SequenceRecord] = []
        seen: set[str] = set()
        for index, intervals in enumerate(grouped.values(), start=1):
            first = intervals[0]
            seqid = first.seqid
            distinct_strands = {item.strand for item in intervals}
            if len(distinct_strands) > 1:
                lines_str = ", ".join(str(item.line_num) for item in intervals)
                raise SequenceValidationError(
                    f"Inconsistent strands {sorted(distinct_strands)} across GFF3 {feature_type} segments "
                    f"on {seqid!r} (lines {lines_str})."
                )
            if len(intervals) > 1 and first.strand in {".", "?"}:
                raise SequenceValidationError(
                    f"Multi-segment GFF3 {feature_type} feature on line {first.line_num} requires '+' or '-' strand."
                )
            strand = "-" if first.strand == "-" else "+"
            contig_seq = contigs[seqid]
            if strand == "-":
                ordered = sorted(intervals, key=lambda item: (-item.end, -item.start))
                for idx in range(1, len(ordered)):
                    if ordered[idx].end >= ordered[idx - 1].start:
                        raise SequenceValidationError(
                            f"Overlapping GFF3 {feature_type} segments on {seqid!r} "
                            f"(lines {ordered[idx - 1].line_num} and {ordered[idx].line_num})."
                        )
                pieces = [_reverse_complement_iupac(contig_seq[item.start - 1 : item.end]) for item in ordered]
            else:
                ordered = sorted(intervals, key=lambda item: (item.start, item.end))
                for idx in range(1, len(ordered)):
                    if ordered[idx].start <= ordered[idx - 1].end:
                        raise SequenceValidationError(
                            f"Overlapping GFF3 {feature_type} segments on {seqid!r} "
                            f"(lines {ordered[idx - 1].line_num} and {ordered[idx].line_num})."
                        )
                pieces = [contig_seq[item.start - 1 : item.end] for item in ordered]

            if feature_type == "CDS":
                for idx in range(1, len(ordered)):
                    prev = ordered[idx - 1]
                    curr = ordered[idx]
                    prev_len = prev.end - prev.start + 1
                    expected_phase = (prev.phase - prev_len) % 3
                    if curr.phase != expected_phase:
                        raise SequenceValidationError(
                            f"Inconsistent GFF3 CDS phase on line {curr.line_num}: segment {idx + 1} has phase "
                            f"{curr.phase}, expected {expected_phase} after segment {idx} "
                            f"(line {prev.line_num}, length {prev_len}, phase {prev.phase})."
                        )

            initial_phase = ordered[0].phase
            raw_spliced = "".join(pieces)
            if raw_spliced and len(raw_spliced) <= initial_phase:
                raise SequenceValidationError(
                    f"GFF3 {feature_type} feature on line {ordered[0].line_num} (length {len(raw_spliced)}) "
                    f"is not longer than initial phase {initial_phase}."
                )
            spliced = raw_spliced[initial_phase:]

            merged_attrs: dict[str, str] = {}
            for item in ordered:
                for key, val in item.attributes.items():
                    merged_attrs.setdefault(key, val)

            raw_id = (
                merged_attrs.get("ID")
                or merged_attrs.get("locus_tag")
                or merged_attrs.get("protein_id")
                or merged_attrs.get("Name")
                or merged_attrs.get("gene")
                or f"{seqid}_{feature_type}{index}"
            )
            identifier = self._disambiguate_genbank_id(raw_id, seqid, index, seen)
            seen.add(identifier)
            product = merged_attrs.get("product", "")
            locus_tag = merged_attrs.get("locus_tag", "")
            gene = merged_attrs.get("gene") or merged_attrs.get("Name") or locus_tag
            protein_id = merged_attrs.get("protein_id", "")
            transl_table_raw = merged_attrs.get("transl_table", "").strip()
            transl_table: int | None = None
            if transl_table_raw:
                try:
                    transl_table = int(transl_table_raw)
                except ValueError as exc:
                    raise SequenceValidationError(
                        f"Invalid GFF3 transl_table {transl_table_raw!r} on feature {identifier!r}."
                    ) from exc
                try:
                    GeneticCode.from_ncbi(transl_table)
                except ReferenceDataError as exc:
                    raise SequenceValidationError(
                        f"Unsupported GFF3 transl_table={transl_table} on feature {identifier!r}."
                    ) from exc

            partial_5prime = (
                merged_attrs.get("partial", "").lower() == "true"
                or merged_attrs.get("five_prime_partial", "").lower() == "true"
                or "Start_range" in merged_attrs
            )
            partial_3prime = (
                merged_attrs.get("three_prime_partial", "").lower() == "true"
                or "End_range" in merged_attrs
            )
            is_pseudo = (
                merged_attrs.get("pseudo", "").lower() == "true"
                or "pseudogene" in merged_attrs
            )
            isolate = merged_attrs.get("isolate") or seqid
            record_meta: dict[str, Any] = {
                "seqid": seqid,
                "strand": strand,
                "gene": gene,
                "locus_tag": locus_tag,
                "protein_id": protein_id,
                "product": product,
                "transl_table": transl_table if transl_table is not None else "",
                "codon_start": initial_phase + 1,
                "partial_5prime": partial_5prime,
                "partial_3prime": partial_3prime,
                "isolate": isolate,
            }
            if is_pseudo:
                record_meta["pseudo"] = True
            records.append(
                SequenceRecord(
                    identifier=identifier,
                    sequence=spliced,
                    description=product,
                    metadata=record_meta,
                )
            )
        if not records:
            raise SequenceValidationError(f"No {feature_type!r} features were found in GFF3 input: {g_path}")
        return records
