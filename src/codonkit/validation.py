"""
CodonKit Coding-Sequence Validation

This module normalizes DNA/RNA input and applies configurable coding-sequence
quality checks. Validation is non-destructive: every finding is returned in a
structured report, while strict callers may request an exception for errors.

Checks:
    - Empty input, whitespace, RNA conversion, and unsupported symbols
    - Per-record transl_table resolution, partial-boundary checks, and /translation parity
    - Reading-frame offset and triplet divisibility
    - Required start and terminal stop codons
    - Internal stops and ambiguous codons
    - Partial-sequence policy and supported genetic code

Classes:
    - SequenceValidator: Reusable validator configured for one analysis policy.

:Created: July 20, 2026
:Updated: December 1, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

import re
from typing import Literal, cast

from .exceptions import ReferenceDataError, SequenceValidationError
from .genetic_code import GeneticCode
from .models import SequenceRecord, ValidationConfig, ValidationIssue, ValidationReport

IUPAC_DNA = frozenset("ACGTRYSWKMBDHVN")


class SequenceValidator:
    """Validate and normalize coding sequences under a fixed policy."""

    def __init__(self, config: ValidationConfig | None = None) -> None:
        """Initialize the validator and resolve its selected genetic code."""

        self.config = config or ValidationConfig()
        self.genetic_code = GeneticCode.from_ncbi(self.config.genetic_code)

    def _resolve_genetic_code(
        self,
        record: SequenceRecord,
        issues: list[ValidationIssue],
    ) -> GeneticCode:
        """Resolve effective GeneticCode from record metadata or validator config."""

        raw_tt = record.metadata.get("transl_table")
        if raw_tt is None or str(raw_tt).strip() == "":
            return self.genetic_code
        try:
            annotated_table = int(str(raw_tt).strip())
            record_code = GeneticCode.from_ncbi(annotated_table)
        except (ValueError, ReferenceDataError):
            issues.append(
                ValidationIssue(
                    "invalid_genetic_code",
                    f"Sequence metadata specifies unsupported transl_table={raw_tt!r}.",
                    "error",
                )
            )
            return self.genetic_code

        if self.config.respect_record_genetic_code:
            return record_code
        if annotated_table != self.genetic_code.table_id:
            issues.append(
                ValidationIssue(
                    "genetic_code_mismatch",
                    f"Sequence specifies transl_table={annotated_table}, which conflicts with "
                    f"configured genetic code {self.genetic_code.table_id}.",
                    "error",
                )
            )
        return self.genetic_code

    def validate(self, record: SequenceRecord, *, raise_on_error: bool = False) -> ValidationReport:
        """Validate one sequence record and return every detected issue.

        Parameters
        ----------
        record:
            Input record containing an identifier and nucleotide sequence.
        raise_on_error:
            Raise :class:`SequenceValidationError` after collecting errors.
            The default returns an invalid report for batch-friendly behavior.
        """

        raw = re.sub(r"\s+", "", record.sequence).upper()
        issues: list[ValidationIssue] = []
        effective_code = self._resolve_genetic_code(record, issues)

        if not raw:
            issues.append(ValidationIssue("empty_sequence", "The sequence is empty.", "error"))
            return self._finish(record.identifier, raw, issues, raise_on_error, genetic_code=effective_code.table_id)

        if "U" in raw:
            severity = cast(Literal["warning", "error"], "warning" if self.config.convert_rna else "error")
            issues.append(
                ValidationIssue(
                    "rna_input",
                    "RNA base U was detected." + (" It was converted to T." if self.config.convert_rna else ""),
                    severity,
                )
            )
            if self.config.convert_rna:
                raw = raw.replace("U", "T")

        invalid = [(index, base) for index, base in enumerate(raw) if base not in IUPAC_DNA]
        for index, base in invalid[:25]:
            issues.append(ValidationIssue("invalid_character", f"Unsupported nucleotide {base!r}.", "error", index))
        if len(invalid) > 25:
            issues.append(
                ValidationIssue(
                    "invalid_character_limit", f"{len(invalid) - 25} additional invalid symbols were omitted.", "error"
                )
            )

        partial_5prime = bool(record.metadata.get("partial_5prime"))
        partial_3prime = bool(record.metadata.get("partial_3prime"))
        is_pseudo = bool(record.metadata.get("pseudo"))
        if is_pseudo:
            pseudo_severity = cast(Literal["warning", "error"], "warning" if self.config.allow_partial else "error")
            issues.append(
                ValidationIssue(
                    "pseudogene",
                    "Annotated feature is marked as /pseudo or /pseudogene.",
                    pseudo_severity,
                )
            )
        if partial_5prime:
            p5_severity = cast(
                Literal["warning", "error"],
                "error" if (self.config.require_start and not self.config.allow_partial) else "warning",
            )
            issues.append(
                ValidationIssue(
                    "partial_5prime",
                    "Annotated coding feature is 5'-partial; enable allow_partial/--partial for partial CDSs.",
                    p5_severity,
                    0,
                )
            )
        if partial_3prime:
            p3_severity = cast(
                Literal["warning", "error"],
                "error" if (self.config.require_stop and not self.config.allow_partial) else "warning",
            )
            issues.append(
                ValidationIssue(
                    "partial_3prime",
                    "Annotated coding feature is 3'-partial; enable allow_partial/--partial for partial CDSs.",
                    p3_severity,
                    len(raw),
                )
            )

        framed = raw[self.config.reading_frame :]
        if self.config.reading_frame and len(raw) <= self.config.reading_frame:
            issues.append(
                ValidationIssue(
                    "invalid_reading_frame", "The reading-frame offset removes the complete sequence.", "error"
                )
            )
        remainder = len(framed) % 3
        if remainder:
            severity = cast(Literal["warning", "error"], "warning" if self.config.allow_partial else "error")
            issues.append(
                ValidationIssue(
                    "incomplete_codon",
                    f"Sequence length in frame leaves {remainder} trailing nucleotide(s).",
                    severity,
                    len(raw) - remainder,
                )
            )

        codons = [framed[index : index + 3] for index in range(0, len(framed) - 2, 3)]
        ambiguous = [(index, codon) for index, codon in enumerate(codons) if set(codon) - set("ACGT")]
        for index, codon in ambiguous:
            severity = cast(
                Literal["warning", "error"], "error" if self.config.ambiguous_policy == "reject" else "warning"
            )
            action = {
                "reject": "rejected",
                "skip": "skipped",
                "allow": "accepted (excluded from unambiguous codon metrics)",
            }[self.config.ambiguous_policy]
            issues.append(
                ValidationIssue(
                    "ambiguous_codon",
                    f"Ambiguous codon {codon} will be {action}.",
                    severity,
                    self.config.reading_frame + index * 3,
                )
            )

        if codons:
            if (
                self.config.require_start
                and not self.config.allow_partial
                and codons[0] not in effective_code.start_codons
            ):
                issues.append(
                    ValidationIssue(
                        "missing_start",
                        f"First codon {codons[0]} is not a start codon for genetic code {effective_code.table_id}.",
                        "error",
                        self.config.reading_frame,
                    )
                )
            if (
                self.config.require_stop
                and not self.config.allow_partial
                and codons[-1] not in effective_code.stop_codons
            ):
                issues.append(
                    ValidationIssue(
                        "missing_stop",
                        f"Final codon {codons[-1]} is not a stop codon for genetic code {effective_code.table_id}.",
                        "error",
                        self.config.reading_frame + (len(codons) - 1) * 3,
                    )
                )
            for index, codon in enumerate(codons[:-1]):
                if codon in effective_code.stop_codons:
                    issues.append(
                        ValidationIssue(
                            "internal_stop",
                            f"Internal stop codon {codon} was found.",
                            "error",
                            self.config.reading_frame + index * 3,
                        )
                    )

            expected_aa = record.metadata.get("translation")
            if (
                isinstance(expected_aa, str)
                and expected_aa
                and not invalid
                and not ambiguous
                and not is_pseudo
                and not record.metadata.get("has_translation_exception")
                and self.config.reading_frame == 0
            ):
                coding_codons = (
                    codons[:-1]
                    if (codons[-1] in effective_code.stop_codons and not partial_3prime)
                    else codons
                )
                actual_aa = "".join(effective_code.translate(codon) or "X" for codon in coding_codons)
                matches = len(actual_aa) == len(expected_aa) and (
                    actual_aa == expected_aa
                    or (
                        not partial_5prime
                        and bool(coding_codons)
                        and coding_codons[0] in effective_code.start_codons
                        and expected_aa.startswith("M")
                        and actual_aa[1:] == expected_aa[1:]
                    )
                )
                if not matches:
                    issues.append(
                        ValidationIssue(
                            "translation_mismatch",
                            f"Translated sequence (length {len(actual_aa)}) does not match annotated "
                            f"/translation qualifier (length {len(expected_aa)}) under genetic code "
                            f"{effective_code.table_id}.",
                            "error",
                        )
                    )

        return self._finish(
            record.identifier,
            raw,
            issues,
            raise_on_error,
            genetic_code=effective_code.table_id,
        )

    def _finish(
        self,
        identifier: str,
        sequence: str,
        issues: list[ValidationIssue],
        raise_on_error: bool,
        *,
        genetic_code: int | None = None,
    ) -> ValidationReport:
        """Build a report and optionally convert error findings to an exception."""

        resolved_code = genetic_code if genetic_code is not None else self.config.genetic_code
        report = ValidationReport(identifier, sequence, issues, resolved_code, self.config.reading_frame)
        if raise_on_error and not report.is_valid:
            raise SequenceValidationError("; ".join(issue.message for issue in report.errors))
        return report
