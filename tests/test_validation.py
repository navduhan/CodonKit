"""Tests for coding-sequence normalization and validation policies."""

import pytest

from codonkit.exceptions import SequenceValidationError
from codonkit.models import SequenceRecord, ValidationConfig
from codonkit.validation import SequenceValidator


def test_valid_complete_cds() -> None:
    report = SequenceValidator().validate(SequenceRecord("gene", "ATGGCTTAA"))
    assert report.is_valid
    assert report.normalized_sequence == "ATGGCTTAA"


def test_rna_conversion_and_warning() -> None:
    report = SequenceValidator().validate(SequenceRecord("rna", "AUGGCUUAA"))
    assert report.is_valid
    assert report.normalized_sequence == "ATGGCTTAA"
    assert [issue.code for issue in report.warnings] == ["rna_input"]


def test_internal_stop_is_error() -> None:
    report = SequenceValidator().validate(SequenceRecord("bad", "ATGTAAGCTTAA"))
    assert not report.is_valid
    assert "internal_stop" in {issue.code for issue in report.errors}


def test_ambiguous_policy_skip_warns() -> None:
    config = ValidationConfig(ambiguous_policy="skip")
    report = SequenceValidator(config).validate(SequenceRecord("ambiguous", "ATGNNNTAA"))
    assert report.is_valid
    assert report.warnings[0].code == "ambiguous_codon"


def test_strict_raise_collects_message() -> None:
    with pytest.raises(SequenceValidationError, match="not a stop codon"):
        SequenceValidator().validate(SequenceRecord("partial", "ATGGCT"), raise_on_error=True)


def test_partial_sequence_relaxes_boundaries() -> None:
    config = ValidationConfig(allow_partial=True)
    report = SequenceValidator(config).validate(SequenceRecord("partial", "GCTGCCA"))
    assert report.is_valid
    assert any(issue.code == "incomplete_codon" for issue in report.warnings)


def test_ambiguous_policy_allow_clarifies_exclusion_from_codon_metrics() -> None:
    config = ValidationConfig(ambiguous_policy="allow")
    report = SequenceValidator(config).validate(SequenceRecord("ambiguous_allow", "ATGNNNTAA"))
    assert report.is_valid
    assert len(report.warnings) == 1
    assert report.warnings[0].code == "ambiguous_codon"
    assert "accepted (excluded from unambiguous codon metrics)" in report.warnings[0].message


def test_non_standard_genetic_codes_validation() -> None:
    # Table 2 (Vertebrate Mitochondrial): TGA is Trp (sense), AGA is stop
    mito_validator = SequenceValidator(ValidationConfig(genetic_code=2))
    mito_report = mito_validator.validate(SequenceRecord("mt_cox1", "ATGTGAGCTAGA"))
    assert mito_report.is_valid

    # Table 11 (Bacterial): GTG is a valid start codon
    bact_validator = SequenceValidator(ValidationConfig(genetic_code=11))
    bact_report = bact_validator.validate(SequenceRecord("bact_cds", "GTGGCTTAA"))
    assert bact_report.is_valid
