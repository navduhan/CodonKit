"""
CodonKit Domain Exceptions

This module defines focused exception types used by the package. Callers may
catch the common :class:`CodonKitError` base class or respond precisely to
input, reference-data, analysis, and optional-dependency failures.

Exceptions:
    - CodonKitError: Base class for package-specific failures.
    - SequenceValidationError: Raised when strict sequence validation fails.
    - ReferenceDataError: Raised for incomplete or malformed reference data.
    - AnalysisError: Raised when a metric cannot be calculated meaningfully.
    - OptionalDependencyError: Raised when a requested extra is unavailable.

:Created: July 20, 2026
:Updated: July 20, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""


class CodonKitError(Exception):
    """Base exception for all anticipated CodonKit errors."""


class SequenceValidationError(CodonKitError, ValueError):
    """Indicate that a coding sequence violates strict validation settings."""


class ReferenceDataError(CodonKitError, ValueError):
    """Indicate that codon reference data are absent, invalid, or incomplete."""


class AnalysisError(CodonKitError, ValueError):
    """Indicate that an analysis cannot produce a scientifically valid result."""


class OptionalDependencyError(CodonKitError, ImportError):
    """Indicate that an explicitly requested optional feature needs an extra."""
