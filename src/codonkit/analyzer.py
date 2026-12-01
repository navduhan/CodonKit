"""
CodonKit Analysis Interface

This module exposes the primary high-level Python API. :class:`CodonAnalyzer`
coordinates normalization, validation, intrinsic metrics, optional reference-
dependent adaptation statistics, multi-host comparisons, simulation, and
sliding-window profiles while keeping each calculation module independently
testable.

Classes:
    - AnalysisConfig: Controls optional analyses and profile resolution.
    - CodonAnalyzer: Analyze one record, many records, or a supported file.

:Created: July 20, 2026
:Updated: December 1, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

import hashlib
import pickle
import platform
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .__version__ import __version__
from .exceptions import AnalysisError
from .genetic_code import GeneticCode
from .metrics import (
    AdaptationMetrics,
    CodonUsageMetrics,
    CompositionMetrics,
    EvolutionaryMetrics,
    HostComparator,
    PairMetrics,
)
from .models import AnalysisResult, SequenceRecord, ValidationConfig, ValidationIssue, ValidationReport
from .parsers import SequenceParser
from .references import ReferenceManager, ReferenceProfile
from .validation import SequenceValidator


@dataclass(slots=True)
class AnalysisConfig:
    """Configure validation, windows, simulation, and reproducibility settings."""

    validation: ValidationConfig = field(default_factory=ValidationConfig)
    sliding_window: int = 30
    sliding_step: int = 1
    simulate_cai: int = 0
    random_seed: int = 1
    strict: bool = True
    threads: int = 1


_WORKER_ANALYZER: CodonAnalyzer | None = None


def _init_analyzer_worker(
    config: AnalysisConfig,
    reference: ReferenceProfile | None,
    hosts: dict[str, ReferenceProfile],
) -> None:
    """Initialize a reusable per-process CodonAnalyzer worker instance."""

    global _WORKER_ANALYZER
    _WORKER_ANALYZER = CodonAnalyzer(config, reference=reference, hosts=hosts)


def _analyze_record_worker(record: SequenceRecord) -> AnalysisResult:
    """Analyze one sequence record inside an initialized worker process."""

    if _WORKER_ANALYZER is None:
        raise RuntimeError("Worker analyzer was not initialized.")
    return _WORKER_ANALYZER.analyze(record)


_CodeBundle = tuple[GeneticCode, CodonUsageMetrics, AdaptationMetrics, PairMetrics, HostComparator]


class CodonAnalyzer:
    """Coordinate codon-usage and adaptation analyses through one interface."""

    def __init__(
        self,
        config: AnalysisConfig | None = None,
        *,
        reference: ReferenceProfile | None = None,
        hosts: dict[str, ReferenceProfile] | None = None,
    ) -> None:
        """Initialize an analyzer with optional target and host references."""

        self.config = config or AnalysisConfig()
        self.validator = SequenceValidator(self.config.validation)
        self.code = self.validator.genetic_code
        self.usage = CodonUsageMetrics(self.code)
        self.composition = CompositionMetrics()
        self.adaptation = AdaptationMetrics(self.code)
        self.pairs = PairMetrics(self.code)
        self.evolutionary = EvolutionaryMetrics()
        self.host_comparator = HostComparator(self.code)
        self._code_bundles: dict[int, _CodeBundle] = {
            self.code.table_id: (self.code, self.usage, self.adaptation, self.pairs, self.host_comparator)
        }
        self.reference = reference
        self.hosts = hosts or {}
        for profile in [reference, *self.hosts.values()]:
            if profile and profile.genetic_code != self.code.table_id:
                raise AnalysisError(
                    f"Reference {profile.name!r} uses genetic code {profile.genetic_code}; "
                    f"analyzer uses {self.code.table_id}."
                )

    def _bundle_for_code(self, table_id: int) -> _CodeBundle:
        """Return cached metric calculators for the requested NCBI genetic code."""

        bundle = self._code_bundles.get(table_id)
        if bundle is None:
            code = GeneticCode.from_ncbi(table_id)
            bundle = (
                code,
                CodonUsageMetrics(code),
                AdaptationMetrics(code),
                PairMetrics(code),
                HostComparator(code),
            )
            self._code_bundles[table_id] = bundle
        return bundle

    def _check_reference_compatibility(self, identifier: str, table_id: int) -> None:
        """Ensure any attached reference or host profiles match the sequence genetic code."""

        for profile in [self.reference, *self.hosts.values()]:
            if profile and profile.genetic_code != table_id:
                raise AnalysisError(
                    f"Sequence {identifier!r} uses genetic code {table_id}, which conflicts with "
                    f"reference {profile.name!r} (genetic code {profile.genetic_code})."
                )

    def _extract_sense_segments(
        self,
        framed: str,
        *,
        code: GeneticCode | None = None,
    ) -> list[list[str]]:
        """Split framed sequence into contiguous unambiguous sense-codon segments."""

        active_code = code or self.code
        all_codons = [framed[index : index + 3] for index in range(0, len(framed) - 2, 3)]
        segments: list[list[str]] = []
        current: list[str] = []
        for codon in all_codons:
            if active_code.translate(codon) in {None, "*"}:
                if current:
                    segments.append(current)
                    current = []
            else:
                current.append(codon)
        if current:
            segments.append(current)
        return segments

    def _empty_result(
        self,
        identifier: str,
        validation: ValidationReport,
        *,
        length_nt: int,
        metadata: dict[str, Any],
        table_id: int | None = None,
    ) -> AnalysisResult:
        """Return a structured invalid result when lenient analysis has zero sense codons."""

        _, usage, _, _, _ = self._bundle_for_code(table_id if table_id is not None else self.code.table_id)
        if validation.is_valid:
            validation.issues.append(
                ValidationIssue("no_sense_codons", "Sequence has no analyzable sense codons.", "error")
            )
        composition_keys = (
            "a",
            "t",
            "g",
            "c",
            "at",
            "gc",
            "at1",
            "at2",
            "at3",
            "gc1",
            "gc2",
            "gc3",
            "gc3s",
            "a3",
            "t3",
            "g3",
            "c3",
        )
        metrics: dict[str, Any] = {
            "length_nt": length_nt,
            "sense_codons": 0,
            "enc": None,
            "enc_novembre": None,
            "enc_sun": None,
            "delta_enc": None,
            "icdi": None,
            "gravy": None,
            "aromaticity": None,
            "codon_pair_bias": None,
            "coding_length_nt": 0,
            **{key: None for key in composition_keys},
            "at_bias": None,
            "gc_bias": None,
        }
        if self.reference:
            metrics.update(
                {
                    "cai": None,
                    "rcdi": None,
                    "fop": None,
                    "cbi": None,
                }
            )
            if self.config.simulate_cai:
                metrics["simulated_cai"] = None
        positional_odds = self.composition.positional_dinucleotide_odds([])
        dinucleotide_odds = positional_odds["overall"]
        metrics["cpg_representation"] = dinucleotide_odds["CG"]
        metrics["upa_representation"] = dinucleotide_odds["TA"]
        return AnalysisResult(
            identifier=identifier,
            validation=validation,
            metrics=metrics,
            codon_counts=usage.counts([]),
            rscu=usage.rscu([]),
            amino_acid_composition=usage.amino_acid_composition([]),
            dinucleotide_frequencies={},
            dinucleotide_odds=dinucleotide_odds,
            dinucleotide_bias=self.composition.classify_dinucleotide_odds(dinucleotide_odds),
            trinucleotide_frequencies={},
            codon_pair_scores={},
            sliding_windows={},
            host_comparisons={},
            metadata=metadata,
            positional_dinucleotide_odds=positional_odds,
        )

    def _build_result(
        self,
        identifier: str,
        validation: ValidationReport,
        segments: list[list[str]],
        *,
        length_nt: int,
        metadata: dict[str, Any],
        include_sliding_windows: bool,
        error_label: str,
        table_id: int | None = None,
    ) -> AnalysisResult:
        """Calculate intrinsic, compositional, pair, and reference metrics from sense segments."""

        resolved_table = table_id if table_id is not None else validation.genetic_code
        self._check_reference_compatibility(identifier, resolved_table)
        code, usage, adaptation, pairs, host_comparator = self._bundle_for_code(resolved_table)

        codons = [codon for segment in segments for codon in segment]
        if not codons:
            if self.config.strict:
                raise AnalysisError(f"{error_label} {identifier!r} has no analyzable sense codons.")
            return self._empty_result(
                identifier,
                validation,
                length_nt=length_nt,
                metadata=metadata,
                table_id=resolved_table,
            )
        segment_sequences = ["".join(segment) for segment in segments]
        coding_sequence = "".join(segment_sequences)
        composition = self.composition.gc_metrics(coding_sequence, genetic_code=code)
        codon_counts = usage.counts(codons)
        rscu = usage.rscu(codons)
        pair_scores = pairs.scores_many(segments)
        enc_value = usage.enc(codons)
        metrics: dict[str, Any] = {
            "length_nt": length_nt,
            "sense_codons": len(codons),
            "enc": enc_value,
            "enc_novembre": usage.enc_novembre(codons),
            "enc_sun": usage.enc_sun(codons),
            "delta_enc": self.evolutionary.delta_enc(enc_value, composition["gc3s"]),
            "icdi": usage.icdi(codons),
            "gravy": usage.gravy(codons),
            "aromaticity": usage.aromaticity(codons),
            "codon_pair_bias": pairs.bias_many(segments, pair_scores),
            "coding_length_nt": len(coding_sequence),
            **composition,
            **self.evolutionary.parity_rule_2(
                composition["a3"], composition["t3"], composition["g3"], composition["c3"]
            ),
        }
        sliding_windows: dict[str, list[dict[str, float]]] = {}
        if self.reference:
            weights = adaptation.weights_from_counts(self.reference.counts)
            optimal = usage.optimal_codons(self.reference.counts)
            reference_total = sum(self.reference.counts.values())
            reference_frequencies = {
                codon: count / reference_total if reference_total else 0.0
                for codon, count in self.reference.counts.items()
            }
            metrics.update(
                {
                    "cai": adaptation.cai(codons, weights),
                    "rcdi": adaptation.rcdi(codons, reference_frequencies),
                    "fop": usage.fop(codons, optimal),
                    "cbi": usage.cbi(codons, optimal),
                }
            )
            if include_sliding_windows:
                sliding_windows["cai"] = adaptation.sliding_cai(
                    codons, weights, window=self.config.sliding_window, step=self.config.sliding_step
                )
            if self.config.simulate_cai:
                metrics["simulated_cai"] = adaptation.simulated_cai(
                    codons, weights, simulations=self.config.simulate_cai, seed=self.config.random_seed
                )
        host_results = host_comparator.compare_many(
            codons, {name: profile.counts for name, profile in self.hosts.items()}
        )
        positional_odds = self.composition.positional_dinucleotide_odds(segment_sequences)
        dinucleotide_odds = positional_odds["overall"]
        metrics["cpg_representation"] = dinucleotide_odds["CG"]
        metrics["upa_representation"] = dinucleotide_odds["TA"]
        return AnalysisResult(
            identifier=identifier,
            validation=validation,
            metrics=metrics,
            codon_counts=codon_counts,
            rscu=rscu,
            amino_acid_composition=usage.amino_acid_composition(codons),
            dinucleotide_frequencies=self.composition.oligonucleotide_frequencies_many(segment_sequences, 2),
            dinucleotide_odds=dinucleotide_odds,
            dinucleotide_bias=self.composition.classify_dinucleotide_odds(dinucleotide_odds),
            trinucleotide_frequencies=self.composition.oligonucleotide_frequencies_many(segment_sequences, 3),
            codon_pair_scores=pair_scores,
            sliding_windows=sliding_windows,
            host_comparisons=host_results,
            metadata=metadata,
            positional_dinucleotide_odds=positional_odds,
        )

    def analyze(self, record: SequenceRecord) -> AnalysisResult:
        """Analyze one sequence and return a structured result."""

        validation = self.validator.validate(record, raise_on_error=self.config.strict)
        active_code, _, _, _, _ = self._bundle_for_code(validation.genetic_code)
        sequence = validation.normalized_sequence
        framed = sequence[self.config.validation.reading_frame :]
        segments = self._extract_sense_segments(framed, code=active_code)
        return self._build_result(
            record.identifier,
            validation,
            segments,
            length_nt=len(sequence),
            metadata=self._metadata(record, sequence, genetic_code=validation.genetic_code),
            include_sliding_windows=True,
            error_label="Sequence",
            table_id=validation.genetic_code,
        )

    def analyze_many(
        self,
        records: list[SequenceRecord],
        *,
        threads: int | None = None,
    ) -> list[AnalysisResult]:
        """Analyze records in deterministic input order with optional parallelism."""

        if not records:
            raise AnalysisError("No sequence records were provided for analysis.")
        identifiers = [record.identifier for record in records]
        duplicates = sorted({identifier for identifier in identifiers if identifiers.count(identifier) > 1})
        if duplicates:
            raise AnalysisError(f"Duplicate identifiers: {', '.join(duplicates)}")
        effective_threads = threads if threads is not None else self.config.threads
        if effective_threads < 1:
            raise ValueError("threads must be a positive integer.")
        if effective_threads > 1 and len(records) >= 4:
            try:
                with ProcessPoolExecutor(
                    max_workers=effective_threads,
                    initializer=_init_analyzer_worker,
                    initargs=(self.config, self.reference, self.hosts),
                ) as executor:
                    return list(executor.map(_analyze_record_worker, records))
            except (PermissionError, OSError, NotImplementedError, pickle.PickleError, EOFError, BrokenExecutor):
                with ThreadPoolExecutor(max_workers=effective_threads) as fallback_executor:
                    return list(fallback_executor.map(self.analyze, records))
        return [self.analyze(record) for record in records]

    def analyze_cds_collection(
        self,
        identifier: str,
        records: list[SequenceRecord],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> AnalysisResult:
        """Analyze pooled coding regions while preserving every CDS boundary.

        Each member is validated and framed independently. Terminal stops are
        excluded from pooled codon and composition metrics, and sequence-word
        plus codon-pair calculations never span adjacent CDSs or skipped gaps.
        """

        if not records:
            raise AnalysisError("CDS aggregation requires at least one sequence record.")
        segments: list[list[str]] = []
        member_checksums: dict[str, str] = {}
        aggregate_issues: list[ValidationIssue] = []
        resolved_codes: set[int] = set()
        total_length_nt = 0
        for record in records:
            report = self.validator.validate(record, raise_on_error=self.config.strict)
            resolved_codes.add(report.genetic_code)
            active_code, _, _, _, _ = self._bundle_for_code(report.genetic_code)
            total_length_nt += len(report.normalized_sequence)
            framed = report.normalized_sequence[self.config.validation.reading_frame :]
            member_segments = self._extract_sense_segments(framed, code=active_code)
            for issue in report.issues:
                aggregate_issues.append(
                    ValidationIssue(
                        issue.code,
                        f"{record.identifier}: {issue.message}",
                        issue.severity,
                        issue.position,
                    )
                )
            if not member_segments:
                if self.config.strict:
                    raise AnalysisError(f"CDS {record.identifier!r} has no analyzable sense codons.")
                if report.is_valid:
                    aggregate_issues.append(
                        ValidationIssue(
                            "no_sense_codons",
                            f"CDS {record.identifier!r} has no analyzable sense codons.",
                            "error",
                        )
                    )
            else:
                segments.extend(member_segments)
            member_checksums[record.identifier] = hashlib.sha256(report.normalized_sequence.encode()).hexdigest()

        if len(resolved_codes) > 1:
            raise AnalysisError(
                f"Cannot aggregate CDS records with conflicting genetic codes in {identifier!r}: "
                f"{sorted(resolved_codes)}."
            )
        pooled_table_id = next(iter(resolved_codes)) if resolved_codes else self.code.table_id
        pooled_coding = "".join("".join(segment) for segment in segments)
        aggregate_record = SequenceRecord(
            identifier=identifier,
            sequence=pooled_coding,
            description=f"Boundary-aware aggregate of {len(records)} CDSs",
            metadata=dict(metadata or {}),
        )
        aggregate_validation = ValidationReport(
            identifier=identifier,
            normalized_sequence=pooled_coding,
            issues=aggregate_issues,
            genetic_code=pooled_table_id,
            reading_frame=self.config.validation.reading_frame,
        )
        combined_metadata = self._metadata(aggregate_record, pooled_coding, genetic_code=pooled_table_id)
        combined_metadata.update(
            {
                "analysis_scope": "genome_wide_cds",
                "cds_count": len(records),
                "member_identifiers": [record.identifier for record in records],
                "member_sha256": member_checksums,
                "boundary_policy": "reading frames reset and terminal stops removed per CDS",
            }
        )
        return self._build_result(
            identifier,
            aggregate_validation,
            segments,
            length_nt=total_length_nt,
            metadata=combined_metadata,
            include_sliding_windows=False,
            error_label="CDS",
            table_id=pooled_table_id,
        )

    def analyze_file(self, source: str | Path, *, fmt: str | None = None) -> list[AnalysisResult]:
        """Parse and analyze every record in a supported input file."""

        return self.analyze_many(SequenceParser().parse(source, fmt=fmt))

    def _metadata(
        self,
        record: SequenceRecord,
        sequence: str,
        *,
        genetic_code: int | None = None,
    ) -> dict[str, Any]:
        """Record analysis provenance required for reproducible reporting."""

        return {
            **record.metadata,
            "description": record.description,
            "software_version": __version__,
            "python_version": platform.python_version(),
            "analysis_date_utc": datetime.now(timezone.utc).isoformat(),
            "input_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
            "genetic_code": genetic_code if genetic_code is not None else self.code.table_id,
            "reading_frame": self.config.validation.reading_frame,
            "random_seed": self.config.random_seed,
            "reference": self.reference.name if self.reference else None,
            "reference_version": self.reference.version if self.reference else None,
        }


def analyzer_from_reference_files(
    reference_path: str | Path | None = None,
    host_paths: list[str | Path] | None = None,
    *,
    config: AnalysisConfig | None = None,
) -> CodonAnalyzer:
    """Build an analyzer by loading reference profiles from disk."""

    manager = ReferenceManager()
    reference = manager.load(reference_path) if reference_path else None
    hosts = {}
    for path in host_paths or []:
        profile = manager.load(path)
        hosts[profile.name] = profile
    effective_config = config or AnalysisConfig()
    profile_codes = {
        profile.genetic_code for profile in [reference, *hosts.values()] if profile is not None
    }
    if len(profile_codes) == 1 and effective_config.validation.respect_record_genetic_code:
        effective_config.validation.genetic_code = next(iter(profile_codes))
    return CodonAnalyzer(effective_config, reference=reference, hosts=hosts)
