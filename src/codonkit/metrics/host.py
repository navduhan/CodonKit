"""
CodonKit Multi-Host Comparison Metrics

This module compares sequence codon usage with one or more host reference
profiles using RSCU similarity, cosine similarity, Euclidean distance,
Jensen-Shannon divergence, rank/linear correlation, dinucleotide compatibility,
RCDI, CAI, and a transparent bounded composite score.

Classes:
    - HostComparator: Compare query codons with named reference profiles.

:Created: July 20, 2026
:Updated: July 20, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from ..genetic_code import GeneticCode
from .adaptation import AdaptationMetrics
from .usage import CodonUsageMetrics


def _pearson(left: Sequence[float], right: Sequence[float]) -> float:
    """Calculate Pearson correlation without requiring SciPy."""

    if len(left) != len(right) or not left:
        return 0.0
    left_mean, right_mean = sum(left) / len(left), sum(right) / len(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right, strict=True))
    denominator = math.sqrt(sum((a - left_mean) ** 2 for a in left) * sum((b - right_mean) ** 2 for b in right))
    return numerator / denominator if denominator else 0.0


def _ranks(values: Sequence[float]) -> list[float]:
    """Assign average ranks, including tied values."""

    ordered = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        rank = (start + end - 1) / 2 + 1
        for index in ordered[start:end]:
            ranks[index] = rank
        start = end
    return ranks


class HostComparator:
    """Compare sequence usage against codon-count or frequency references."""

    def __init__(self, genetic_code: GeneticCode | None = None) -> None:
        """Initialize shared codon-usage and adaptation calculators."""

        self.genetic_code = genetic_code or GeneticCode.from_ncbi(1)
        self.usage = CodonUsageMetrics(self.genetic_code)
        self.adaptation = AdaptationMetrics(self.genetic_code)

    def compare(self, codons: list[str], reference: Mapping[str, float]) -> dict[str, float]:
        """Calculate a structured host-comparison result for one reference."""

        keys = sorted(codon for codon, aa in self.genetic_code.forward_table.items() if aa != "*")
        query_frequency = self.usage.frequencies(codons)
        reference_total = sum(max(0.0, float(reference.get(key, 0.0))) for key in keys)
        ref_frequency = {
            key: max(0.0, float(reference.get(key, 0.0))) / reference_total if reference_total else 0.0 for key in keys
        }
        query = [query_frequency.get(key, 0.0) for key in keys]
        target = [ref_frequency[key] for key in keys]
        dot = sum(a * b for a, b in zip(query, target, strict=True))
        norm = math.sqrt(sum(a * a for a in query) * sum(b * b for b in target))
        cosine = dot / norm if norm else 0.0
        euclidean = math.sqrt(sum((a - b) ** 2 for a, b in zip(query, target, strict=True)))
        midpoint = [(a + b) / 2 for a, b in zip(query, target, strict=True)]

        def kl(values: Sequence[float], mean: Sequence[float]) -> float:
            return sum(
                value * math.log(value / average, 2)
                for value, average in zip(values, mean, strict=True)
                if value > 0 and average > 0
            )

        jsd = (kl(query, midpoint) + kl(target, midpoint)) / 2
        weights = self.adaptation.weights_from_counts(reference)
        query_rscu = self.usage.rscu(codons)
        reference_rscu = self.usage.rscu_from_counts(reference)
        rscu_distance = math.sqrt(sum((query_rscu.get(key, 0.0) - reference_rscu.get(key, 0.0)) ** 2 for key in keys))
        sid_similarity, sid_distance = self.sid(query_rscu, reference_rscu)
        pearson = _pearson(query, target)
        spearman = _pearson(_ranks(query), _ranks(target))
        cai = self.adaptation.cai(codons, weights)
        rcdi = self.adaptation.rcdi(codons, ref_frequency)
        composite = max(0.0, min(1.0, (cai + cosine + (pearson + 1) / 2 + (1 - min(1.0, jsd))) / 4))
        return {
            "cai": cai,
            "rcdi": rcdi,
            "rscu_distance": rscu_distance,
            "sid_similarity": sid_similarity,
            "sid_distance": sid_distance,
            "cosine_similarity": cosine,
            "euclidean_distance": euclidean,
            "jensen_shannon_divergence": jsd,
            "pearson_correlation": pearson,
            "spearman_correlation": spearman,
            "composite_adaptation_score": composite,
        }

    def sid(
        self,
        query_rscu: Mapping[str, float],
        reference_rscu: Mapping[str, float],
    ) -> tuple[float, float]:
        """Calculate the exact 59-codon RSCU similarity and distance.

        The calculation excludes stop codons and the single-codon methionine
        and tryptophan families. It returns cosine similarity ``R`` followed
        by the published distance ``D(A,B) = (1 - R) / 2``.
        """

        codons = sorted(
            codon
            for amino_acid, family in self.genetic_code.synonymous_codons.items()
            if amino_acid != "*" and len(family) > 1
            for codon in family
        )
        query = [float(query_rscu.get(codon, 0.0)) for codon in codons]
        target = [float(reference_rscu.get(codon, 0.0)) for codon in codons]
        numerator = sum(left * right for left, right in zip(query, target, strict=True))
        denominator = math.sqrt(sum(value * value for value in query) * sum(value * value for value in target))
        similarity = numerator / denominator if denominator else 0.0
        return similarity, (1 - similarity) / 2

    def compare_many(
        self, codons: list[str], references: Mapping[str, Mapping[str, float]]
    ) -> dict[str, dict[str, float]]:
        """Compare one query sequence with every named host profile."""

        return {name: self.compare(codons, reference) for name, reference in references.items()}
