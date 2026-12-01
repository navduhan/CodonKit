"""
CodonKit Codon-Pair Metrics

This module calculates observed codon-pair frequencies, expected pair usage
under independent codon sampling, log-odds codon-pair scores, and a sequence
codon-pair bias summary. Ambiguous and stop-containing pairs are excluded.

Classes:
    - PairMetrics: Codon-pair counting and scoring utilities.

:Created: July 20, 2026
:Updated: July 20, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping

from ..genetic_code import GeneticCode


class PairMetrics:
    """Calculate codon-pair frequencies, scores, and compatibility."""

    def __init__(self, genetic_code: GeneticCode | None = None) -> None:
        """Initialize pair filtering for a selected genetic code."""

        self.genetic_code = genetic_code or GeneticCode.from_ncbi(1)

    def _split_segments(self, codon_segments: Iterable[Iterable[str]]) -> list[list[str]]:
        """Split codon iterables into contiguous unambiguous sense-codon runs."""

        runs: list[list[str]] = []
        for codons in codon_segments:
            current: list[str] = []
            for raw_codon in codons:
                normalized = raw_codon.upper().replace("U", "T")
                if self.genetic_code.translate(normalized) in {None, "*"}:
                    if current:
                        runs.append(current)
                        current = []
                else:
                    current.append(normalized)
            if current:
                runs.append(current)
        return runs

    def frequencies(self, codons: Iterable[str]) -> dict[str, float]:
        """Return adjacent sense-codon pair frequencies keyed ``CODON-CODON``."""

        return self.frequencies_many([codons])

    def frequencies_many(self, codon_segments: Iterable[Iterable[str]]) -> dict[str, float]:
        """Return pooled pair frequencies without creating cross-CDS pairs."""

        counts: Counter[str] = Counter()
        for values in self._split_segments(codon_segments):
            counts.update(f"{left}-{right}" for left, right in zip(values, values[1:], strict=False))
        total = sum(counts.values())
        return {pair: count / total for pair, count in sorted(counts.items())} if total else {}

    def scores(self, codons: Iterable[str], *, pseudocount: float = 1e-9) -> dict[str, float]:
        """Return log observed/expected scores for codon pairs in one sequence."""

        return self.scores_many([codons], pseudocount=pseudocount)

    def scores_many(
        self,
        codon_segments: Iterable[Iterable[str]],
        *,
        pseudocount: float = 1e-9,
    ) -> dict[str, float]:
        """Return pooled pair log-odds while respecting CDS boundaries."""

        segments = self._split_segments(codon_segments)
        values = [codon for segment in segments for codon in segment]
        singles = Counter(values)
        pairs = self.frequencies_many(segments)
        total = len(values)
        return (
            {
                pair: math.log(
                    (observed + pseudocount) / ((singles[left] / total) * (singles[right] / total) + pseudocount)
                )
                for pair, observed in pairs.items()
                for left, right in [pair.split("-")]
            }
            if total
            else {}
        )

    def bias(self, codons: Iterable[str], reference_scores: Mapping[str, float] | None = None) -> float:
        """Return mean codon-pair score using sequence or reference pair scores."""

        return self.bias_many([codons], reference_scores)

    def bias_many(
        self,
        codon_segments: Iterable[Iterable[str]],
        reference_scores: Mapping[str, float] | None = None,
    ) -> float:
        """Return mean pair score across CDSs without boundary artifacts."""

        segments = self._split_segments(codon_segments)
        scores = dict(reference_scores) if reference_scores is not None else self.scores_many(segments)
        pairs = [
            f"{left}-{right}"
            for segment in segments
            for left, right in zip(segment, segment[1:], strict=False)
            if f"{left}-{right}" in scores
        ]
        return sum(scores[pair] for pair in pairs) / len(pairs) if pairs else 0.0
