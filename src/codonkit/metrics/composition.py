"""
CodonKit Composition and Oligonucleotide Metrics

This module calculates whole-sequence and codon-position nucleotide metrics,
GC content at synonymous third positions (GC3s), overlapping di-/trinucleotide
frequencies, and observed/expected representation ratios for all 16
dinucleotides. Pooled calculations preserve CDS boundaries.

Classes:
    - CompositionMetrics: Dependency-free nucleotide composition calculations.

:Created: July 20, 2026
:Updated: July 20, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable, Sequence

from ..genetic_code import GeneticCode

DINUCLEOTIDES = tuple(left + right for left in "ACGT" for right in "ACGT")


def _percentile(sorted_values: list[float], quantile: float) -> float:
    """Calculate linear-interpolated quantile on a pre-sorted non-empty list."""

    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = quantile * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi or sorted_values[lo] == sorted_values[hi]:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _paired_dinucleotide_odds(pairs: list[str]) -> dict[str, float | None]:
    """Compute O/E ratios for ordered (left_pos, right_pos) base pairs."""

    if not pairs:
        return {pair: None for pair in DINUCLEOTIDES}
    total = float(len(pairs))
    left_counts = Counter(pair[0] for pair in pairs)
    right_counts = Counter(pair[1] for pair in pairs)
    pair_counts = Counter(pairs)
    result: dict[str, float | None] = {}
    for pair in DINUCLEOTIDES:
        observed = pair_counts[pair] / total
        expected = (left_counts[pair[0]] / total) * (right_counts[pair[1]] / total)
        result[pair] = observed / expected if expected > 0.0 else None
    return result


class CompositionMetrics:
    """Calculate sequence composition and short-word statistics."""

    @staticmethod
    def _clean(sequence: str) -> str:
        """Normalize RNA to DNA and retain unambiguous nucleotides only."""

        return "".join(base for base in sequence.upper().replace("U", "T") if base in "ACGT")

    def gc_metrics(
        self,
        sequence: str,
        *,
        frame: int = 0,
        genetic_code: GeneticCode | None = None,
    ) -> dict[str, float]:
        """Return whole, positional, and synonymous-third composition.

        ``GC3s`` uses third positions of unambiguous sense codons belonging to
        amino acids with more than one synonymous codon. Methionine,
        tryptophan, stops, and ambiguous codons are therefore excluded.
        """

        if frame < 0:
            raise ValueError("frame must be non-negative.")
        raw = "".join(sequence.upper().replace("U", "T").split())
        clean = self._clean(raw)
        framed = raw[frame:]
        positions = ["".join(base for base in framed[index::3] if base in "ACGT") for index in range(3)]
        code = genetic_code or GeneticCode.from_ncbi(1)
        codons = [framed[index : index + 3] for index in range(0, len(framed) - 2, 3)]
        synonymous_thirds = "".join(
            codon[2]
            for codon in codons
            if set(codon) <= set("ACGT")
            and (amino_acid := code.translate(codon)) not in {None, "*"}
            and len(code.synonymous_codons[amino_acid]) > 1
        )

        def fraction(text: str, accepted: set[str]) -> float:
            return sum(base in accepted for base in text) / len(text) if text else 0.0

        third = positions[2]
        return {
            "a": fraction(clean, {"A"}),
            "t": fraction(clean, {"T"}),
            "g": fraction(clean, {"G"}),
            "c": fraction(clean, {"C"}),
            "at": fraction(clean, {"A", "T"}),
            "gc": fraction(clean, {"G", "C"}),
            "at1": fraction(positions[0], {"A", "T"}),
            "at2": fraction(positions[1], {"A", "T"}),
            "at3": fraction(third, {"A", "T"}),
            "gc1": fraction(positions[0], {"G", "C"}),
            "gc2": fraction(positions[1], {"G", "C"}),
            "gc3": fraction(third, {"G", "C"}),
            "gc3s": fraction(synonymous_thirds, {"G", "C"}),
            "a3": fraction(third, {"A"}),
            "t3": fraction(third, {"T"}),
            "g3": fraction(third, {"G"}),
            "c3": fraction(third, {"C"}),
        }

    def oligonucleotide_frequencies(self, sequence: str, size: int) -> dict[str, float]:
        """Return overlapping frequencies for observed words of requested size."""

        return self.oligonucleotide_frequencies_many([sequence], size)

    def oligonucleotide_frequencies_many(self, sequences: Iterable[str], size: int) -> dict[str, float]:
        """Return pooled word frequencies without crossing sequence boundaries."""

        if size < 1:
            raise ValueError("Oligonucleotide size must be positive.")
        counts: Counter[str] = Counter()
        for sequence in sequences:
            clean = self._clean(sequence)
            counts.update(clean[index : index + size] for index in range(max(0, len(clean) - size + 1)))
        total = sum(counts.values())
        return {word: count / total for word, count in sorted(counts.items())} if total else {}

    def representation(self, sequence: str, dinucleotide: str) -> float:
        """Calculate a dinucleotide observed/expected representation ratio."""

        clean = self._clean(sequence)
        pair = dinucleotide.upper().replace("U", "T")
        if len(pair) != 2 or set(pair) - set("ACGT"):
            raise ValueError("dinucleotide must contain exactly two A/C/G/T bases.")
        if len(clean) < 2:
            return 0.0
        observed = sum(clean[index : index + 2] == pair for index in range(len(clean) - 1)) / (len(clean) - 1)
        first = clean.count(pair[0]) / len(clean)
        second = clean.count(pair[1]) / len(clean)
        return observed / (first * second) if first and second else 0.0

    def dinucleotide_odds(self, sequence: str) -> dict[str, float | None]:
        """Return observed/expected ratios for all 16 DNA dinucleotides."""

        clean = self._clean(sequence)
        return self.dinucleotide_odds_many([clean])

    def dinucleotide_odds_many(self, sequences: Iterable[str]) -> dict[str, float | None]:
        """Return boundary-safe pooled O/E ratios across multiple CDSs.

        Adjacent bases from different CDSs are never counted as a biological
        dinucleotide. Mononucleotide and within-CDS pair counts are pooled
        before observed and expected frequencies are calculated.
        """

        mono_counts: Counter[str] = Counter()
        pair_counts: Counter[str] = Counter()
        nucleotide_total = 0
        pair_total = 0
        for sequence in sequences:
            clean = self._clean(sequence)
            mono_counts.update(clean)
            pairs = [clean[index : index + 2] for index in range(max(0, len(clean) - 1))]
            pair_counts.update(pairs)
            nucleotide_total += len(clean)
            pair_total += len(pairs)
        if nucleotide_total == 0 or pair_total == 0:
            return {pair: None for pair in DINUCLEOTIDES}
        result: dict[str, float | None] = {}
        for pair in DINUCLEOTIDES:
            observed = pair_counts[pair] / pair_total
            expected = (mono_counts[pair[0]] / nucleotide_total) * (mono_counts[pair[1]] / nucleotide_total)
            result[pair] = observed / expected if expected else None
        return result

    def positional_dinucleotide_odds(
        self,
        sequences: str | Iterable[str],
    ) -> dict[str, dict[str, float | None]]:
        """Return overall and codon-position-specific (1-2, 2-3, 3-1) dinucleotide O/E."""

        segment_list = [sequences] if isinstance(sequences, str) else list(sequences)
        overall = self.dinucleotide_odds_many(segment_list)
        pos12_pairs: list[str] = []
        pos23_pairs: list[str] = []
        pos31_pairs: list[str] = []
        valid_bases = set("ACGT")
        for raw_seg in segment_list:
            seg = "".join(raw_seg.upper().replace("U", "T").split())
            triplets = [seg[idx : idx + 3] for idx in range(0, len(seg) - 2, 3)]
            is_clean = [set(triplet) <= valid_bases for triplet in triplets]
            for idx, triplet in enumerate(triplets):
                if not is_clean[idx]:
                    continue
                pos12_pairs.append(triplet[0:2])
                pos23_pairs.append(triplet[1:3])
                if idx + 1 < len(triplets) and is_clean[idx + 1]:
                    pos31_pairs.append(triplet[2] + triplets[idx + 1][0])
        return {
            "overall": overall,
            "pos12": _paired_dinucleotide_odds(pos12_pairs),
            "pos23": _paired_dinucleotide_odds(pos23_pairs),
            "pos31": _paired_dinucleotide_odds(pos31_pairs),
        }

    def synonymous_dinucleotide_null(
        self,
        codons: Sequence[str],
        *,
        permutations: int = 200,
        seed: int = 1,
        preserve_rscu: bool = False,
        genetic_code: GeneticCode | None = None,
    ) -> dict[str, dict[str, float | None]]:
        """Test dinucleotide O/E against AA-preserving synonymous permutation nulls."""

        if permutations < 1:
            raise ValueError("permutations must be at least 1.")
        code = genetic_code or GeneticCode.from_ncbi(1)
        sense_codons = [
            normalized
            for raw in codons
            if code.translate(normalized := raw.upper().replace("U", "T")) not in {None, "*"}
        ]
        if len(sense_codons) < 2:
            return {}

        observed = self.dinucleotide_odds("".join(sense_codons))
        amino_acids = [code.forward_table[codon] for codon in sense_codons]
        rng = random.Random(seed)

        positions_by_aa: dict[str, list[int]] = {}
        codons_by_aa: dict[str, list[str]] = {}
        if preserve_rscu:
            for idx, (codon, aa) in enumerate(zip(sense_codons, amino_acids, strict=True)):
                positions_by_aa.setdefault(aa, []).append(idx)
                codons_by_aa.setdefault(aa, []).append(codon)

        perm_results: list[dict[str, float | None]] = []
        for _ in range(permutations):
            if preserve_rscu:
                permuted = list(sense_codons)
                for aa in sorted(positions_by_aa):
                    pool = list(codons_by_aa[aa])
                    if len(pool) > 1:
                        rng.shuffle(pool)
                        for pos, chosen in zip(positions_by_aa[aa], pool, strict=True):
                            permuted[pos] = chosen
            else:
                permuted = [rng.choice(code.synonymous_codons[aa]) for aa in amino_acids]
            perm_results.append(self.dinucleotide_odds("".join(permuted)))

        summary: dict[str, dict[str, float | None]] = {}
        for pair in DINUCLEOTIDES:
            obs = observed[pair]
            null_vals = [val for res in perm_results if (val := res[pair]) is not None]
            if not null_vals:
                summary[pair] = {
                    "observed": obs,
                    "null_mean": None,
                    "null_sd": None,
                    "ci_low": None,
                    "ci_high": None,
                    "z_score": None,
                    "p_value": None,
                }
                continue
            m = len(null_vals)
            null_mean = sum(null_vals) / m
            null_sd = (
                math.sqrt(sum((val - null_mean) ** 2 for val in null_vals) / (m - 1))
                if m > 1
                else 0.0
            )
            ordered = sorted(null_vals)
            ci_low = _percentile(ordered, 0.025)
            ci_high = _percentile(ordered, 0.975)
            if obs is None:
                z_score: float | None = None
                p_value: float | None = None
            else:
                z_score = (obs - null_mean) / null_sd if null_sd > 0.0 else 0.0
                extreme = sum(abs(val - null_mean) >= abs(obs - null_mean) for val in null_vals)
                p_value = (extreme + 1) / (m + 1)
            summary[pair] = {
                "observed": obs,
                "null_mean": null_mean,
                "null_sd": null_sd,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "z_score": z_score,
                "p_value": p_value,
            }
        return summary

    @staticmethod
    def classify_dinucleotide_odds(
        odds: dict[str, float | None],
        *,
        overrepresented: float = 1.25,
        underrepresented: float = 0.78,
    ) -> dict[str, str]:
        """Classify O/E ratios using configurable literature thresholds."""

        if underrepresented >= overrepresented:
            raise ValueError("underrepresented threshold must be below overrepresented threshold.")
        return {
            pair: (
                "undefined"
                if value is None
                else "overrepresented"
                if value > overrepresented
                else "underrepresented"
                if value < underrepresented
                else "neutral"
            )
            for pair, value in odds.items()
        }
