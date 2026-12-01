"""
CodonKit Codon-Usage Metrics

This module calculates codon counts, RSCU, ENC, FOP, CBI, intrinsic codon
deviation, amino-acid composition, and reference frequencies. Implementations
operate on codon iterables and explicitly exclude termination and ambiguous
codons unless a metric documents otherwise.

Classes:
    - CodonUsageMetrics: Genetic-code-aware codon-bias statistics.

:Created: July 20, 2026
:Updated: July 20, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

from ..exceptions import AnalysisError
from ..genetic_code import GeneticCode

KYTE_DOOLITTLE_HYDROPATHY: dict[str, float] = {
    "I": 4.5,
    "V": 4.2,
    "L": 3.8,
    "F": 2.8,
    "C": 2.5,
    "M": 1.9,
    "A": 1.8,
    "G": -0.4,
    "T": -0.7,
    "S": -0.8,
    "W": -0.9,
    "Y": -1.3,
    "P": -1.6,
    "H": -3.2,
    "E": -3.5,
    "Q": -3.5,
    "D": -3.5,
    "N": -3.5,
    "K": -3.9,
    "R": -4.5,
}
AROMATIC_AMINO_ACIDS = frozenset({"F", "Y", "W"})


class CodonUsageMetrics:
    """Calculate intrinsic and reference-aware codon-usage statistics."""

    def __init__(self, genetic_code: GeneticCode | None = None) -> None:
        """Initialize calculations for a selected genetic code."""

        self.genetic_code = genetic_code or GeneticCode.from_ncbi(1)

    def counts(self, codons: Iterable[str], *, include_stops: bool = False) -> dict[str, int]:
        """Count unambiguous recognized codons and return a 64-codon map."""

        observed = Counter(codon.upper().replace("U", "T") for codon in codons)
        return {
            codon: observed.get(codon, 0)
            for codon, amino_acid in sorted(self.genetic_code.forward_table.items())
            if include_stops or amino_acid != "*"
        }

    def frequencies(self, codons: Iterable[str]) -> dict[str, float]:
        """Return global sense-codon relative frequencies summing to one."""

        counts = self.counts(codons)
        total = sum(counts.values())
        return {codon: count / total if total else 0.0 for codon, count in counts.items()}

    def rscu(self, codons: Iterable[str]) -> dict[str, float]:
        """Calculate Relative Synonymous Codon Usage for every sense codon."""

        return self.rscu_from_counts(self.counts(codons))

    def rscu_from_counts(self, counts: Mapping[str, int | float]) -> dict[str, float]:
        """Calculate RSCU directly from an existing codon-count mapping."""

        result: dict[str, float] = {}
        for amino_acid, family in self.genetic_code.synonymous_codons.items():
            if amino_acid == "*":
                continue
            total = sum(float(counts.get(codon, 0.0)) for codon in family)
            result.update(
                {codon: (float(counts.get(codon, 0.0)) * len(family) / total if total else 0.0) for codon in family}
            )
        return dict(sorted(result.items()))

    def amino_acid_composition(self, codons: Iterable[str]) -> dict[str, float]:
        """Return fractional one-letter amino-acid composition."""

        amino_acids = [self.genetic_code.translate(codon) for codon in codons]
        counts = Counter(aa for aa in amino_acids if aa and aa != "*")
        total = sum(counts.values())
        return {
            aa: counts.get(aa, 0) / total if total else 0.0
            for aa in sorted(self.genetic_code.synonymous_codons)
            if aa != "*"
        }

    def enc(self, codons: Iterable[str]) -> float:
        """Estimate effective number of codons using homozygosity by family.

        The estimator generalizes Wright's family-degeneracy formulation across
        any NCBI genetic code with an unbiased within-family homozygosity
        correction. Missing degeneracy classes contribute their neutral
        expectation, keeping ENC bounded between the number of sense amino-acid
        families and the number of sense codons (20 to 61 for standard code 1).
        """

        counts = self.counts(codons)
        if sum(counts.values()) == 0:
            raise AnalysisError("ENC calculation requires at least one unambiguous sense codon.")
        sense_families = [
            family for amino_acid, family in self.genetic_code.synonymous_codons.items() if amino_acid != "*"
        ]
        if not sense_families:
            return 0.0
        family_counts = Counter(len(family) for family in sense_families)
        family_f: dict[int, list[float]] = {size: [] for size in sorted(family_counts) if size > 1}
        for family in sense_families:
            size = len(family)
            if size == 1:
                continue
            values = [counts[codon] for codon in family]
            n = sum(values)
            if n > 1:
                f_value = (sum(value * value for value in values) - n) / (n * (n - 1))
                family_f[size].append(max(f_value, 1 / size))
        means = {size: (sum(values) / len(values) if values else 1 / size) for size, values in family_f.items()}
        value = float(family_counts.get(1, 0))
        for size in sorted(means):
            value += family_counts[size] / means[size]
        min_enc = float(len(sense_families))
        max_enc = float(sum(len(family) for family in sense_families))
        return min(max_enc, max(min_enc, value))

    def enc_novembre(
        self,
        codons: Iterable[str],
        background_freqs: Mapping[str, float] | None = None,
    ) -> float:
        """Estimate Novembre (2002) background-composition-corrected ENC (Nc')."""

        sense_codons = [
            normalized
            for codon in codons
            if self.genetic_code.translate(normalized := codon.upper().replace("U", "T")) not in {None, "*"}
        ]
        if not sense_codons:
            raise AnalysisError("Novembre ENC calculation requires at least one unambiguous sense codon.")
        sense_families = [
            family for amino_acid, family in self.genetic_code.synonymous_codons.items() if amino_acid != "*"
        ]
        if not sense_families:
            return 0.0

        if background_freqs is None:
            joined = "".join(sense_codons)
            if joined:
                total_nt = float(len(joined))
                probs = {base: joined.count(base) / total_nt for base in "ACGT"}
            else:
                probs = {base: 0.25 for base in "ACGT"}
        else:
            raw_bg = {base: 0.0 for base in "ACGT"}
            for key, raw_val in background_freqs.items():
                norm_key = key.strip().upper().replace("U", "T")
                val = float(raw_val)
                if norm_key not in raw_bg or val < 0.0:
                    raise ValueError(f"Invalid background nucleotide frequency: {key!r}={raw_val!r}")
                raw_bg[norm_key] += val
            bg_total = sum(raw_bg.values())
            if bg_total <= 0.0:
                raise ValueError("Background nucleotide frequencies must sum to a positive value.")
            probs = {base: raw_bg[base] / bg_total for base in "ACGT"}

        prob_sum = sum(probs.values())
        probs = {base: probs[base] / prob_sum for base in "ACGT"} if prob_sum > 0.0 else {base: 0.25 for base in "ACGT"}

        observed = Counter(sense_codons)
        family_counts = Counter(len(family) for family in sense_families)
        family_f: dict[int, list[float]] = {size: [] for size in sorted(family_counts) if size > 1}
        for family in sense_families:
            k = len(family)
            if k <= 1:
                continue
            n_vals = [observed.get(codon, 0) for codon in family]
            n = sum(n_vals)
            if n <= 1:
                continue
            u_vals = [probs[codon[0]] * probs[codon[1]] * probs[codon[2]] for codon in family]
            u_sum = sum(u_vals)
            raw_expected = [u_val / u_sum for u_val in u_vals] if u_sum > 0.0 else [1.0 / k] * k
            floored = [max(val, 1e-9) for val in raw_expected]
            floored_sum = sum(floored)
            expected = [val / floored_sum for val in floored]
            chi_sq = sum(((n_c - n * e_c) ** 2) / (n * e_c) for n_c, e_c in zip(n_vals, expected, strict=True))
            f_prime = (chi_sq + n - k) / (k * (n - 1))
            family_f[k].append(max(f_prime, 1.0 / k))

        means = {size: (sum(values) / len(values) if values else 1.0 / size) for size, values in family_f.items()}
        value = float(family_counts.get(1, 0))
        for size in sorted(means):
            value += family_counts[size] / means[size]
        min_enc = float(len(sense_families))
        max_enc = float(sum(len(family) for family in sense_families))
        return min(max_enc, max(min_enc, value))

    def enc_sun(self, codons: Iterable[str], *, subfamily_split: bool = True) -> float:
        """Estimate Sun, Yang & Xia (2013) pseudocount-weighted ENC.

        When ``subfamily_split=True`` (default, matching Sun et al. 2013 and
        ``cubar::get_enc(level='subfam')``), compound six-fold families are
        partitioned by their first two nucleotides into two-fold and four-fold
        subfamilies, unit pseudocounts stabilize ``F_CF``, and within-class
        averages are weighted by observed subfamily codon counts ``n_CF``.
        """

        counts = self.counts(codons)
        if sum(counts.values()) == 0:
            raise AnalysisError("Sun ENC calculation requires at least one unambiguous sense codon.")
        families = (
            list(self.genetic_code.synonymous_subfamilies.values())
            if subfamily_split
            else [family for amino_acid, family in self.genetic_code.synonymous_codons.items() if amino_acid != "*"]
        )
        if not families:
            return 0.0
        family_counts = Counter(len(family) for family in families)
        weighted_num: dict[int, float] = {size: 0.0 for size in sorted(family_counts) if size > 1}
        weighted_den: dict[int, float] = {size: 0.0 for size in sorted(family_counts) if size > 1}
        for family in families:
            k = len(family)
            if k <= 1:
                continue
            n = float(sum(counts[codon] for codon in family))
            n_prime = n + float(k)
            f_cf = sum(((counts[codon] + 1.0) / n_prime) ** 2 for codon in family)
            weighted_num[k] += n * f_cf
            weighted_den[k] += n

        value = float(family_counts.get(1, 0))
        for size in sorted(weighted_num):
            if weighted_den[size] > 0.0:
                f_bar = weighted_num[size] / weighted_den[size]
                value += family_counts[size] / max(f_bar, 1.0 / size)
            else:
                value += float(family_counts[size] * size)
        min_enc = float(len(families))
        max_enc = float(sum(len(family) for family in families))
        return min(max_enc, max(min_enc, value))

    def gravy(self, codons: Iterable[str]) -> float:
        """Return mean Kyte & Doolittle (1982) hydropathy over sense codons."""

        scores = [
            KYTE_DOOLITTLE_HYDROPATHY[aa]
            for codon in codons
            if (aa := self.genetic_code.translate(codon)) is not None
            and aa != "*"
            and aa in KYTE_DOOLITTLE_HYDROPATHY
        ]
        return sum(scores) / len(scores) if scores else 0.0

    def aromaticity(self, codons: Iterable[str]) -> float:
        """Return fraction of translated sense amino acids in {F, Y, W}."""

        sense_aas = [
            aa
            for codon in codons
            if (aa := self.genetic_code.translate(codon)) is not None and aa != "*"
        ]
        return sum(aa in AROMATIC_AMINO_ACIDS for aa in sense_aas) / len(sense_aas) if sense_aas else 0.0

    def optimal_codons(self, reference_counts: Mapping[str, int | float]) -> set[str]:
        """Select the most frequent codon(s) in each synonymous family."""

        normalized_counts = {codon.upper().replace("U", "T"): float(value) for codon, value in reference_counts.items()}
        optimal: set[str] = set()
        for amino_acid, family in self.genetic_code.synonymous_codons.items():
            if amino_acid == "*" or len(family) == 1:
                continue
            maximum = max(normalized_counts.get(codon, 0.0) for codon in family)
            optimal.update(codon for codon in family if normalized_counts.get(codon, 0.0) == maximum)
        return optimal

    def fop(self, codons: Iterable[str], optimal_codons: set[str]) -> float:
        """Calculate frequency of optimal codons among synonymous sense codons."""

        normalized_optimal = {codon.upper().replace("U", "T") for codon in optimal_codons}
        eligible = [
            normalized
            for codon in codons
            if len(
                self.genetic_code.synonymous_codons.get(
                    self.genetic_code.translate(normalized := codon.upper().replace("U", "T")) or "",
                    (),
                )
            )
            > 1
        ]
        return sum(codon in normalized_optimal for codon in eligible) / len(eligible) if eligible else 0.0

    def cbi(self, codons: Iterable[str], optimal_codons: set[str]) -> float:
        """Calculate Codon Bias Index relative to a selected optimal-codon set."""

        codon_list = list(codons)
        counts = self.counts(codon_list)
        observed = sum(counts.get(codon, 0) for codon in optimal_codons)
        expected = 0.0
        maximum = 0
        for amino_acid, family in self.genetic_code.synonymous_codons.items():
            if amino_acid == "*" or len(family) == 1:
                continue
            family_total = sum(counts[codon] for codon in family)
            family_optimal = len(set(family) & optimal_codons)
            expected += family_total * family_optimal / len(family)
            maximum += family_total
        denominator = maximum - expected
        return (observed - expected) / denominator if denominator else 0.0

    def icdi(self, codons: Iterable[str]) -> float:
        """Calculate intrinsic codon deviation from equal synonymous usage."""

        counts = self.counts(codons)
        deviations: list[float] = []
        for amino_acid, family in self.genetic_code.synonymous_codons.items():
            if amino_acid == "*" or len(family) == 1:
                continue
            total = sum(counts[codon] for codon in family)
            if total:
                equal = 1 / len(family)
                deviations.append(sum(abs(counts[codon] / total - equal) for codon in family) / (2 * (1 - equal)))
        return sum(deviations) / len(deviations) if deviations else 0.0
