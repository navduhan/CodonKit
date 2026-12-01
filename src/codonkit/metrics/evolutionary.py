"""
CodonKit Evolutionary Codon-Usage Diagnostics

This module supplies data for ENC-GC3, neutrality, and Parity Rule 2 analyses.
The methods return numeric summaries suitable for plotting and group analysis
without coupling the scientific calculations to a plotting backend.

Classes:
    - EvolutionaryMetrics: Mutation/selection-oriented codon diagnostics.

:Created: July 20, 2026
:Updated: July 20, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

from ..genetic_code import GeneticCode
from ..models import SequenceRecord


def _jukes_cantor(p: float) -> float:
    """Apply Jukes-Cantor multiple-hit correction to substitution proportion."""

    if p <= 0.0:
        return 0.0
    if p >= 0.75:
        return float("nan")
    corrected = -0.75 * math.log(1.0 - 4.0 * p / 3.0)
    return 0.0 if corrected == 0.0 else corrected


def _codon_site_counts(
    code: GeneticCode,
    *,
    stop_in_sites: bool = True,
) -> tuple[dict[str, float], dict[str, float]]:
    """Precompute single-step synonymous and nonsynonymous sites per sense codon.

    When ``stop_in_sites=True`` (the classical Nei & Gojobori 1986 Table 1 and
    Biopython NG86 convention), each codon position has 3 single-nucleotide
    substitutions in the denominator (``syn / 3.0``). When ``stop_in_sites=False``,
    stop-producing neighbors are excluded from the site denominator
    (``syn / nonstop``).
    """

    s_map: dict[str, float] = {}
    n_map: dict[str, float] = {}
    for codon, aa in code.forward_table.items():
        if aa == "*":
            continue
        syn_sites = 0.0
        for pos in range(3):
            nonstop = 0
            syn = 0
            for base in "ACGT":
                if base == codon[pos]:
                    continue
                neighbor = f"{codon[:pos]}{base}{codon[pos + 1 :]}"
                neighbor_aa = code.forward_table[neighbor]
                if neighbor_aa == "*":
                    continue
                nonstop += 1
                if neighbor_aa == aa:
                    syn += 1
            if stop_in_sites:
                syn_sites += syn / 3.0
            elif nonstop > 0:
                syn_sites += syn / nonstop
        s_map[codon] = syn_sites
        n_map[codon] = 3.0 - syn_sites
    return s_map, n_map


def _pathway_differences(c1: str, c2: str, code: GeneticCode) -> tuple[float, float]:
    """Count average synonymous and nonsynonymous steps across minimal pathways."""

    diff_positions = [pos for pos in range(3) if c1[pos] != c2[pos]]
    k = len(diff_positions)
    if k == 0:
        return 0.0, 0.0
    if k == 1:
        return (1.0, 0.0) if code.forward_table[c1] == code.forward_table[c2] else (0.0, 1.0)

    valid_paths: list[tuple[int, int]] = []
    all_paths: list[tuple[int, int]] = []
    for perm in itertools.permutations(diff_positions):
        curr = c1
        syn_steps = 0
        nonsyn_steps = 0
        hit_stop = False
        for step_idx, pos in enumerate(perm):
            nxt = f"{curr[:pos]}{c2[pos]}{curr[pos + 1 :]}"
            nxt_aa = code.forward_table[nxt]
            if step_idx < k - 1 and nxt_aa == "*":
                hit_stop = True
            if code.forward_table[curr] == nxt_aa:
                syn_steps += 1
            else:
                nonsyn_steps += 1
            curr = nxt
        all_paths.append((syn_steps, nonsyn_steps))
        if not hit_stop:
            valid_paths.append((syn_steps, nonsyn_steps))

    chosen = valid_paths if valid_paths else all_paths
    denom = float(len(chosen))
    return (
        sum(item[0] for item in chosen) / denom,
        sum(item[1] for item in chosen) / denom,
    )


class EvolutionaryMetrics:
    """Calculate expected ENC and compositional evolutionary summaries."""

    @staticmethod
    def expected_enc(gc3: float) -> float:
        """Return Wright's mutation-only expected ENC for a GC3 fraction."""

        gc3 = max(0.0, min(1.0, gc3))
        denominator = gc3**2 + (1 - gc3) ** 2
        return 2 + gc3 + 29 / denominator

    @staticmethod
    def delta_enc(enc_observed: float, gc3s: float) -> float:
        """Return relative ENC deviation below Wright's expected curve."""

        expected = EvolutionaryMetrics.expected_enc(gc3s)
        return (expected - enc_observed) / expected

    @staticmethod
    def neutrality(gc1: Sequence[float], gc2: Sequence[float], gc3: Sequence[float]) -> dict[str, float]:
        """Fit GC12 against GC3 and report slope, intercept, and R-squared."""

        if not (len(gc1) == len(gc2) == len(gc3)) or not gc3:
            raise ValueError("GC1, GC2, and GC3 must have equal non-zero lengths.")
        y = [(a + b) / 2 for a, b in zip(gc1, gc2, strict=True)]
        x_mean, y_mean = sum(gc3) / len(gc3), sum(y) / len(y)
        denominator = sum((value - x_mean) ** 2 for value in gc3)
        slope = (
            sum((x - x_mean) * (target - y_mean) for x, target in zip(gc3, y, strict=True)) / denominator
            if denominator
            else 0.0
        )
        intercept = y_mean - slope * x_mean
        fitted = [intercept + slope * x for x in gc3]
        total = sum((target - y_mean) ** 2 for target in y)
        residual = sum((target - estimate) ** 2 for target, estimate in zip(y, fitted, strict=True))
        return {"slope": slope, "intercept": intercept, "r_squared": 1 - residual / total if total else 0.0}

    @staticmethod
    def parity_rule_2(a3: float, t3: float, g3: float, c3: float) -> dict[str, float]:
        """Return PR2 coordinates A3/(A3+T3) and G3/(G3+C3)."""

        return {
            "at_bias": a3 / (a3 + t3) if a3 + t3 else 0.5,
            "gc_bias": g3 / (g3 + c3) if g3 + c3 else 0.5,
        }

    @staticmethod
    def dnds_nei_gojobori(
        seq1: str,
        seq2: str,
        *,
        genetic_code: GeneticCode | None = None,
        stop_in_sites: bool = True,
    ) -> dict[str, float]:
        """Estimate pairwise dN/dS via Nei & Gojobori (1986) with Jukes-Cantor."""

        s1 = "".join(seq1.upper().replace("U", "T").split())
        s2 = "".join(seq2.upper().replace("U", "T").split())
        if len(s1) != len(s2) or len(s1) == 0 or len(s1) % 3 != 0:
            raise ValueError("Aligned sequences must have equal positive lengths divisible by three.")

        code = genetic_code or GeneticCode.from_ncbi(1)
        s_map, n_map = _codon_site_counts(code, stop_in_sites=stop_in_sites)
        compared = 0
        s_sites = 0.0
        n_sites = 0.0
        s_diffs = 0.0
        n_diffs = 0.0
        pair_cache: dict[tuple[str, str], tuple[float, float]] = {}

        for idx in range(0, len(s1), 3):
            c1 = s1[idx : idx + 3]
            c2 = s2[idx : idx + 3]
            if "-" in c1 or "-" in c2:
                continue
            if code.translate(c1) in {None, "*"} or code.translate(c2) in {None, "*"}:
                continue
            compared += 1
            s_sites += 0.5 * (s_map[c1] + s_map[c2])
            n_sites += 0.5 * (n_map[c1] + n_map[c2])
            if c1 != c2:
                key = (c1, c2)
                if key not in pair_cache:
                    pair_cache[key] = _pathway_differences(c1, c2, code)
                syn_step, nonsyn_step = pair_cache[key]
                s_diffs += syn_step
                n_diffs += nonsyn_step

        if compared == 0:
            raise ValueError("Aligned sequences contain no comparable sense codon pairs.")

        ps = s_diffs / s_sites if s_sites > 0.0 else 0.0
        pn = n_diffs / n_sites if n_sites > 0.0 else 0.0
        ds = _jukes_cantor(ps)
        dn = _jukes_cantor(pn)
        if ds > 0.0 and math.isfinite(dn) and math.isfinite(ds):
            omega = dn / ds
        elif dn == 0.0 and ds == 0.0:
            omega = 0.0
        else:
            omega = float("nan")

        return {
            "codons_compared": float(compared),
            "s_sites": s_sites,
            "n_sites": n_sites,
            "s_diffs": s_diffs,
            "n_diffs": n_diffs,
            "ps": ps,
            "pn": pn,
            "ds": ds,
            "dn": dn,
            "omega": omega,
        }

    @staticmethod
    def sliding_dnds(
        seq1: str,
        seq2: str,
        *,
        window: int = 50,
        step: int = 10,
        genetic_code: GeneticCode | None = None,
        stop_in_sites: bool = True,
    ) -> list[dict[str, float]]:
        """Calculate Nei-Gojobori dN/dS over sliding aligned-codon windows."""

        if window < 1 or step < 1:
            raise ValueError("window and step must be positive integers.")
        s1 = "".join(seq1.upper().replace("U", "T").split())
        s2 = "".join(seq2.upper().replace("U", "T").split())
        if len(s1) != len(s2) or len(s1) == 0 or len(s1) % 3 != 0:
            raise ValueError("Aligned sequences must have equal positive lengths divisible by three.")

        total_codons = len(s1) // 3
        if total_codons < window:
            stats = EvolutionaryMetrics.dnds_nei_gojobori(
                s1, s2, genetic_code=genetic_code, stop_in_sites=stop_in_sites
            )
            return [{"start_codon": 1.0, "end_codon": float(total_codons), **stats}]

        results: list[dict[str, float]] = []
        for start in range(0, total_codons - window + 1, step):
            end = start + window
            sub1 = s1[start * 3 : end * 3]
            sub2 = s2[start * 3 : end * 3]
            try:
                stats = EvolutionaryMetrics.dnds_nei_gojobori(
                    sub1, sub2, genetic_code=genetic_code, stop_in_sites=stop_in_sites
                )
            except ValueError:
                continue
            results.append({"start_codon": float(start + 1), "end_codon": float(end), **stats})

        if not results:
            raise ValueError("Aligned sequences contain no comparable sense codon pairs in any window.")
        return results

    @staticmethod
    def pairwise_dnds(
        records: Sequence[SequenceRecord],
        *,
        genetic_code: GeneticCode | None = None,
        stop_in_sites: bool = True,
    ) -> list[dict[str, Any]]:
        """Compute Nei-Gojobori dN/dS across all aligned record pairs (i < j)."""

        rows: list[dict[str, Any]] = []
        for i in range(len(records)):
            for j in range(i + 1, len(records)):
                first = records[i]
                second = records[j]
                stats = EvolutionaryMetrics.dnds_nei_gojobori(
                    first.sequence,
                    second.sequence,
                    genetic_code=genetic_code,
                    stop_in_sites=stop_in_sites,
                )
                rows.append({"first": first.identifier, "second": second.identifier, **stats})
        return rows
