"""
CodonKit Constrained Sequence Optimization

This module designs multiple synonymous coding sequences while preserving the
translated amino-acid sequence. Candidate ranking can increase or decrease
reference CAI, match host usage, harmonize donor-to-host translational rhythm,
approach a target GC fraction, control CpG/UpA, avoid or require motifs and
restriction sites, limit homopolymers, penalize 5'-end secondary structure, and
account for codon-pair scores. Results expose each trade-off rather than hiding
it in one sequence.

Classes:
    - OptimizationConfig: Objectives, constraints, presets, and reproducibility options.
    - OptimizationCandidate: One designed sequence and its diagnostics.
    - OptimizationResult: Ranked candidates and source metadata.
    - CodonOptimizer: Reproducible stochastic constrained optimizer.

Functions:
    - five_prime_stem_score: Nussinov-style weighted 5'-region base-pairing score.

:Created: July 20, 2026
:Updated: November 26, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

import functools
import math
import random
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, Literal

from .exceptions import AnalysisError
from .genetic_code import GeneticCode
from .metrics.adaptation import AdaptationMetrics
from .metrics.composition import CompositionMetrics
from .metrics.pairs import PairMetrics
from .metrics.usage import CodonUsageMetrics

OPTIMIZATION_PRESETS: dict[str, dict[str, Any]] = {
    "ecoli_expression": {
        "direction": "optimize",
        "target_gc": 0.52,
        "gc_tolerance": 0.10,
        "remove_restriction_sites": ("GAATTC", "GGATCC", "AAGCTT", "CTCGAG", "CATATG"),
        "avoid_motifs": ("AGGAGG", "TAAGGAG"),
        "max_homopolymer": 6,
        "penalize_5prime_structure": True,
    },
    "mammalian_mrna": {
        "direction": "optimize",
        "target_gc": 0.56,
        "gc_tolerance": 0.10,
        "avoid_motifs": ("AATAAA", "ATTAAA", "ATTTA"),
        "max_homopolymer": 5,
        "target_upa": 0.45,
        "penalize_5prime_structure": True,
    },
    "golden_gate": {
        "direction": "optimize",
        "remove_restriction_sites": ("GGTCTC", "GAGACC", "CGTCTC", "GAGACG", "GAAGAC", "GTCTTC"),
        "max_homopolymer": 6,
    },
    "viral_cpg_deoptimize": {
        "direction": "match",
        "target_cpg": 0.25,
        "target_upa": 0.50,
        "max_homopolymer": 6,
    },
}

_CONFIG_DEFAULTS: dict[str, Any] = {
    "direction": "optimize",
    "candidates": 5,
    "iterations": 5000,
    "seed": 1,
    "target_gc": None,
    "gc_tolerance": 0.05,
    "avoid_motifs": (),
    "preserve_motifs": (),
    "remove_restriction_sites": (),
    "add_restriction_sites": (),
    "max_homopolymer": 6,
    "target_cpg": None,
    "target_upa": None,
    "cai_weight": 1.0,
    "gc_weight": 1.0,
    "motif_penalty": 10.0,
    "pair_weight": 0.0,
    "penalize_5prime_structure": False,
    "five_prime_window_nt": 42,
    "max_5prime_stem_score": 12.0,
    "structure_weight": 0.15,
}

_BASE_PAIR_WEIGHTS: dict[tuple[str, str], float] = {
    ("G", "C"): 3.0,
    ("C", "G"): 3.0,
    ("A", "T"): 2.0,
    ("T", "A"): 2.0,
    ("G", "T"): 1.0,
    ("T", "G"): 1.0,
}


@functools.lru_cache(maxsize=4096)
def _nussinov_metrics(sub: str) -> tuple[float, float]:
    """Compute weighted Nussinov DP score and total subinterval potential with j - i >= 4."""

    n = len(sub)
    if n < 5:
        return 0.0, 0.0
    dp = [[0.0] * n for _ in range(n)]
    subinterval_sum = 0.0
    for i in range(n - 5, -1, -1):
        dp_i = dp[i]
        dp_ip1 = dp[i + 1]
        base_i = sub[i]
        for j in range(i + 4, n):
            best = dp_ip1[j]
            unpaired_j = dp_i[j - 1]
            if unpaired_j > best:
                best = unpaired_j
            pair_w = _BASE_PAIR_WEIGHTS.get((base_i, sub[j]), 0.0)
            if pair_w > 0.0:
                paired = dp_ip1[j - 1] + pair_w
                if paired > best:
                    best = paired
            for k in range(i + 4, j - 4):
                split = dp_i[k] + dp[k + 1][j]
                if split > best:
                    best = split
            dp_i[j] = best
            subinterval_sum += best
    return dp[0][n - 1], subinterval_sum


def five_prime_stem_score(sequence: str, *, window_nt: int = 42) -> float:
    """Calculate Nussinov-style weighted base-pairing score over the 5'-terminal window."""

    if window_nt <= 0:
        return 0.0
    normalized = "".join(sequence.upper().replace("U", "T").split())
    return _nussinov_metrics(normalized[:window_nt])[0]


@dataclass(slots=True)
class OptimizationConfig:
    """Configure candidate search objectives and hard/soft constraints."""

    PRESETS: ClassVar[dict[str, dict[str, Any]]] = OPTIMIZATION_PRESETS

    direction: Literal["optimize", "deoptimize", "match", "harmonize"] = "optimize"
    candidates: int = 5
    iterations: int = 5000
    seed: int = 1
    target_gc: float | None = None
    gc_tolerance: float = 0.05
    avoid_motifs: tuple[str, ...] = ()
    preserve_motifs: tuple[str, ...] = ()
    remove_restriction_sites: tuple[str, ...] = ()
    add_restriction_sites: tuple[str, ...] = ()
    max_homopolymer: int = 6
    target_cpg: float | None = None
    target_upa: float | None = None
    cai_weight: float = 1.0
    gc_weight: float = 1.0
    motif_penalty: float = 10.0
    pair_weight: float = 0.0
    preset: str | None = None
    penalize_5prime_structure: bool = False
    five_prime_window_nt: int = 42
    max_5prime_stem_score: float = 12.0
    structure_weight: float = 0.15

    def __post_init__(self) -> None:
        """Apply named preset defaults when ``preset`` is supplied directly to the constructor."""

        if self.preset is None:
            return
        if self.preset not in self.PRESETS:
            valid = ", ".join(sorted(self.PRESETS))
            raise ValueError(f"Unknown preset {self.preset!r}. Valid presets: {valid}.")
        for key, preset_value in self.PRESETS[self.preset].items():
            if getattr(self, key) == _CONFIG_DEFAULTS[key]:
                setattr(self, key, preset_value)

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> OptimizationConfig:
        """Create an :class:`OptimizationConfig` from a named preset with optional overrides."""

        if preset not in cls.PRESETS:
            valid = ", ".join(sorted(cls.PRESETS))
            raise ValueError(f"Unknown preset {preset!r}. Valid presets: {valid}.")
        params: dict[str, Any] = dict(cls.PRESETS[preset])
        params.update(overrides)
        preset_label = params.pop("preset", preset)
        instance = cls(**params)
        instance.preset = preset_label
        return instance


@dataclass(slots=True)
class OptimizationCandidate:
    """Store one synonymous candidate and transparent objective diagnostics."""

    rank: int
    sequence: str
    score: float
    cai: float
    gc: float
    cpg_representation: float
    upa_representation: float
    constraint_violations: list[str] = field(default_factory=list)
    five_prime_stem_score: float = 0.0


@dataclass(slots=True)
class OptimizationResult:
    """Collect source sequence, configuration, and ranked candidate designs."""

    source_sequence: str
    amino_acid_sequence: str
    candidates: list[OptimizationCandidate]
    config: OptimizationConfig
    genetic_code: int

    def to_dict(self) -> dict[str, Any]:
        """Return nested optimization output in JSON-compatible form."""

        return asdict(self)


class CodonOptimizer:
    """Generate and rank synonymous sequences using seeded stochastic search."""

    five_prime_stem_score = staticmethod(five_prime_stem_score)

    def __init__(
        self,
        reference_counts: dict[str, float],
        *,
        genetic_code: int = 1,
        pair_scores: dict[str, float] | None = None,
        donor_counts: dict[str, float] | None = None,
    ) -> None:
        """Initialize optimizer with a target host reference profile and optional donor profile."""

        self.code = GeneticCode.from_ncbi(genetic_code)
        self.adaptation = AdaptationMetrics(self.code)
        self.usage = CodonUsageMetrics(self.code)
        self.composition = CompositionMetrics()
        self.pairs = PairMetrics(self.code)
        self.weights = self.adaptation.weights_from_counts(reference_counts)
        self.reference_counts = {
            codon.upper().replace("U", "T"): float(value) for codon, value in reference_counts.items()
        }
        self.reference_rscu = self.usage.rscu_from_counts(self.reference_counts)
        self.pair_scores = pair_scores or {}
        self.donor_counts: dict[str, float] | None = (
            {codon.upper().replace("U", "T"): float(value) for codon, value in donor_counts.items()}
            if donor_counts is not None
            else None
        )
        self.host_synonymous_frequencies = self._synonymous_frequencies(self.reference_counts)
        self.host_family_ranks = self._family_ranks(self.host_synonymous_frequencies)
        self.donor_synonymous_frequencies = (
            self._synonymous_frequencies(self.donor_counts) if self.donor_counts else {}
        )
        self.donor_family_ranks = (
            self._family_ranks(self.donor_synonymous_frequencies) if self.donor_counts else {}
        )

    def _synonymous_frequencies(self, counts: Mapping[str, float]) -> dict[str, float]:
        """Calculate within-family relative synonymous frequencies f(c | a) for sense codons."""

        frequencies: dict[str, float] = {}
        for amino_acid, family in self.code.synonymous_codons.items():
            if amino_acid == "*":
                continue
            raw = [max(0.0, float(counts.get(codon, 0.0))) for codon in family]
            total = sum(raw)
            if total > 0:
                for codon, val in zip(family, raw, strict=True):
                    frequencies[codon] = val / total
            else:
                uniform = 1.0 / len(family)
                for codon in family:
                    frequencies[codon] = uniform
        return frequencies

    def _family_ranks(self, frequencies: Mapping[str, float]) -> dict[str, int]:
        """Assign ascending within-family usage ranks to every sense codon."""

        ranks: dict[str, int] = {}
        for amino_acid, family in self.code.synonymous_codons.items():
            if amino_acid == "*":
                continue
            ordered = sorted(family, key=lambda codon: (frequencies[codon], codon))
            for rank_idx, codon in enumerate(ordered):
                ranks[codon] = rank_idx
        return ranks

    def _harmonize_seed(
        self,
        initial_codons: list[str],
        design_amino_acids: list[str],
    ) -> tuple[list[str], list[float]]:
        """Build deterministic Angov harmonized codon seed and per-position target frequencies."""

        target_freqs = [self.donor_synonymous_frequencies[codon] for codon in initial_codons]
        f_host = self.host_synonymous_frequencies
        host_ranks = self.host_family_ranks
        donor_ranks = self.donor_family_ranks
        harmonized: list[str] = []
        for src_codon, aa, tau_t in zip(initial_codons, design_amino_acids, target_freqs, strict=True):
            donor_rank_t = donor_ranks[src_codon]
            best_codon = min(
                self.code.synonymous_codons[aa],
                key=lambda c: (round(abs(f_host[c] - tau_t), 12), abs(host_ranks[c] - donor_rank_t), c),
            )
            harmonized.append(best_codon)
        return harmonized, target_freqs

    def optimize(self, sequence: str, config: OptimizationConfig | None = None) -> OptimizationResult:
        """Generate several ranked synonymous candidate coding sequences."""

        config = config or OptimizationConfig()
        if config.direction == "harmonize" and not self.donor_counts:
            raise AnalysisError("Codon harmonization requires donor_counts profile.")
        normalized = "".join(sequence.upper().replace("U", "T").split())
        if len(normalized) % 3:
            raise AnalysisError("Optimization requires a sequence divisible by three.")
        codons = [normalized[index : index + 3] for index in range(0, len(normalized), 3)]
        amino_acids = [self.code.translate(codon) for codon in codons]
        if any(amino_acid is None for amino_acid in amino_acids):
            raise AnalysisError("Optimization does not accept ambiguous or invalid codons.")
        terminal_stop = bool(amino_acids and amino_acids[-1] == "*")
        if "*" in amino_acids[:-1]:
            raise AnalysisError("Optimization does not accept internal stop codons.")
        design_amino_acids = [aa for aa in amino_acids if aa is not None and aa != "*"]
        if not design_amino_acids:
            raise AnalysisError("Optimization requires at least one sense codon.")
        stop = codons[-1] if terminal_stop else ""
        initial_codons = codons[:-1] if terminal_stop else list(codons)
        rng = random.Random(config.seed)

        expected_ref_cai = self._expected_reference_cai(design_amino_acids)
        degenerate_aas = {aa for aa in design_amino_acids if len(self.code.synonymous_codons[aa]) > 1}
        degenerate_codons = tuple(sorted(codon for aa in degenerate_aas for codon in self.code.synonymous_codons[aa]))
        forbidden = tuple(
            item.upper().replace("U", "T") for item in config.avoid_motifs + config.remove_restriction_sites if item
        )
        homopolymer_re = re.compile(rf"([ACGT])\1{{{config.max_homopolymer},}}") if config.max_homopolymer > 0 else None
        mutable_positions = [
            index for index, aa in enumerate(design_amino_acids) if len(self.code.synonymous_codons[aa]) > 1
        ]
        mutable_set = set(mutable_positions)
        five_prime_limit = min(len(design_amino_acids), config.five_prime_window_nt // 3 + 1)
        five_prime_mutable = (
            [idx for idx in range(five_prime_limit) if idx in mutable_set]
            if config.penalize_5prime_structure
            else []
        )

        harmonized_seed: list[str] | None = None
        target_freqs: list[float] | None = None
        if config.direction == "harmonize":
            harmonized_seed, target_freqs = self._harmonize_seed(initial_codons, design_amino_acids)

        designs: dict[str, tuple[float, dict[str, float], list[str], list[str]]] = {}
        budget = max(config.iterations, config.candidates)
        eval_count = 0

        def evaluate(cand_codons: list[str]) -> tuple[float, dict[str, float], list[str]]:
            nonlocal eval_count
            eval_count += 1
            cand_seq = "".join(cand_codons) + stop
            cached = designs.get(cand_seq)
            if cached is not None:
                return cached[0], cached[1], cached[2]
            score, diagnostics, violations = self._score(
                cand_seq,
                cand_codons,
                config,
                expected_ref_cai=expected_ref_cai,
                degenerate_codons=degenerate_codons,
                homopolymer_re=homopolymer_re,
                target_freqs=target_freqs,
            )
            designs[cand_seq] = (score, diagnostics, violations, list(cand_codons))
            return score, diagnostics, violations

        def repair_badness(full_seq: str, stem_score: float) -> tuple[int, float, float]:
            motif_bad = self._badness(full_seq, forbidden, homopolymer_re, config.max_homopolymer)
            stem_bad = (
                max(0.0, stem_score - config.max_5prime_stem_score)
                if config.penalize_5prime_structure
                else 0.0
            )
            stem_potential = (
                _nussinov_metrics(full_seq[: config.five_prime_window_nt])[1]
                if stem_bad > 0.0 and config.five_prime_window_nt > 0
                else 0.0
            )
            return motif_bad, stem_bad, stem_potential

        def repair(seed_codons: list[str], *, max_steps: int = 30) -> list[str]:
            working = list(seed_codons)
            for _ in range(max_steps):
                if eval_count >= budget:
                    break
                full_seq = "".join(working) + stop
                curr_stem = (
                    five_prime_stem_score(full_seq, window_nt=config.five_prime_window_nt)
                    if config.penalize_5prime_structure
                    else 0.0
                )
                curr_bad = repair_badness(full_seq, curr_stem)
                if curr_bad == (0, 0.0, 0.0):
                    break
                flagged_list = self._violation_codon_indices(
                    full_seq, len(working), forbidden, homopolymer_re, mutable_set
                )
                if config.penalize_5prime_structure and curr_stem > config.max_5prime_stem_score:
                    flagged_list = sorted(set(flagged_list) | set(five_prime_mutable))
                if not flagged_list:
                    break
                rng.shuffle(flagged_list)
                best_choice: tuple[tuple[int, float, float], float, list[str]] | None = None
                for idx in flagged_list[:12]:
                    for alt in self.code.synonymous_codons[design_amino_acids[idx]]:
                        if alt == working[idx]:
                            continue
                        trial = list(working)
                        trial[idx] = alt
                        trial_score, trial_diag, _ = evaluate(trial)
                        trial_bad = repair_badness("".join(trial) + stop, trial_diag["five_prime_stem_score"])
                        if trial_bad < curr_bad and (
                            best_choice is None
                            or trial_bad < best_choice[0]
                            or (trial_bad == best_choice[0] and trial_score > best_choice[1])
                        ):
                            best_choice = (trial_bad, trial_score, trial)
                if best_choice is None:
                    break
                working = best_choice[2]
            return working

        evaluate(initial_codons)
        seeds: list[list[str]] = [list(initial_codons)]
        if config.direction == "optimize":
            extremal = [
                max(self.code.synonymous_codons[aa], key=lambda c: self.weights[c]) for aa in design_amino_acids
            ]
            evaluate(extremal)
            seeds.insert(0, extremal)
        elif config.direction == "deoptimize":
            extremal = [
                min(self.code.synonymous_codons[aa], key=lambda c: self.weights[c]) for aa in design_amino_acids
            ]
            evaluate(extremal)
            seeds.insert(0, extremal)
        elif config.direction == "harmonize":
            assert harmonized_seed is not None
            evaluate(harmonized_seed)
            seeds.insert(0, harmonized_seed)
        else:
            num_match_seeds = min(max(config.candidates, 3), max(1, budget // 4))
            for _ in range(num_match_seeds):
                apportioned = self._apportioned_codons(design_amino_acids, rng)
                evaluate(apportioned)
                seeds.append(apportioned)

        repaired_seeds: list[list[str]] = []
        for seed_codons in seeds:
            repaired_seeds.append(repair(seed_codons))

        stochastic_limit = max(eval_count, int(budget * 0.6))
        step_index = 0
        while eval_count < stochastic_limit:
            if mutable_positions and repaired_seeds and step_index % 2 == 1:
                base = list(repaired_seeds[step_index % len(repaired_seeds)])
                mutations = rng.randint(1, max(1, min(5, len(mutable_positions))))
                for idx in rng.sample(mutable_positions, k=mutations):
                    alternatives = [
                        c for c in self.code.synonymous_codons[design_amino_acids[idx]] if c != base[idx]
                    ]
                    base[idx] = rng.choice(alternatives)
                candidate_codons = base
            elif config.direction == "harmonize" and target_freqs is not None:
                candidate_codons = [
                    self._choose_codon(aa, config.direction, rng, target_freq=tau_t)
                    for aa, tau_t in zip(design_amino_acids, target_freqs, strict=True)
                ]
            else:
                candidate_codons = [self._choose_codon(aa, config.direction, rng) for aa in design_amino_acids]
            evaluate(candidate_codons)
            step_index += 1

        if mutable_positions and eval_count < budget:
            top_entries = sorted(designs.values(), key=lambda item: item[0], reverse=True)
            working = list(top_entries[0][3])
            working = repair(working)
            curr_score, _, _ = evaluate(working)
            while eval_count < budget:
                idx = rng.choice(mutable_positions)
                alternatives = [
                    c for c in self.code.synonymous_codons[design_amino_acids[idx]] if c != working[idx]
                ]
                trial = list(working)
                trial[idx] = rng.choice(alternatives)
                trial_score, _, _ = evaluate(trial)
                if trial_score >= curr_score:
                    working = trial
                    curr_score = trial_score

        if len(designs) < config.candidates and mutable_positions:
            existing_codons = [entry[3] for entry in sorted(designs.values(), key=lambda item: item[0], reverse=True)]
            for base_codons in existing_codons:
                indices = list(mutable_positions)
                rng.shuffle(indices)
                for idx in indices:
                    for alt in self.code.synonymous_codons[design_amino_acids[idx]]:
                        if alt == base_codons[idx]:
                            continue
                        neighbor = list(base_codons)
                        neighbor[idx] = alt
                        evaluate(neighbor)
                        if len(designs) >= config.candidates:
                            break
                    if len(designs) >= config.candidates:
                        break
                if len(designs) >= config.candidates:
                    break

        ordered = sorted(designs.items(), key=lambda item: item[1][0], reverse=True)[: config.candidates]
        candidates = [
            OptimizationCandidate(
                rank,
                candidate,
                score,
                diagnostics["cai"],
                diagnostics["gc"],
                diagnostics["cpg"],
                diagnostics["upa"],
                violations,
                diagnostics["five_prime_stem_score"],
            )
            for rank, (candidate, (score, diagnostics, violations, _)) in enumerate(ordered, start=1)
        ]
        return OptimizationResult(normalized, "".join(design_amino_acids), candidates, config, self.code.table_id)

    def _choose_codon(
        self,
        amino_acid: str,
        direction: str,
        rng: random.Random,
        *,
        target_freq: float | None = None,
    ) -> str:
        """Sample a synonymous codon according to the requested direction."""

        family = self.code.synonymous_codons[amino_acid]
        if direction == "harmonize":
            if target_freq is not None:
                f_host = self.host_synonymous_frequencies
                weights = [1.0 / (abs(f_host[codon] - target_freq) + 0.05) for codon in family]
            else:
                weights = [1.0] * len(family)
            return rng.choices(family, weights=weights, k=1)[0]
        weights = [self.weights[codon] for codon in family]
        if direction == "deoptimize":
            weights = [1 / max(weight, 1e-9) for weight in weights]
        elif direction == "match":
            weights = [max(float(self.reference_counts.get(codon, 0.0)), 1e-9) for codon in family]
        return rng.choices(family, weights=weights, k=1)[0]

    def _apportioned_codons(self, design_amino_acids: list[str], rng: random.Random) -> list[str]:
        """Construct a synonymous sequence matching host codon proportions via largest-remainder apportionment."""

        positions_by_aa: dict[str, list[int]] = {}
        for index, aa in enumerate(design_amino_acids):
            positions_by_aa.setdefault(aa, []).append(index)
        result = [""] * len(design_amino_acids)
        for aa in sorted(positions_by_aa):
            positions = positions_by_aa[aa]
            family = self.code.synonymous_codons[aa]
            count = len(positions)
            if len(family) == 1:
                for pos in positions:
                    result[pos] = family[0]
                continue
            raw_counts = [max(0.0, self.reference_counts.get(codon, 0.0)) for codon in family]
            total = sum(raw_counts)
            probs = [val / total for val in raw_counts] if total > 0 else [1.0 / len(family)] * len(family)
            exact = [prob * count for prob in probs]
            allocated = [int(math.floor(val)) for val in exact]
            remainder = count - sum(allocated)
            order = sorted(
                range(len(family)),
                key=lambda idx: (exact[idx] - allocated[idx], probs[idx]),
                reverse=True,
            )
            for idx in order[:remainder]:
                allocated[idx] += 1
            pool = [codon for codon, qty in zip(family, allocated, strict=True) for _ in range(qty)]
            rng.shuffle(pool)
            for pos, codon in zip(positions, pool, strict=True):
                result[pos] = codon
        return result

    def _expected_reference_cai(self, design_amino_acids: list[str]) -> float:
        """Calculate expected reference CAI for a translated sequence."""

        if not design_amino_acids:
            return 1.0
        aa_expected_log: dict[str, float] = {}
        for amino_acid in sorted(set(design_amino_acids)):
            family = self.code.synonymous_codons[amino_acid]
            fam_total = sum(max(0.0, self.reference_counts.get(codon, 0.0)) for codon in family)
            if fam_total > 0:
                aa_expected_log[amino_acid] = sum(
                    (max(0.0, self.reference_counts.get(codon, 0.0)) / fam_total) * math.log(self.weights[codon])
                    for codon in family
                )
            else:
                aa_expected_log[amino_acid] = sum(math.log(self.weights[codon]) for codon in family) / len(family)
        mean_log = sum(aa_expected_log[aa] for aa in design_amino_acids) / len(design_amino_acids)
        return math.exp(mean_log)

    def _rscu_mae(self, codons: list[str], degenerate_codons: tuple[str, ...]) -> float:
        """Calculate mean absolute RSCU difference over present degenerate amino acids."""

        if not degenerate_codons:
            return 0.0
        query_rscu = self.usage.rscu(codons)
        return sum(abs(query_rscu[codon] - self.reference_rscu[codon]) for codon in degenerate_codons) / len(
            degenerate_codons
        )

    @staticmethod
    def _badness(
        sequence: str,
        forbidden: tuple[str, ...],
        homopolymer_re: re.Pattern[str] | None,
        max_homopolymer: int,
    ) -> int:
        """Measure total forbidden motif occurrences and excess homopolymer length."""

        bad = 0
        for motif in forbidden:
            if not motif:
                continue
            start = sequence.find(motif)
            while start != -1:
                bad += 1
                start = sequence.find(motif, start + 1)
        if homopolymer_re is not None:
            for match in homopolymer_re.finditer(sequence):
                bad += len(match.group(0)) - max_homopolymer
        return bad

    @staticmethod
    def _violation_codon_indices(
        sequence: str,
        num_sense_codons: int,
        forbidden: tuple[str, ...],
        homopolymer_re: re.Pattern[str] | None,
        mutable_set: set[int],
    ) -> list[int]:
        """Return sorted mutable codon indices overlapping forbidden motifs or homopolymers."""

        flagged: set[int] = set()
        for motif in forbidden:
            if not motif:
                continue
            start = sequence.find(motif)
            while start != -1:
                end = start + len(motif)
                first_codon = max(0, start // 3)
                last_codon = min(num_sense_codons - 1, (end - 1) // 3)
                for idx in range(first_codon, last_codon + 1):
                    if idx in mutable_set:
                        flagged.add(idx)
                start = sequence.find(motif, start + 1)
        if homopolymer_re is not None:
            for match in homopolymer_re.finditer(sequence):
                first_codon = max(0, match.start() // 3)
                last_codon = min(num_sense_codons - 1, (match.end() - 1) // 3)
                for idx in range(first_codon, last_codon + 1):
                    if idx in mutable_set:
                        flagged.add(idx)
        return sorted(flagged)

    def _score(
        self,
        sequence: str,
        codons: list[str],
        config: OptimizationConfig,
        *,
        expected_ref_cai: float | None = None,
        degenerate_codons: tuple[str, ...] | None = None,
        homopolymer_re: re.Pattern[str] | None = None,
        target_freqs: list[float] | None = None,
    ) -> tuple[float, dict[str, float], list[str]]:
        """Evaluate objectives and report every constraint violation."""

        cai = self.adaptation.cai(codons, self.weights)
        coding_seq = "".join(codons)
        composition = self.composition.gc_metrics(coding_seq, genetic_code=self.code)
        cpg = self.composition.representation(coding_seq, "CG")
        upa = self.composition.representation(coding_seq, "TA")
        stem_score = five_prime_stem_score(sequence, window_nt=config.five_prime_window_nt)
        if config.direction == "deoptimize":
            cai_term = -cai
        elif config.direction == "harmonize":
            if not self.donor_counts:
                raise AnalysisError("Codon harmonization requires donor_counts profile.")
            if target_freqs is None:
                target_freqs = [self.donor_synonymous_frequencies[c] for c in codons]
            f_host = self.host_synonymous_frequencies
            mean_diff = (
                sum(abs(f_host[c] - tau_t) for c, tau_t in zip(codons, target_freqs, strict=True)) / len(codons)
                if codons
                else 0.0
            )
            cai_term = 1.0 - mean_diff
        elif config.direction == "match":
            if expected_ref_cai is None:
                design_aas = [
                    aa for codon in codons if (aa := self.code.translate(codon)) is not None and aa != "*"
                ]
                expected_ref_cai = self._expected_reference_cai(design_aas)
            if degenerate_codons is None:
                present_aas = {
                    aa
                    for codon in codons
                    if (aa := self.code.translate(codon)) is not None
                    and aa != "*"
                    and len(self.code.synonymous_codons[aa]) > 1
                }
                degenerate_codons = tuple(
                    sorted(codon for aa in present_aas for codon in self.code.synonymous_codons[aa])
                )
            rscu_mae = self._rscu_mae(codons, degenerate_codons)
            cai_term = -abs(cai - expected_ref_cai) - 0.5 * rscu_mae
        else:
            cai_term = cai
        score = config.cai_weight * cai_term
        if config.target_gc is not None:
            score -= config.gc_weight * abs(composition["gc"] - config.target_gc)
        if config.target_cpg is not None:
            score -= abs(cpg - config.target_cpg)
        if config.target_upa is not None:
            score -= abs(upa - config.target_upa)
        if self.pair_scores and config.pair_weight:
            score += config.pair_weight * self.pairs.bias(codons, self.pair_scores)
        if config.penalize_5prime_structure:
            score -= config.structure_weight * max(0.0, stem_score - 6.0)
        violations: list[str] = []
        forbidden = tuple(
            item.upper().replace("U", "T") for item in config.avoid_motifs + config.remove_restriction_sites
        )
        required = tuple(
            item.upper().replace("U", "T") for item in config.preserve_motifs + config.add_restriction_sites
        )
        violations.extend(f"forbidden motif present: {motif}" for motif in forbidden if motif and motif in sequence)
        violations.extend(f"required motif absent: {motif}" for motif in required if motif and motif not in sequence)
        if config.target_gc is not None and abs(composition["gc"] - config.target_gc) > config.gc_tolerance:
            violations.append("GC content outside tolerance")
        if config.max_homopolymer > 0:
            pattern = homopolymer_re or re.compile(rf"([ACGT])\1{{{config.max_homopolymer},}}")
            if pattern.search(sequence):
                violations.append(f"homopolymer longer than {config.max_homopolymer}")
        if config.penalize_5prime_structure and stem_score > config.max_5prime_stem_score:
            violations.append("excessive 5' secondary structure")
        score -= config.motif_penalty * len(violations)
        diagnostics = {
            "cai": cai,
            "gc": composition["gc"],
            "cpg": cpg,
            "upa": upa,
            "five_prime_stem_score": stem_score,
        }
        return score, diagnostics, violations
