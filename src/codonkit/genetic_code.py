"""
CodonKit Genetic-Code Models

This module provides immutable genetic-code objects and codon-family lookup
tables. NCBI genetic code 1 is bundled so the core package has no mandatory
dependencies; other NCBI tables are loaded through Biopython when installed.

Features:
    - DNA-normalized codon translation
    - Synonymous-codon family construction
    - Start- and stop-codon classification
    - Optional access to all NCBI genetic codes through Biopython

Classes:
    - GeneticCode: Immutable translation table used throughout the package.

:Created: July 20, 2026
:Updated: July 20, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from .exceptions import ReferenceDataError

_BASES = "TCAG"
_AMINO_ACIDS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
STANDARD_FORWARD_TABLE = {
    a + b + c: amino_acid
    for (a, b, c), amino_acid in zip(
        ((a, b, c) for a in _BASES for b in _BASES for c in _BASES),
        _AMINO_ACIDS,
        strict=True,
    )
}


@dataclass(frozen=True)
class GeneticCode:
    """Represent a DNA codon translation table.

    Parameters
    ----------
    table_id:
        NCBI genetic-code identifier.
    name:
        Human-readable genetic-code name.
    forward_table:
        Mapping from each unambiguous DNA codon to a one-letter amino acid or
        ``"*"`` for termination.
    start_codons:
        Codons accepted as translation starts by this genetic code.
    stop_codons:
        Codons interpreted as termination signals.
    """

    table_id: int
    name: str
    forward_table: dict[str, str]
    start_codons: frozenset[str]
    stop_codons: frozenset[str]

    @classmethod
    def from_ncbi(cls, table_id: int = 1) -> GeneticCode:
        """Create a genetic code from a numeric NCBI table identifier.

        Standard code 1 is always available. Other tables require the
        ``CodonKit[io]`` extra because their definitions are obtained from
        Biopython's maintained NCBI codon-table registry.
        """

        if table_id == 1:
            stops = frozenset(codon for codon, aa in STANDARD_FORWARD_TABLE.items() if aa == "*")
            return cls(
                table_id=1,
                name="Standard",
                forward_table=dict(STANDARD_FORWARD_TABLE),
                start_codons=frozenset({"ATG", "TTG", "CTG"}),
                stop_codons=stops,
            )
        try:
            from Bio.Data import CodonTable
        except ImportError as exc:
            raise ReferenceDataError(f"Genetic code {table_id} requires Biopython; install CodonKit[io].") from exc
        try:
            source = CodonTable.unambiguous_dna_by_id[table_id]
        except KeyError as exc:
            raise ReferenceDataError(f"Unsupported NCBI genetic code: {table_id}") from exc
        table = dict(source.forward_table)
        table.update({codon: "*" for codon in source.stop_codons})
        return cls(
            table_id=table_id,
            name=source.names[0],
            forward_table=table,
            start_codons=frozenset(source.start_codons),
            stop_codons=frozenset(source.stop_codons),
        )

    @cached_property
    def synonymous_codons(self) -> dict[str, tuple[str, ...]]:
        """Return sorted synonymous codon families keyed by amino acid."""

        families: dict[str, list[str]] = {}
        for codon, amino_acid in self.forward_table.items():
            families.setdefault(amino_acid, []).append(codon)
        return {amino_acid: tuple(sorted(codons)) for amino_acid, codons in families.items()}

    @cached_property
    def synonymous_subfamilies(self) -> dict[str, tuple[str, ...]]:
        """Return sense-codon subfamilies split by 5' dinucleotide box (Sun et al., 2013).

        Under standard genetic code 1, compound six-fold families (Leu, Ser, Arg)
        are partitioned into their constituent two-fold and four-fold codon boxes,
        yielding 23 sense subfamilies (2 singletons, 12 two-fold, 1 three-fold,
        and 8 four-fold; 61 sense codons total).
        """

        subfams: dict[str, list[str]] = {}
        for codon, amino_acid in sorted(self.forward_table.items()):
            if amino_acid == "*":
                continue
            key = f"{amino_acid}_{codon[:2]}"
            subfams.setdefault(key, []).append(codon)
        return {key: tuple(sorted(codons)) for key, codons in sorted(subfams.items())}

    def translate(self, codon: str) -> str | None:
        """Translate one DNA or RNA codon, returning ``None`` if ambiguous."""

        return self.forward_table.get(codon.upper().replace("U", "T"))
