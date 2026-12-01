"""
CodonKit Reference-Data Management

This module creates, validates, loads, saves, versions, and catalogs codon
reference profiles. A reference may be derived from validated CDS records or
loaded from a JSON/CSV/TSV table. The package intentionally labels its bundled
uniform profile as synthetic; organism-specific biological profiles must carry
source and version metadata supplied by the user or distributor.

Classes:
    - ReferenceProfile: Named codon counts with provenance metadata.
    - ReferenceManager: Registry and persistence interface for profiles.

:Created: July 20, 2026
:Updated: July 20, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .exceptions import ReferenceDataError
from .genetic_code import GeneticCode
from .models import SequenceRecord, ValidationConfig
from .validation import SequenceValidator

_KAZUSA_ENTRY_RE = re.compile(
    r"\b([ACGTUacgtu]{3})\s+([0-9]+(?:\.[0-9]+)?)(?:\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*\))?"
)


@dataclass(slots=True)
class ReferenceProfile:
    """Represent versioned codon counts and their scientific provenance."""

    name: str
    counts: dict[str, float]
    genetic_code: int = 1
    version: str = "1"
    source: str = "user-supplied"
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return profile content in JSON-compatible form."""

        return asdict(self)


class ReferenceManager:
    """Manage named codon profiles and reproducible reference persistence."""

    def __init__(self) -> None:
        """Initialize a registry containing an explicitly synthetic baseline."""

        code = GeneticCode.from_ncbi(1)
        self._profiles: dict[str, ReferenceProfile] = {
            "uniform_standard": ReferenceProfile(
                name="uniform_standard",
                counts={codon: 1.0 for codon, amino_acid in code.forward_table.items() if amino_acid != "*"},
                source="CodonKit synthetic baseline",
                description="Non-biological equal-count profile for testing and normalization.",
                metadata={"biological": False},
            )
        }

    def register(self, profile: ReferenceProfile, *, replace: bool = False) -> None:
        """Validate and register a profile under its unique name."""

        if profile.name in self._profiles and not replace:
            existing = self._profiles[profile.name]
            if existing.to_dict() == profile.to_dict():
                return
            raise ReferenceDataError(f"Reference profile already exists: {profile.name}")
        code = GeneticCode.from_ncbi(profile.genetic_code)
        sense = {codon for codon, amino_acid in code.forward_table.items() if amino_acid != "*"}
        invalid = set(profile.counts) - set(code.forward_table)
        if invalid:
            raise ReferenceDataError(f"Reference contains unsupported codons: {', '.join(sorted(invalid))}")
        if any(float(value) < 0 for value in profile.counts.values()):
            raise ReferenceDataError("Reference counts must be non-negative.")
        profile.counts = {codon: float(profile.counts.get(codon, 0.0)) for codon in sorted(sense)}
        if not sum(profile.counts.values()):
            raise ReferenceDataError("Reference contains no positive sense-codon counts.")
        self._profiles[profile.name] = profile

    def from_sequences(
        self,
        name: str,
        records: list[SequenceRecord],
        *,
        genetic_code: int = 1,
        version: str = "1",
        source: str = "user CDS set",
    ) -> ReferenceProfile:
        """Build a reference by pooling strictly validated coding sequences."""

        if not records:
            raise ReferenceDataError("At least one coding sequence is required to build a reference profile.")
        validator = SequenceValidator(ValidationConfig(genetic_code=genetic_code))
        code = validator.genetic_code
        counts = {codon: 0.0 for codon, amino_acid in code.forward_table.items() if amino_acid != "*"}
        checksums: list[str] = []
        for record in records:
            report = validator.validate(record, raise_on_error=True)
            framed = report.normalized_sequence[validator.config.reading_frame :]
            for index in range(0, len(framed) - 2, 3):
                codon = framed[index : index + 3]
                if codon in counts:
                    counts[codon] += 1
            checksums.append(hashlib.sha256(report.normalized_sequence.encode()).hexdigest())
        profile = ReferenceProfile(
            name,
            counts,
            genetic_code,
            version,
            source,
            metadata={"sequence_count": len(records), "sequence_sha256": checksums},
        )
        self.register(profile)
        return profile

    def get(self, name: str) -> ReferenceProfile:
        """Return a registered profile or raise a domain-specific error."""

        try:
            return self._profiles[name]
        except KeyError as exc:
            raise ReferenceDataError(f"Unknown reference profile: {name}") from exc

    def list(self) -> list[dict[str, Any]]:
        """Return catalog metadata without duplicating full count tables."""

        return [
            {
                "name": profile.name,
                "version": profile.version,
                "source": profile.source,
                "genetic_code": profile.genetic_code,
                "description": profile.description,
            }
            for profile in self._profiles.values()
        ]

    def save(self, name: str, path: str | Path) -> Path:
        """Serialize a registered profile to deterministic JSON."""

        destination = Path(path)
        destination.write_text(json.dumps(self.get(name).to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return destination

    def load(self, path: str | Path, *, replace: bool = False) -> ReferenceProfile:
        """Load JSON or two-column CSV/TSV reference data and register it."""

        source_path = Path(path)
        if source_path.suffix.lower() == ".json":
            payload = json.loads(source_path.read_text(encoding="utf-8"))
            profile = ReferenceProfile(**payload)
        else:
            delimiter = "," if source_path.suffix.lower() == ".csv" else "\t"
            with source_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter=delimiter))
            counts = {
                row["codon"].upper().replace("U", "T"): float(row.get("count", row.get("frequency", 0))) for row in rows
            }
            profile = ReferenceProfile(source_path.stem, counts, source=str(source_path))
        self.register(profile, replace=replace)
        return profile

    def from_kazusa(
        self,
        name: str,
        source_text_or_path: str | Path,
        *,
        genetic_code: int = 1,
        version: str = "1",
        source: str = "Kazusa Codon Usage Database",
    ) -> ReferenceProfile:
        """Parse a Kazusa codon-usage table (text or file path) and register it."""

        if isinstance(source_text_or_path, Path):
            text = source_text_or_path.read_text(encoding="utf-8")
        else:
            candidate = Path(source_text_or_path)
            try:
                is_file = "\n" not in source_text_or_path and len(source_text_or_path) < 1024 and candidate.is_file()
            except OSError:
                is_file = False
            text = candidate.read_text(encoding="utf-8") if is_file else source_text_or_path

        code = GeneticCode.from_ncbi(genetic_code)
        sense = {codon for codon, aa in code.forward_table.items() if aa != "*"}
        matches = list(_KAZUSA_ENTRY_RE.finditer(text))
        if not matches:
            raise ReferenceDataError("No valid Kazusa codon entries were found.")

        counts: dict[str, float] = {}
        used_counts = False
        for match in matches:
            codon = match.group(1).upper().replace("U", "T")
            freq_str, count_str = match.group(2), match.group(3)
            if count_str is not None:
                value = float(count_str)
                used_counts = True
            else:
                value = float(freq_str)
            if codon in sense:
                counts[codon] = counts.get(codon, 0.0) + value

        profile = ReferenceProfile(
            name=name,
            counts=counts,
            genetic_code=genetic_code,
            version=version,
            source=source,
            description="Imported from Kazusa codon usage table.",
            metadata={"format": "kazusa", "value_type": "count" if used_counts else "frequency"},
        )
        self.register(profile)
        return profile

    def from_cocoputs(
        self,
        name: str,
        path: str | Path,
        *,
        species: str | None = None,
        genetic_code: int = 1,
        version: str = "1",
        source: str = "CoCoPUTs",
    ) -> ReferenceProfile:
        """Parse a CoCoPUTs TSV/CSV codon-count table and register a profile."""

        source_path = Path(path)
        raw_text = source_path.read_text(encoding="utf-8")
        lines = [line for line in raw_text.splitlines() if line.strip()]
        if not lines:
            raise ReferenceDataError(f"CoCoPUTs file is empty: {source_path}")
        if source_path.suffix.lower() == ".csv":
            delimiter = ","
        elif "\t" in lines[0]:
            delimiter = "\t"
        elif "," in lines[0]:
            delimiter = ","
        else:
            delimiter = "\t"

        reader = csv.DictReader(lines, delimiter=delimiter)
        fieldnames = reader.fieldnames or []
        code = GeneticCode.from_ncbi(genetic_code)
        sense = {codon for codon, aa in code.forward_table.items() if aa != "*"}

        codon_columns: dict[str, str] = {}
        for col in fieldnames:
            norm_col = col.strip().upper().replace("U", "T")
            if norm_col in code.forward_table:
                codon_columns[norm_col] = col

        missing_sense = sense - set(codon_columns)
        if missing_sense:
            raise ReferenceDataError(
                f"CoCoPUTs table is missing sense codon columns: {', '.join(sorted(missing_sense)[:5])}"
            )

        rows = list(reader)
        if not rows:
            raise ReferenceDataError(f"CoCoPUTs table contains no data rows: {source_path}")

        if species is not None:
            lower_map = {col.strip().lower(): col for col in fieldnames}
            species_col = (
                lower_map.get("species")
                or lower_map.get("organism")
                or lower_map.get("scientific_name")
                or lower_map.get("name")
                or lower_map.get("taxid")
            )
            if species_col is None:
                raise ReferenceDataError("CoCoPUTs table lacks a Species/Organism/Taxid column for filtering.")
            target = species.strip().lower()
            selected = [row for row in rows if (row.get(species_col) or "").strip().lower() == target]
            if not selected:
                raise ReferenceDataError(f"Species {species!r} was not found in CoCoPUTs table.")
        else:
            selected = rows

        counts: dict[str, float] = {codon: 0.0 for codon in sorted(sense)}
        for row in selected:
            for codon in sense:
                raw_val = (row.get(codon_columns[codon]) or "0").strip()
                try:
                    val = float(raw_val) if raw_val else 0.0
                except ValueError as exc:
                    raise ReferenceDataError(f"Non-numeric CoCoPUTs value {raw_val!r} for codon {codon}.") from exc
                if val < 0.0:
                    raise ReferenceDataError(f"Negative CoCoPUTs count {val} for codon {codon}.")
                counts[codon] += val

        profile = ReferenceProfile(
            name=name,
            counts=counts,
            genetic_code=genetic_code,
            version=version,
            source=source,
            description=f"Imported from CoCoPUTs ({species})." if species else "Imported from CoCoPUTs.",
            metadata={"format": "cocoputs", "species": species, "rows_aggregated": len(selected)},
        )
        self.register(profile)
        return profile
