"""Run a dependency-free CodonKit analysis example."""

from codonkit import CodonAnalyzer, SequenceRecord, ValidationConfig
from codonkit.analyzer import AnalysisConfig
from codonkit.references import ReferenceManager

reference = ReferenceManager().get("uniform_standard")
analyzer = CodonAnalyzer(
    AnalysisConfig(validation=ValidationConfig()),
    reference=reference,
)
result = analyzer.analyze(SequenceRecord("example", "ATGGCTGCCGACTAA"))

print(result.identifier, result.metrics)
