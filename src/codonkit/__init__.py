"""
CodonKit Package

CodonKit is a Python package for validating coding sequences, calculating
codon-usage and host-adaptation statistics, performing comparative and
evolutionary analyses, generating reproducible reports, and designing
synonymous coding sequences under user-defined constraints.

Features:
    - FASTA, GenBank, tabular, pasted-sequence, and batch input workflows
    - CAI, RSCU, ENC, FOP, CBI, RCDI, composition, pair, and motif metrics
    - Multi-host similarity and composite adaptation analysis
    - Comparative statistics, clustering, PCA, and evolutionary diagnostics
    - Reproducible constrained optimization with multiple candidate sequences
    - Shared Python API and command-line interface with file-based outputs

Scientific interpretation:
    Codon-usage similarity is descriptive evidence. It is not direct proof of
    expression, replication, virulence, host switching, transmission, or
    biological fitness and should be interpreted with experimental context.

:Created: July 20, 2026
:Updated: November 26, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from .__version__ import __author__, __email__, __version__
from .aggregation import CDSAggregator, IsolateAnalysis
from .analyzer import AnalysisConfig, CodonAnalyzer, analyzer_from_reference_files
from .comparative import ComparativeAnalyzer
from .exceptions import (
    AnalysisError,
    CodonKitError,
    OptionalDependencyError,
    ReferenceDataError,
    SequenceValidationError,
)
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
from .optimizer import (
    OPTIMIZATION_PRESETS,
    CodonOptimizer,
    OptimizationCandidate,
    OptimizationConfig,
    OptimizationResult,
    five_prime_stem_score,
)
from .parsers import SequenceParser
from .phylo_visualization import ETE3TreePlotter
from .phylogenetics import (
    PhylogeneticAnalyzer,
    PhylogeneticComparator,
    PhylogenyResult,
    TemporalAnalyzer,
    TemporalSignalResult,
)
from .references import ReferenceManager, ReferenceProfile
from .reporting import ReportGenerator
from .validation import SequenceValidator
from .visualization import PlotManager, PublicationPlotManager

__all__ = [
    "OPTIMIZATION_PRESETS",
    "AdaptationMetrics",
    "AnalysisConfig",
    "AnalysisError",
    "AnalysisResult",
    "CDSAggregator",
    "CodonAnalyzer",
    "CodonKitError",
    "CodonOptimizer",
    "CodonUsageMetrics",
    "ComparativeAnalyzer",
    "CompositionMetrics",
    "ETE3TreePlotter",
    "EvolutionaryMetrics",
    "GeneticCode",
    "HostComparator",
    "IsolateAnalysis",
    "OptionalDependencyError",
    "OptimizationCandidate",
    "OptimizationConfig",
    "OptimizationResult",
    "PairMetrics",
    "PhylogeneticAnalyzer",
    "PhylogeneticComparator",
    "PhylogenyResult",
    "PlotManager",
    "PublicationPlotManager",
    "ReferenceDataError",
    "ReferenceManager",
    "ReferenceProfile",
    "ReportGenerator",
    "SequenceParser",
    "SequenceRecord",
    "SequenceValidationError",
    "SequenceValidator",
    "TemporalAnalyzer",
    "TemporalSignalResult",
    "ValidationConfig",
    "ValidationIssue",
    "ValidationReport",
    "__author__",
    "__email__",
    "__version__",
    "analyzer_from_reference_files",
    "five_prime_stem_score",
]
