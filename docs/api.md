# Python API and extension guide

`CodonAnalyzer` is the primary analysis interface. Individual calculators in `codonkit.metrics` can also be used independently. Inputs and outputs are standard-library dataclasses that can be serialized without a framework-specific schema library and remain available regardless of which optional dependencies are installed.

`CDSAggregator` uses a configured `CodonAnalyzer` to generate per-gene results, boundary-aware genome-wide results for each isolate, and results for any requested focus genes. Records identify their isolate and gene through metadata; no gene name is hard-coded.

Add a metric by implementing a focused calculation class and invoking it from `CodonAnalyzer.analyze`. Add a new input format in `SequenceParser.parse`. Add reference sources by constructing `ReferenceProfile` objects and registering them with `ReferenceManager`. Biological tables should always include database/release provenance, selection criteria, taxonomy, and checksums when available.

`ComparativeAnalyzer.automatic_test(left, right, paired=False, alpha=0.05, estimand="mean", confidence=0.95, bootstrap_replicates=2000, random_seed=1)` implements estimand-first two-sample inference. Setting `estimand="mean"` selects Welch's unequal-variance $t$ test (or paired $t$ test when `paired=True`) with Hedges' $g$ (or Cohen's $d_z$); setting `estimand="distribution"` selects Mann–Whitney U (or Wilcoxon signed-rank when `paired=True`) with rank-biserial correlation and Hodges–Lehmann shift. Normality diagnostics are reported alongside a deterministic percentile-bootstrap interval without silently changing the scientific estimand.

`ComparativeAnalyzer` accepts mappings or `AnalysisResult` collections containing numeric metrics and grouping metadata. SciPy is used for inferential tests and clustering, while NumPy and scikit-learn support multivariate analyses. It exposes Welch and Mann-Whitney tests, Hedges' $g$, $\Delta\text{RSCU}$ optimal-codon discovery (`identify_optimal_codons`), FDR correction, PCA, correspondence analysis, stratified and repeated grouped LDA, hierarchical clustering, correlations, and distances.

`PlotManager` provides optional self-contained interactive HTML (`rscu_heatmap`, `enc_gc3`, `neutrality`, `parity_rule_2`, `sliding_cai`, `coa_biplot`, `optimization_summary`) without Kaleido or browser automation. `PublicationPlotManager` returns browser-independent static Matplotlib figures with the Okabe-Ito palette, redundant markers, sample sizes, standard errors, outward-offset axes, and isolated `rcParams`. Its methods cover grouped PCA and LDA, `rscu_pca_biplot`, `coa_biplot`, two-way hierarchically clustered `rscu_clustermap`, held-out confusion matrices, exact 59-codon `rscu_profiles` and `rscu_similarity_heatmap`, UpSet-style `codon_preference_upset`, `optimal_codon_volcano`, `composition_overview`, `metric_correlation_heatmap`, `evolutionary_diagnostics`, `dinucleotide_profiles`, `dinucleotide_heatmap`, frame-specific `positional_dinucleotides`, `metagene_ramp`, `sliding_cai`, `host_adaptation_landscape`, and 3-panel `optimization_summary` design trade-offs. `ETE3TreePlotter.tree_with_heatmap` aligns ML or dated phylogenies row-for-row with codon-usage trait matrices. `save` exports PNG, TIFF, PDF, or SVG.

## Phylogenetic and temporal API

`PhylogeneticAnalyzer` writes FASTA, aligns with MAFFT, trims with trimAL, and
infers an ML tree using IQ-TREE/ModelFinder with ultrafast bootstrap or
FastTree. External command arguments and result paths are returned in a
serializable `PhylogenyResult`. Setting `trim_required=True` is recommended for
publication workflows because it prevents silent use of an untrimmed alignment.

`TemporalAnalyzer.temporal_signal` performs a root-to-tip regression and can
search candidate roots in the style of a rapid TempEst diagnostic. The result
contains rate, fitted root date, R², p value, residuals, and the selected
outgroup. `date_tree` applies that deterministic strict-clock mapping while
anchoring observed tips to their collection dates. `lineage_through_time`
counts dated branches across a calendar grid. These methods do not implement a
relaxed clock, Bayesian posterior sampling, effective population size, or HPD
intervals and therefore must not be labeled as Bayesian skyline results.

`PhylogeneticComparator.robinson_foulds` prunes two trees to shared accessions
and reports raw and normalized unrooted Robinson-Foulds distance. This is useful
for quantifying whole-genome versus focus-gene topology discordance.

`ETE3TreePlotter` uses ETE3 for topology parsing, rooting, traversal, pruning,
and node metadata, then renders headlessly with Matplotlib. It provides ML tree,
time-tree, temporal-signal, and deterministic LTT figures as 600 dpi raster or
vector output without ETE3's optional Qt interface.

## High-level analysis API

```{eval-rst}
.. autoclass:: codonkit.analyzer.AnalysisConfig
   :members:

.. autoclass:: codonkit.analyzer.CodonAnalyzer
   :members:

.. autofunction:: codonkit.analyzer.analyzer_from_reference_files
```

## Sequence models and validation

```{eval-rst}
.. autoclass:: codonkit.models.SequenceRecord
   :members:

.. autoclass:: codonkit.models.ValidationConfig
   :members:

.. autoclass:: codonkit.models.ValidationReport
   :members:

.. autoclass:: codonkit.validation.SequenceValidator
   :members:

.. autoclass:: codonkit.parsers.SequenceParser
   :members:
```

## References and aggregation

```{eval-rst}
.. autoclass:: codonkit.references.ReferenceProfile
   :members:

.. autoclass:: codonkit.references.ReferenceManager
   :members:

.. autoclass:: codonkit.aggregation.CDSAggregator
   :members:

.. autoclass:: codonkit.aggregation.IsolateAnalysis
   :members:
```

## Comparative analysis and visualization

```{eval-rst}
.. autoclass:: codonkit.comparative.ComparativeAnalyzer
   :members:

.. autoclass:: codonkit.visualization.PlotManager
   :members:

.. autoclass:: codonkit.visualization.PublicationPlotManager
   :members:
```

## Phylogenetics and temporal analysis

```{eval-rst}
.. autoclass:: codonkit.phylogenetics.PhylogeneticAnalyzer
   :members:

.. autoclass:: codonkit.phylogenetics.TemporalAnalyzer
   :members:

.. autoclass:: codonkit.phylogenetics.PhylogeneticComparator
   :members:

.. autoclass:: codonkit.phylo_visualization.ETE3TreePlotter
   :members:
```

## Sequence design and reporting

```{eval-rst}
.. autoclass:: codonkit.optimizer.OptimizationConfig
   :members:

.. autoclass:: codonkit.optimizer.CodonOptimizer
   :members:

.. autoclass:: codonkit.reporting.ReportGenerator
   :members:
```
