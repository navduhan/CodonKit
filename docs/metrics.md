# Metric definitions and implementation notes

## Reference-dependent adaptation

For each synonymous codon `i`, relative adaptiveness is `w_i = f_i / max(f_j)` within its amino-acid family. CodonKit computes CAI as `exp(mean(log(w_i)))`. This is numerically stable for long sequences. RCDI follows Puigbò et al. (2010), comparing observed within-family relative synonymous codon frequencies against host within-family synonymous frequencies weighted by query codon counts (`sum((C_ifa / C_ifh) * N_i / N)`), so values near 1 indicate synonymous usage matching the host independently of amino-acid composition. tAI uses the same geometric-mean engine with user-supplied tRNA availability weights.

Simulated CAI samples synonymous codons while exactly preserving the query amino-acid composition. Its seed and simulation count are recorded. The returned interval is an empirical 2.5–97.5 percentile interval, not a parametric confidence interval for expression.

## Intrinsic usage and protein properties

RSCU is observed usage divided by equal synonymous expectation. ENC uses corrected within-family homozygosity summed across all degeneracy classes of the active NCBI genetic code and bounded between the number of sense amino-acid families and the number of sense codons (20–61 under standard genetic code 1). CodonKit also computes Novembre's background-corrected ENC (`enc_novembre`, $N'_c$), Sun et al.'s (2013) pseudocount-weighted small-sample ENC (`enc_sun`, splitting six-fold families by 5' dinucleotide into two-fold and four-fold subfamilies and weighting by observed subfamily counts), and normalized departure below Wright's GC3s expectation (`delta_enc`). FOP is the fraction of eligible synonymous positions occupied by reference-optimal codons, CBI corrects optimal-codon observations for equal synonymous expectation, and ICDI summarizes normalized deviation from equal synonymous usage. Protein physico-chemical covariates include Kyte–Doolittle `gravy` hydropathicity and `aromaticity` (Phe+Tyr+Trp fraction).

## Reference-dependent tAI wobble weights and metagene ramps

`AdaptationMetrics.tai_weights_from_trna_counts` derives 61-codon relative adaptiveness weights directly from GtRNAdb or tRNAscan-SE anticodon gene copy numbers using dos Reis et al. (2004) Crick/Inosine wobble $s_{ij}$ penalties (`eukaryote` or `bacteria`), assigning the geometric mean of nonzero weights to unrepresented codons. `metagene_profile` summarizes 5'→3' positional CAI or GC3 ramps across gene cohorts with bootstrap intervals.

## Positional dinucleotides, shuffling nulls, and dN/dS

Alongside whole-CDS dinucleotide O/E ratios, `CompositionMetrics.positional_dinucleotide_odds` separates internal codon positions (`pos12`, `pos23`) from cross-codon junctions (`pos31`), and `synonymous_dinucleotide_null` performs seeded synonymous codon permutations (with optional exact RSCU preservation) to estimate empirical $Z$-scores and $P$-values for dinucleotide suppression or enrichment. `EvolutionaryMetrics` also provides pure-Python Nei–Gojobori (1986) pairwise and sliding-window synonymous ($d_S$), nonsynonymous ($d_N$), and $\omega = d_N/d_S$ calculations on codon-aligned sequences using classical `syn / 3` site normalization (`stop_in_sites=True` by default, with an optional stop-excluded site denominator via `stop_in_sites=False`) and intermediate stop-pathway exclusion.

## Composition and pairs

GC is calculated after removing ambiguous symbols; GC1/2/3 and AT1/2/3 use the selected reading frame. GC3s is the GC fraction at third positions of multi-codon amino-acid families; methionine, tryptophan, stops, and ambiguous codons are excluded. The package reports observed/expected ratios for all 16 dinucleotides, calculated as observed pair frequency divided by the product of marginal nucleotide frequencies. A ratio is marked undefined when either marginal frequency is zero. Default classification thresholds are greater than 1.25 for overrepresentation and less than 0.78 for underrepresentation. Codon-pair scores are natural-log observed/expected ratios under independent codon sampling.

For genome-wide CDS aggregation, mono-, dinucleotide-, trinucleotide-, and codon-pair counts are accumulated inside each CDS. Artificial words spanning two adjacent genes are never counted.

## Host comparison

Host comparison reports multiple metrics because no single statistic fully characterizes similarity. The exact SiD calculation uses RSCU values for 59 degenerate sense codons, excluding stops, methionine, and tryptophan. It reports cosine similarity `R` and distance `D(A,B) = (1 - R) / 2`. The composite score is the bounded mean of CAI, global codon-frequency cosine similarity, rescaled Pearson correlation, and one minus Jensen-Shannon divergence. Raw components should always be inspected.

## Evolutionary diagnostics

Expected ENC follows Wright's GC3 mutation-only curve. Neutrality regression models GC12 against GC3. PR2 coordinates are A3/(A3+T3) and G3/(G3+C3). These descriptive diagnostics do not identify a causal evolutionary mechanism by themselves.
