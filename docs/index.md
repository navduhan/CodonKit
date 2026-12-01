# CodonKit

CodonKit is a Python package for validated coding-sequence analysis, codon-usage and host-adaptation metrics, comparative statistics, evolutionary diagnostics, phylogenetic context, reproducible reporting, and constrained synonymous sequence design.

```{image} assets/codonkit_graphical_abstract.png
:alt: CodonKit workflow from validated coding sequences through four analytical lenses to auditable molecular-evolution evidence
:align: center
:width: 100%
```

CodonKit treats codon-usage similarity as descriptive evidence rather than direct proof of expression, replication, virulence, host switching, transmission, or biological fitness. Analyses retain validation decisions, reference provenance, software versions, and deterministic seeds where applicable.

## Installation

Install the dependency-free analysis core and command-line interface from PyPI:

```bash
python -m pip install CodonKit
```

Install all optional Python dependencies with:

```bash
python -m pip install "CodonKit[all]"
```

For development, clone the repository and use an editable installation:

```bash
git clone https://github.com/navduhan/CodonKit.git
cd CodonKit
python -m pip install --editable ".[dev,all]"
```

Phylogenetic workflows also require MAFFT, trimAL, IQ-TREE or FastTree. The supplied `environment.yml` installs these external programs together with CodonKit.

```{toctree}
:maxdepth: 2
:caption: User guide

getting_started
input_validation
metrics
interpretation
cli
```

```{toctree}
:maxdepth: 2
:caption: Developer reference

api
```

## Project information

- **Author:** Naveen Duhan
- **Version:** 1.0.0
- **License:** MIT
- **PyPI:** [pypi.org/project/CodonKit](https://pypi.org/project/CodonKit/)
- **Source code:** [github.com/navduhan/CodonKit](https://github.com/navduhan/CodonKit)
- **Issue tracker:** [GitHub Issues](https://github.com/navduhan/CodonKit/issues)
