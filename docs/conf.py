"""Sphinx configuration for the CodonKit documentation.

The configuration is shared by local documentation builds and Read the Docs.
It keeps the source guides in MyST Markdown while using Sphinx autodoc for the
public Python API.

:Created: July 22, 2026
:Updated: July 22, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from __future__ import annotations

from codonkit import __version__

project = "CodonKit"
author = "Naveen Duhan"
copyright = "2026, Naveen Duhan"
version = __version__
release = __version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

myst_enable_extensions = ["colon_fence", "deflist", "fieldlist"]
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_preserve_defaults = True
autoclass_content = "both"
autosummary_generate = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

html_theme = "sphinx_rtd_theme"
html_title = f"CodonKit {release} documentation"
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 4,
    "sticky_navigation": True,
}
html_context = {
    "display_github": True,
    "github_user": "navduhan",
    "github_repo": "CodonKit",
    "github_version": "main",
    "conf_py_path": "/docs/",
}
