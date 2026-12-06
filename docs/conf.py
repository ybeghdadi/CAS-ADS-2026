"""Sphinx configuration for the CAS-ADS-2026 documentation."""

project = "CAS-ADS-2026"
author = "ybeghdadi"
copyright = "2026, ybeghdadi"
language = "en"

extensions = [
    "myst_parser",          # Markdown pages
    "autoapi.extension",    # API generated from source code, without importing it
    "sphinx.ext.napoleon",  # NumPy-style docstrings
    "sphinx.ext.viewcode",  # links to the source code
]

# sphinx-autoapi parses the code statically: no data and no modelling
# dependencies are needed to build the documentation.
autoapi_type = "python"
autoapi_dirs = ["../M3/src"]
autoapi_root = "api"
autoapi_add_toctree_entry = False
autoapi_options = ["members", "undoc-members", "show-module-summary"]
autoapi_keep_files = False

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "README.md"]

html_theme = "sphinx_rtd_theme"
html_title = "CAS-ADS-2026 documentation"
