# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import tomllib
from pathlib import Path

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

# Read metadata from source instead of the installed package, so the docs build doesn’t need to compile Rust
_root = Path(__file__).parent.parent
_project = tomllib.loads((_root / "pyproject.toml").read_text())["project"]
_cargo = tomllib.loads((_root / "Cargo.toml").read_text())["package"]

project = _project["name"]
author = ", ".join(a["name"] for a in _project["authors"])
copyright = f"2024, {author}"
release = _cargo["version"]

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "myst_parser",
    "sphinx.ext.autosummary",
]
source_suffix = [".rst", ".md"]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "alabaster"
# html_static_path = ["_static"]
