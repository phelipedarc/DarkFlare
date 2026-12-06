"""Sphinx configuration for the DarkFlare documentation."""

import os
import sys

sys.path.insert(0, os.path.abspath(".."))
sys.path.insert(0, os.path.abspath("_ext"))

import darkflare  # noqa: E402
import dfdocs  # noqa: E402

project = "DarkFlare"
author = "Phelipe Darc"
copyright = "2026, Phelipe Darc"
release = darkflare.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "matplotlib.sphinxext.plot_directive",
    "dfdocs",
]

exclude_patterns = ["_build"]
templates_path = ["_templates"]
default_role = "code"

html_theme = "furo"
html_title = f"DarkFlare {release}"
html_logo = "_static/logo.png"
html_static_path = ["_static"]
html_css_files = ["darkflare.css"]
html_theme_options = {  # dark sidebar = logo background (median pixel, rgb 2,2,1)
    "dark_css_variables": {
        "color-sidebar-background": "#020201",
        "color-sidebar-background-border": "#1f1f1f",
        "color-sidebar-search-background": "#0d0d0d",
        "color-sidebar-search-background--focus": "#141414",
        "color-sidebar-item-background--hover": "#161616",
    },
}

autodoc_member_order = "bysource"
autodoc_typehints = "none"
autodoc_default_options = {"members": True, "show-inheritance": False}
napoleon_google_docstring = False
napoleon_numpy_docstring = True

plot_include_source = False
plot_html_show_source_link = False
plot_html_show_formats = True
plot_formats = [("png", 150), "pdf"]
plot_rcparams = dfdocs.STYLE
plot_pre_code = "import numpy as np\nimport astropy.units as u\nimport matplotlib.pyplot as plt\n"
