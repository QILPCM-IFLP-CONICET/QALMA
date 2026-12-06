import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(".."))

# -- Project information -----------------------------------------------------

project = "QALMA"
copyright = "2025–2026, QILPCM-IFLP-CONICET"
author = "QILPCM-IFLP-CONICET"
# The version is read from the package (qalma/version.py).
from qalma.version import __version__ as release  # noqa: E402

version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.todo",
    "sphinx.ext.githubpages",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "nbsphinx",
    "myst_parser",
    "sphinx.ext.extlinks",
    "sphinx.ext.imgconverter",  # Automatically handles image format conversions
    "sphinxcontrib.bibtex",  # Bibliography, from docs/references.bib
]

# Single bibliography shared with the companion paper.
bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "unsrt"
bibtex_reference_style = "author_year"

extlinks = {
    "doi": ("https://doi.org", "DOI:%s"),
}

templates_path = ["_templates"]
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"] if os.path.isdir("_static") else []
html_logo = "logo.svg"
html_theme_options = {
    "logo_only": False,
    "navigation_depth": 4,
    "collapse_navigation": False,
    "sticky_navigation": True,
}


# -- Autodoc -----------------------------------------------------------------

autoclass_content = "both"
autodoc_member_order = "bysource"
autodoc_typehints = "description"
add_module_names = False

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "imported-members": False,
}

# -- Napoleon (NumPy docstrings) ---------------------------------------------

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_ivar = True  # "Attributes" sections as :ivar:, so they do not duplicate the attributes that autodoc documents
napoleon_use_rtype = True
napoleon_preprocess_types = True
# Bare class names used as parameter types in NumPy docstrings. Without an
# alias they are resolved relative to the documented module and the link is
# lost when the class is defined in another module.
napoleon_type_aliases = {
    "GibbsDensityOperator": "~qalma.operators.states.gibbs.GibbsDensityOperator",
    "GibbsProductDensityOperator": (
        "~qalma.operators.states.gibbs.GibbsProductDensityOperator"
    ),
    "ProductDensityOperator": (
        "~qalma.operators.states.product.ProductDensityOperator"
    ),
}

# -- Autosummary -------------------------------------------------------------

autosummary_generate = True

# -- Todo --------------------------------------------------------------------

todo_include_todos = True

# -- Intersphinx -------------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "qutip": ("https://qutip.readthedocs.io/en/stable/", None),
}

# -- nbsphinx ----------------------------------------------------------------

# "auto" executes the notebooks that are stored without outputs, and renders
# the ones stored with outputs as they are. Keep the notebooks without
# outputs unless they are too slow to run in every build; the CI
# ("notebooks" job in check_documentation.yml) executes all of them anyway.
nbsphinx_execute = "auto"
nbsphinx_allow_errors = False
# Seconds per cell; a cell that takes longer fails the build.
nbsphinx_timeout = 600

# -- MathJax -----------------------------------------------------------------

mathjax3_config = {
    "tex": {
        "macros": {
            "ket": [r"\left|#1\right\rangle", 1],
            "bra": [r"\left\langle#1\right|", 1],
            "tr": r"\mathrm{Tr}",
            "expect": [r"\left\langle#1\right\rangle", 1],
        }
    }
}


# Register ipython3 as an alias for ipython so nbsphinx notebooks render correctly
from pygments.lexers import get_lexer_by_name  # noqa: E402
from sphinx.highlighting import lexers  # noqa: E402

try:
    lexers["ipython3"] = get_lexer_by_name("ipython")
except Exception:
    pass

# SyntaxWarning from LaTeX strings in notebook cell outputs (Python 3.12+)
warnings.filterwarnings(
    "ignore",
    message=".*invalid escape sequence.*",
    category=SyntaxWarning,
)
