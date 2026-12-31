"""The examples of the docstrings run and give the documented result."""

import doctest
import importlib
import pathlib

import pytest

import qalma

PACKAGE_PATH = pathlib.Path(qalma.__file__).parent

#: Modules whose docstrings have examples (``>>>``).
MODULES_WITH_EXAMPLES = [
    "qalma.meanfield.symmetry_breaking",
    "qalma.meanfield.variational",
    "qalma.operators.pauli",
    "qalma.operators.quadratic.build",
    "qalma.operators.states.basic",
    "qalma.projections.invariants",
    "qalma.projections.symmetries",
    "qalma.spa.state",
    "qalma.tomography",
    "qalma.utils.convexfit",
    "qalma.utils.inout",
    "qalma.utils.visualization",
]


def _modules_with_examples_in_source():
    names = []
    for path in sorted(PACKAGE_PATH.rglob("*.py")):
        if ">>> " in path.read_text(encoding="utf-8"):
            relative = path.relative_to(PACKAGE_PATH).with_suffix("")
            names.append(".".join(("qalma",) + relative.parts))
    return names


def test_all_the_modules_with_examples_are_checked():
    """A module with examples that is not in the list would not be tested."""
    assert sorted(_modules_with_examples_in_source()) == sorted(MODULES_WITH_EXAMPLES)


@pytest.mark.parametrize("module_name", MODULES_WITH_EXAMPLES)
def test_docstring_examples(module_name):
    """Run the examples of the docstrings of a module."""
    module = importlib.import_module(module_name)
    result = doctest.testmod(
        module, optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
    )
    assert result.attempted > 0
    assert result.failed == 0
