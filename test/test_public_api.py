"""Tests of the public API: exports, lazy subpackages and the documented imports."""

import ast
import importlib
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

import qalma
from qalma import (
    build_system,
    graph_from_alps_xml,
    model_from_alps_xml,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent

PACKAGES = [
    "qalma",
    "qalma.alpsmodels",
    "qalma.correlations",
    "qalma.evolution",
    "qalma.gaussian",
    "qalma.geometry",
    "qalma.io",
    "qalma.meanfield",
    "qalma.model",
    "qalma.mps",
    "qalma.operators",
    "qalma.operators.states",
    "qalma.projections",
    "qalma.qutip_tools",
    "qalma.scalarprod",
    "qalma.utils",
]


@pytest.mark.parametrize("name", PACKAGES)
def test_all_names_exist_and_are_unique(name):
    """Every name of ``__all__`` is defined, and appears once."""
    module = importlib.import_module(name)
    names = list(module.__all__)
    assert len(names) == len(set(names)), "duplicates in __all__"
    missing = [item for item in names if not hasattr(module, item)]
    assert not missing


def test_top_level_constructors():
    """The constructors that the documentation uses are in ``qalma``."""
    for name in (
        "SystemDescriptor",
        "ModelDescriptor",
        "GraphDescriptor",
        "build_spin_chain",
        "build_system",
        "build_system_from_dims",
    ):
        assert name in qalma.__all__
        assert hasattr(qalma, name)
    assert qalma.build_spin_chain(2).dimensions == {"1[0]": 2, "1[1]": 2}


def test_optional_subpackages_are_loaded_on_demand():
    """``qalma.mps`` and ``qalma.gaussian`` work, but ``import qalma`` skips them."""
    code = (
        "import sys, qalma\n"
        "assert 'qalma.mps' not in sys.modules\n"
        "assert 'mps' in dir(qalma) and 'gaussian' in dir(qalma)\n"
        "assert qalma.mps.MPS.__name__ == 'MPS'\n"
        "assert 'qalma.mps' in sys.modules\n"
        "assert qalma.gaussian.BosonicGaussianSystem\n"
        "try:\n"
        "    qalma.not_a_subpackage\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('AttributeError expected')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


@pytest.mark.parametrize(
    "func, name, available",
    [
        (graph_from_alps_xml, "open chain", "open chain lattice"),
        (model_from_alps_xml, "spinn", "spin"),
    ],
)
def test_unknown_library_names_raise(func, name, available):
    """An unknown name is an error that lists the valid names, not ``None``."""
    with pytest.raises(ValueError, match=f"{name!r}.*{available}"):
        func(name=name)


def test_build_system_with_unknown_names_raises():
    """``build_system`` reports the unknown geometry or model."""
    with pytest.raises(ValueError, match="'open chain'"):
        build_system("open chain", "spin")
    with pytest.raises(ValueError, match="'spinn'"):
        build_system("chain lattice", "spinn")


@pytest.mark.parametrize("lattice", ["open chain lattice", "chain lattice"])
def test_lattice_parameters_default_to_the_xml_values(lattice):
    """The default ``a`` of the library is used to place the sites."""
    graph = graph_from_alps_xml(name=lattice, parms={"L": 4})
    explicit = graph_from_alps_xml(name=lattice, parms={"L": 4, "a": 1})
    assert len(graph.nodes) == 4
    assert set(graph.nodes) == set(explicit.nodes)
    for node in graph.nodes.values():
        assert np.asarray(node["coords"]).dtype.kind == "f"


def _documented_imports():
    files = list((ROOT / "docs").rglob("*.rst")) + [ROOT / "README.rst"]
    pattern = re.compile(
        r"^\s*(?:>>>\s*)?(from\s+qalma[\w.]*\s+import\s+(?:\([^)]*\)|[^\n]*))", re.M
    )
    found = []
    for path in files:
        text = path.read_text()
        for match in pattern.finditer(text):
            statement = re.sub(r"#.*", "", match.group(1).replace("\n", " "))
            line = text[: match.start()].count("\n") + 1
            found.append(pytest.param(statement, id=f"{path.name}:{line}"))
    return found


@pytest.mark.parametrize("statement", _documented_imports())
def test_documented_imports_exist(statement):
    """Every ``from qalma... import ...`` of the documentation works."""
    tree = ast.parse(statement)
    exec(compile(tree, "<docs>", "exec"), {})  # pylint: disable=exec-used
