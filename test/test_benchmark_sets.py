"""Tests of the sets of benchmarks defined in the ``Makefile``."""

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "benchmark_sets.py"


@pytest.fixture(name="sets_module", scope="module")
def fixture_sets_module():
    """The module of the tool."""
    spec = importlib.util.spec_from_file_location("benchmark_sets", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_files_of_the_sets_exist(sets_module):
    """Each set has a test file."""
    for name, filename in sets_module.read_sets().items():
        assert (ROOT / filename).is_file(), f"{name}: {filename} does not exist"


def test_every_benchmark_module_is_a_set(sets_module):
    """A module ``test/<subject>/test_*_benchmarks.py`` that is not in the
    ``Makefile`` would be left out of ``make benchmark``, of the comparisons and
    of the references. (The modules directly in ``test`` are tests of the tools.)"""
    registered = {ROOT / filename for filename in sets_module.read_sets().values()}
    found = set((ROOT / "test").glob("*/test_*_benchmarks.py"))
    assert found == registered


def test_dense_is_the_last_set(sets_module):
    """The sets of ``BENCHMARK_SETS`` come first, and then ``dense``, which has
    its own target."""
    names = sets_module.benchmark_sets()
    assert names[-1] == "dense"
    assert len(names) == len(set(names))


def test_a_set_without_file_is_an_error(sets_module, tmp_path):
    """The ``Makefile`` has to define the file of each set."""
    makefile = tmp_path / "Makefile"
    makefile.write_text("BENCHMARK_SETS = a b\nBENCHMARK_FILES_a = test_a.py\n")
    with pytest.raises(ValueError, match="'b'"):
        sets_module.read_sets(makefile)
