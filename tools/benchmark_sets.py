"""The sets of benchmarks, as defined in the ``Makefile``.

The ``Makefile`` is the only place that lists them: ``BENCHMARK_SETS`` has the
names of the sets that ``make benchmark`` runs, and ``BENCHMARK_FILES_<set>``
the test file of each set (the set ``dense`` has a file but is not in
``BENCHMARK_SETS``, because it has its own target). The tools that read the
saved results use this module instead of keeping their own lists.
"""

import pathlib
import re

MAKEFILE = pathlib.Path(__file__).resolve().parents[1] / "Makefile"


def read_sets(makefile: pathlib.Path = MAKEFILE) -> dict:
    """Return ``{set name: test file}``, in the order of the ``Makefile``.

    The sets of ``BENCHMARK_SETS`` come first, in its order, followed by the
    other sets that have a ``BENCHMARK_FILES_<set>`` (``dense``).
    """
    text = makefile.read_text(encoding="utf-8")
    listed = re.search(r"^BENCHMARK_SETS\s*[:?]?=\s*(.*)$", text, re.MULTILINE)
    if listed is None:
        raise ValueError(f"{makefile} does not define BENCHMARK_SETS")
    files = dict(
        re.findall(r"^BENCHMARK_FILES_(\w+)\s*[:?]?=\s*(\S.*?)\s*$", text, re.MULTILINE)
    )
    names = listed.group(1).split()
    missing = [name for name in names if name not in files]
    if missing:
        raise ValueError(f"No BENCHMARK_FILES_<set> in {makefile} for {missing}")
    names += [name for name in files if name not in names]
    return {name: files[name] for name in names}


def benchmark_sets() -> list:
    """Return the names of all the sets."""
    return list(read_sets())
