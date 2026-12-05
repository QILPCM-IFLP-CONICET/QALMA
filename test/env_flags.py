"""Boolean flags of the test suite, read from the environment."""

import os

#: Values (lowercase) that switch a flag off. Any other non-empty value
#: switches it on.
FALSE_VALUES = ("", "0", "false", "no", "off")


def env_flag(name: str, default: bool = False) -> bool:
    """Tell whether the environment variable ``name`` switches a flag on.

    ``0``, ``false``, ``no``, ``off`` (in any case) and the empty string switch
    it off, and any other value switches it on. If the variable is not set,
    return ``default``. Unlike ``bool(os.environ.get(name, 0))``, a value such
    as ``"0"`` does not count as true.
    """
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in FALSE_VALUES


#: ``QALMA_ALLTESTS``: run also the slower tests.
def all_tests_enabled() -> bool:
    """Tell whether ``QALMA_ALLTESTS`` asks for the slower tests."""
    return env_flag("QALMA_ALLTESTS")


#: ``QALMA_HEAVY_LOWLEVELTESTS``: run the heavy tests of the low level modules.
def heavy_lowlevel_tests_enabled() -> bool:
    """Tell whether ``QALMA_HEAVY_LOWLEVELTESTS`` asks for the heavy tests."""
    return env_flag("QALMA_HEAVY_LOWLEVELTESTS")
