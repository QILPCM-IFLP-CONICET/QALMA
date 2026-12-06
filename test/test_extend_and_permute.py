"""Tests for ``extend_and_permute`` and its use in ``BlockOperator.to_qutip``."""

import itertools

import numpy as np
import pytest
import qutip

from qalma.model import build_system_from_dims
from qalma.operators import BlockOperator
from qalma.qutip_tools import tools
from qalma.qutip_tools.tools import extend_and_permute


def _reference(operator, prefactor, identities, shuffle):
    result = operator * prefactor
    if identities:
        result = qutip.tensor(result, *identities)
    if shuffle is not None:
        result = result.permute(shuffle)
    return result


def _random_operator(dims, hermitian, seed, dtype):
    rng = np.random.default_rng(seed)
    dim = int(np.prod(dims))
    mat = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    if hermitian:
        mat = mat + mat.conj().T
    return qutip.Qobj(mat, dims=[list(dims), list(dims)]).to(dtype)


@pytest.mark.parametrize("dtype", ["CSR", "Dense"])
@pytest.mark.parametrize("hermitian", [True, False])
@pytest.mark.parametrize("prefactor", [1, 2.5, -0.5j, 1 + 2j])
@pytest.mark.parametrize("dims, extra", [((2, 3), (2,)), ((3,), (2, 4)), ((2, 2), ())])
def test_matches_tensor_and_permute(dtype, hermitian, prefactor, dims, extra):
    operator = _random_operator(dims, hermitian, 1, dtype)
    identities = [qutip.qeye(d) for d in extra]
    n_sites = len(dims) + len(extra)
    for shuffle in [None] + [list(p) for p in itertools.permutations(range(n_sites))]:
        got = extend_and_permute(operator, prefactor, identities, shuffle)
        want = _reference(operator, prefactor, identities, shuffle)
        assert got.dims == want.dims
        assert type(got.data) is type(want.data)
        assert np.array_equal(got.full(), want.full())
        assert got.isherm == want.isherm


def test_non_operators_use_the_generic_path():
    ket = qutip.basis(3, 1)
    assert extend_and_permute(ket, 2, (), None) == ket * 2


def _old_to_qutip(bop, block):
    """The implementation of ``BlockOperator.to_qutip`` with tensor/permute."""
    index = dict(bop.site_names)
    system = bop.system
    out = [site for site in block if site not in index]
    result = bop.operator * bop.prefactor
    for pos, site in enumerate(out):
        index[site] = len(bop.site_names) + pos
    result = qutip.tensor(result, *(system.sites[s]["identity"] for s in out))
    full = tuple(block) + tuple(s for s in bop.site_names if s not in block)
    return result.permute([index[s] for s in full])


@pytest.mark.parametrize("prefactor", [1, 0.3, 1 - 2j])
def test_block_to_qutip_matches_the_old_path_without_it(monkeypatch, prefactor):
    system = build_system_from_dims({"a": 2, "b": 3, "c": 2, "d": 2})
    op = qutip.tensor(qutip.sigmax(), qutip.num(3))
    bop = BlockOperator(op, system, names={"c": 0, "b": 1}, prefactor=prefactor)
    blocks = [("a", "b", "c"), ("c", "d", "b"), ("d", "a", "b", "c")]
    wanted = [_old_to_qutip(bop, block) for block in blocks]

    def forbidden(*args, **kwargs):
        raise AssertionError("generic qutip path used")

    monkeypatch.setattr(tools, "_qutip_tensor", forbidden)
    monkeypatch.setattr(qutip.Qobj, "permute", forbidden)
    monkeypatch.setattr(qutip, "tensor", forbidden)
    for block, want in zip(blocks, wanted):
        got = bop.to_qutip(block)
        assert got.dims == want.dims
        assert np.array_equal(got.full(), want.full())
