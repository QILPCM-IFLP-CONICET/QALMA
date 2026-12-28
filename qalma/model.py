"""System Descriptors.

A ``SystemDescriptor`` contains all the information relative to the
system to be simulated.

``SystemDescriptor``s can be generated from information in ALPS xml file
libraries by means of ``build_system``.

An alternative is just to build the system through
``build_system_from_dims`` which takes as argument a  dictionary,
specifying the names of the system sites as keys, and their
corresponding dimensions as values.

``build_spin_chain`` is a short-cut to build a spin chain lattice.
"""

import copy
import itertools
import logging
import pickle
import re
import warnings
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import qutip  # type: ignore[import-untyped]

from qalma._ewald import EwaldSummation
from qalma._site_order import graph_weights, natural_sort, optimal_order
from qalma.alpsmodels import ModelDescriptor, qutip_model_from_dims
from qalma.geometry import GraphDescriptor
from qalma.settings import LATTICE_LIB_FILE, MODEL_LIB_FILE
from qalma.utils import eval_expr, replace_variable_type

logger = logging.getLogger(__name__)
logging.captureWarnings(True)

__all__ = [
    "FermionicSignWarning",
    "SystemDescriptor",
    "build_spin_chain",
    "build_system",
    "build_system_from_dims",
]


def _reduce_parameters(parms: dict) -> dict:
    """Evaluate the parameters that can be evaluated without any operator.

    ``eval_expr`` re-evaluates every parameter of the dictionary on each call.
    When the same parameters are used for all the edges (or sites, or loops) of
    a type, reducing them once avoids repeating that work for each one. The
    parameters that cannot be evaluated yet (because they depend on operators)
    are kept as they are.
    """
    reduced = dict(parms)
    pending = [key for key, val in reduced.items() if isinstance(val, str)]
    while pending:
        remaining = []
        for key in pending:
            value = eval_expr(reduced[key], reduced)
            if value is None or isinstance(value, str):
                remaining.append(key)
            else:
                reduced[key] = value
        if len(remaining) == len(pending):
            break
        pending = remaining
    return reduced


# Names with a fixed meaning in the expressions of the pair terms.
_RESERVED_NAMES = frozenset(
    ("r", "dx", "dy", "dz", "nx", "ny", "nz", "e", "pi", "type", "coords")
)


def _period_vectors(graph: GraphDescriptor) -> np.ndarray:
    """Translations, as rows of 3D vectors, that leave a periodic graph invariant."""
    lattice = graph.lattice
    periods = []
    if lattice is not None:
        if "boundary" not in lattice:
            raise ValueError(
                "The graph does not record its boundary conditions: build it again."
            )
        for vector, extent, boundary in zip(
            lattice.get("basis", ()), lattice["extents"], lattice["boundary"]
        ):
            if boundary == "periodic":
                period = np.zeros(3)
                period[: len(vector)] = vector
                periods.append(extent * period)
        if len(periods) != lattice["boundary"].count("periodic"):
            raise ValueError("The periodic directions of the lattice have no basis.")
    return np.array(periods).reshape(-1, 3)


def _minimal_images(delta: np.ndarray, periods: np.ndarray) -> List[np.ndarray]:
    """The shortest displacements among ``delta`` plus integer combinations of periods.

    There is more than one when several periodic images are at the same distance.
    """
    if not periods.size:
        return [delta]
    dual = np.linalg.pinv(periods)
    delta = delta - np.round(delta @ dual) @ periods
    # An image n not longer than delta satisfies |n . periods| <= 2 |delta|,
    # which bounds each component of n, also for oblique cells.
    bounds = np.floor(
        2 * np.linalg.norm(delta) * np.linalg.norm(dual, axis=0) + 1e-8
    ).astype(int)
    images = [
        delta + np.array(shift) @ periods
        for shift in itertools.product(*(range(-b, b + 1) for b in bounds))
    ]
    lengths = [np.linalg.norm(image) for image in images]
    limit = min(lengths) * (1 + 1e-8)
    return [image for image, length in zip(images, lengths) if length <= limit]


def _site_positions(graph: GraphDescriptor) -> Dict[str, np.ndarray]:
    """Positions of the sites as 3D vectors, to evaluate long-range terms."""
    positions = {}
    for name, attr in graph.nodes.items():
        coords = attr.get("coords")
        if coords is None or attr.get("generated_coords"):
            raise ValueError(
                f"The position of the site {name} is not defined: give coordinates "
                "to the vertices of the graph."
            )
        position = np.zeros(3)
        position[: len(coords)] = coords
        positions[name] = position
    return positions


class FermionicSignWarning(UserWarning):
    """Warn that a model with fermionic operators is treated as bosonic.

    When every site of the system is a single fermionic mode (a two-level
    site with a fermionic quantum number), the operators are built through
    the Jordan-Wigner transformation :cite:p:`JordanWigner1928,Lieb.1961`
    and the signs are exact. Otherwise
    (e.g. sites with two spin species, or models that mix fermionic and
    non-fermionic sites), operators acting on different sites are assumed
    to commute: the signs coming from the anticommutation of fermionic
    operators are not implemented. Results are then only correct when
    those signs cancel out (e.g. nearest-neighbour hopping of a single
    species on an open chain).
    """


def _split_site(site_basis: dict, binary_as_qubits: bool) -> Optional[dict]:
    """Split the local space of a site into qubits and a rest.

    The qubits are the fermionic quantum numbers (and, if
    ``binary_as_qubits``, also the non-fermionic ones that take two
    consecutive values). The rest is given by the remaining quantum numbers
    that are not functions of the ones already chosen; it becomes a single
    subsite of arbitrary dimension. The local basis of the site must be a
    subset of the product (qubits) x (rest): if it is a proper subset, the
    site is *constrained* (e.g. the t-J basis, where the spin of an empty
    site is fixed).

    Returns a dict with the keys

    ``qubits``
        list of ``(qn_name, position, lower_value, fermionic)``,
    ``rest``
        list of ``(qn_name, position)``,
    ``rest_values``
        the distinct values of the ``rest`` quantum numbers, in order of
        appearance in the local basis (the basis of the rest subsite),
    ``constrained``
        whether the local basis is a proper subset of the product,

    or ``None`` if a fermionic quantum number does not take two consecutive
    values, or if the quantum numbers are not available.
    """
    qns = site_basis.get("qn", None)
    qn_index = site_basis.get("qn_index", None)
    states = site_basis.get("localstates", None)
    if not qns or qn_index is None or not states:
        return None
    ordered = sorted(qn_index.items(), key=lambda item: item[1])
    chosen: List[int] = []
    n_distinct = 1

    def count(positions):
        """Number of distinct values taken by the quantum numbers at ``positions``."""
        return len({tuple(state[p] for p in positions) for state in states})

    def binary_values(position):
        """Values at ``position`` if they are two consecutive numbers, else ``None``."""
        values = sorted({state[position] for state in states})
        if len(values) == 2 and abs(values[1] - values[0] - 1) < 1e-10:
            return values
        return None

    qubits = []
    for qn_name, position in ordered:
        if not qns.get(qn_name, {}).get("fermionic", False):
            continue
        values = binary_values(position)
        if values is None:
            return None
        new_count = count(chosen + [position])
        if new_count == n_distinct:
            continue  # a function of the ones already chosen
        qubits.append((qn_name, position, values[0], True))
        chosen.append(position)
        n_distinct = new_count
    if binary_as_qubits:
        for qn_name, position in ordered:
            if position in chosen or binary_values(position) is None:
                continue
            new_count = count(chosen + [position])
            if new_count > n_distinct:
                qubits.append((qn_name, position, binary_values(position)[0], False))
                chosen.append(position)
                n_distinct = new_count
    rest = []
    for qn_name, position in ordered:
        if position in chosen:
            continue
        new_count = count(chosen + [position])
        if new_count > n_distinct:
            rest.append((qn_name, position))
            chosen.append(position)
            n_distinct = new_count
    if n_distinct != len(states):
        return None
    rest_values: List[tuple] = []
    for state in states:
        value = tuple(state[p] for _, p in rest)
        if value not in rest_values:
            rest_values.append(value)
    return {
        "qubits": qubits,
        "rest": rest,
        "rest_values": rest_values if rest else [()],
        "constrained": 2 ** len(qubits) * max(1, len(rest_values)) > len(states),
    }


def _qubit_layout(physical_sites: dict, qubit_split: Optional[bool]) -> Optional[dict]:
    """Decide whether the sites are split into subsites, and how.

    Returns ``None`` if the sites keep their own local spaces. Otherwise
    returns a mapping ``node -> split``, with ``split`` as returned by
    :func:`_split_site` plus the key ``names`` (the names of the subsites:
    the qubits, then the rest) and ``whole`` (``True`` if the node is not
    split at all, i.e. it has no qubits).

    With ``qubit_split=None`` the split is used when the model has
    fermionic quantum numbers and the fermionic quantum numbers of every
    site take two values. With ``qubit_split=True``, every two-level
    quantum number becomes a qubit, and every site must be a product of
    them.
    """
    if qubit_split is False or not physical_sites:
        return None
    layout = {}
    has_fermions = False
    for node, site_basis in physical_sites.items():
        split = _split_site(site_basis, binary_as_qubits=bool(qubit_split))
        if qubit_split and (split is None or split["rest"] or split["constrained"]):
            raise ValueError(
                f"the local space of site {node} is not a product of two-level "
                "quantum numbers, and cannot be split into qubits."
            )
        if split is None:
            return None
        n_subsites = len(split["qubits"]) + (1 if split["rest"] else 0)
        if n_subsites == 1:
            names = [node]
        else:
            names = [f"{node}:{qn_name}" for qn_name, *_ in split["qubits"]]
            if split["rest"]:
                names.append(
                    f"{node}:" + "+".join(qn_name for qn_name, _ in split["rest"])
                )
        split["names"] = names
        split["whole"] = not split["qubits"]
        layout[node] = split
        has_fermions = has_fermions or any(q[3] for q in split["qubits"])
    if qubit_split is None and not has_fermions:
        return None
    return layout


def _qubit_site_basis(qn_name, lower, fermionic, parent_basis) -> dict:
    """Local basis descriptor of the qubit of ``qn_name`` in sites of ``parent_basis``.

    The same descriptor is shared by the qubits of all the sites with the
    same local basis, as the local bases of the model are shared by the
    sites of the same type. It has no reference to the node it belongs to:
    that is ``SystemDescriptor.qubit_parent``.
    """
    identity = qutip.qeye(2)
    return {
        "name": f"{parent_basis.get('name', '')}:{qn_name}",
        "qn": {qn_name: {"min": lower, "max": lower + 1, "fermionic": fermionic}},
        "qn_index": {qn_name: 0},
        "dimension": 2,
        "identity": identity,
        "operators": {"identity": identity},
        "parms": parent_basis.get("parms", {}),
        "localstates": [(lower,), (lower + 1,)],
        # marks the descriptor as the one of a qubit of a split site
        "qubit_of": qn_name,
        "fermionic": fermionic,
        # parity of the first basis state, (-1)**lower, for fermionic qubits
        "parity0": (-1.0) ** (int(round(lower)) % 2) if fermionic else 1.0,
    }


def _rest_site_basis(rest, rest_values, parent_basis) -> dict:
    """Local basis descriptor of the non-fermionic rest of a split site."""
    dimension = len(rest_values)
    identity = qutip.qeye(dimension)
    names = tuple(qn_name for qn_name, _ in rest)
    return {
        "name": f"{parent_basis.get('name', '')}:" + "+".join(names),
        "qn": {
            qn_name: {
                "min": min(v[k] for v in rest_values),
                "max": max(v[k] for v in rest_values),
                "fermionic": False,
            }
            for k, qn_name in enumerate(names)
        },
        "qn_index": {qn_name: k for k, qn_name in enumerate(names)},
        "dimension": dimension,
        "identity": identity,
        "operators": {"identity": identity},
        "parms": parent_basis.get("parms", {}),
        "localstates": list(rest_values),
        # marks the descriptor as the one of the rest of a split site
        "rest_of": names,
        "fermionic": False,
        "parity0": 1.0,
    }


class _ReadOnlyParameters(dict):
    """The parameters of a system: a ``dict`` that cannot be modified.

    The operators that a system builds (and caches) depend on its parameters,
    so changing them in place would leave stale operators in the caches and
    operators that report a system whose parameters are not the ones they were
    built with. To work with other values, use
    :meth:`SystemDescriptor.with_parms`.

    ``copy()`` returns an ordinary, modifiable ``dict``.
    """

    def _read_only(self, *args, **kwargs):
        raise TypeError(
            "The parameters of a SystemDescriptor are read-only. "
            "Use ``system.with_parms(...)`` to get a system with other values."
        )

    __setitem__ = __delitem__ = __ior__ = _read_only
    clear = pop = popitem = setdefault = update = _read_only

    def __reduce__(self):
        # The default reduction of a ``dict`` subclass fills it with
        # ``__setitem__``.
        return (_ReadOnlyParameters, (dict(self),))


class _GlobalOperators(dict):
    """Cache of the global operators of a system, which loads them on demand.

    The system evaluates a global operator the first time that it is
    requested through :meth:`SystemDescriptor.global_operator`, and keeps it
    here. Reading the cache as a whole (looking up a key, iterating, taking its
    length) first evaluates all the global operators of the model, as the
    system did when it was built. The system itself reads and writes the
    cache with :meth:`dict.get` and ``dict.__setitem__``, which do not.
    """

    def __init__(self, loader):
        super().__init__()
        self._loader = loader

    def _load(self):
        loader, self._loader = self._loader, None
        if loader is not None:
            loader()

    def __getitem__(self, key):
        self._load()
        return super().__getitem__(key)

    def __contains__(self, key):
        self._load()
        return super().__contains__(key)

    def __iter__(self):
        self._load()
        return super().__iter__()

    def __len__(self):
        self._load()
        return super().__len__()

    def get(self, key, default=None):
        """Return the value of ``key``, after loading all the operators."""
        self._load()
        return super().get(key, default)

    def keys(self):
        """Return the names of all the operators."""
        self._load()
        return super().keys()

    def values(self):
        """Return all the operators."""
        self._load()
        return super().values()

    def items(self):
        """Return the names and the operators."""
        self._load()
        return super().items()


class SystemDescriptor:
    """System Descriptor class.

    A SystemDescriptor represents a quantum system as a collection of
    Hilbert spaces associated to the nodes of a graph or lattice, and a
    set of parameters defining a Hamiltonian operator.
    """

    _subsystems_cache: dict
    # Jordan-Wigner string of each qubit, as (code, sign); built on demand.
    _jw_strings: Optional[Dict[str, Tuple[int, float]]]
    # Order of the sites of the system a subsystem was taken from.
    _root_order: Tuple[str, ...]
    dimensions: dict
    name: str
    sites: dict
    spec: dict
    operators: dict

    def __init__(
        self,
        graph: GraphDescriptor,
        model: ModelDescriptor,
        parms: Optional[dict] = None,
        sites=None,
        _load_operators=True,
        qubit_split: Optional[bool] = None,
    ):
        """Build a system from a graph and a model.

        Parameters
        ----------
        graph, model, parms :
            Geometry, model and parameters.
        sites : dict, optional
            Local spaces, overriding the ones derived from ``graph`` (used
            internally by ``union`` and ``subsystem``).
        qubit_split : bool or None
            Whether to represent each site by one qubit per two-level
            quantum number, with fermionic modes mapped to Pauli strings
            through the Jordan-Wigner transformation. ``None`` (default)
            does it when the model has fermionic quantum numbers and every
            site can be split; ``True`` forces it (raising ``ValueError`` if
            some site cannot be split); ``False`` disables it.
        """
        if parms is None:
            parms = {}
        if model:
            model_parms = model.parms.copy()
            model_parms.update(parms)
            parms = model_parms

        self.spec = {
            "graph": graph,
            "model": model,
            "parms": _ReadOnlyParameters(parms),
        }
        self.name = f"{self.spec['model'].name} on {self.spec['graph'].name}"
        site_basis = model.site_basis
        try:
            physical_sites = {
                node: site_basis[attr["type"]] for node, attr in graph.nodes.items()
            }
        except KeyError as ex:
            if not sites:
                raise ValueError(
                    (
                        f"Model <<{model.name}>> does not provide the specification "
                        f"for site of type <<{ex.args[0]}>> used in nodes of <<{graph.name}>>."
                    )
                ) from ex
            physical_sites = {}
        given_split = bool(sites) and any(
            "qubit_of" in basis or "rest_of" in basis for basis in sites.values()
        )
        if sites and not given_split:
            physical_sites = sites
        self.qubit_split = qubit_split
        self.physical_sites = physical_sites
        layout = _qubit_layout(physical_sites, qubit_split)
        # When the sites are split, every fermionic quantum number of every
        # site becomes a qubit, and the rest of the quantum numbers of the
        # site a single subsite. The subsites are ordered as the nodes and,
        # inside each node, as the quantum numbers (qubits first). Fermionic
        # modes are mapped to Pauli strings through the Jordan-Wigner
        # transformation in that order.
        self.qubit_representation = layout is not None
        self._site_splits = layout or {}
        if layout is None:
            self.sites = sites if sites else physical_sites
            self.site_qubits = {node: (node,) for node in self.sites}
        else:
            shared: Dict[Tuple[int, str], dict] = {}
            split_sites = {}
            for node, split in layout.items():
                parent_basis = physical_sites[node]
                if split["whole"]:
                    split_sites[node] = parent_basis
                    continue
                for name, (qn_name, _, lower, fermionic) in zip(
                    split["names"], split["qubits"]
                ):
                    key = (id(parent_basis), qn_name)
                    if key not in shared:
                        shared[key] = _qubit_site_basis(
                            qn_name, lower, fermionic, parent_basis
                        )
                    split_sites[name] = shared[key]
                if split["rest"]:
                    key = (id(parent_basis), ":rest")
                    if key not in shared:
                        shared[key] = _rest_site_basis(
                            split["rest"], split["rest_values"], parent_basis
                        )
                    split_sites[split["names"][-1]] = shared[key]
            self.sites = sites if given_split else split_sites
            site_qubits = {
                node: tuple(name for name in split["names"] if name in self.sites)
                for node, split in layout.items()
            }
            self.site_qubits = {node: qs for node, qs in site_qubits.items() if qs}
        self.qubit_parent = {
            qubit: node for node, qubits in self.site_qubits.items() for qubit in qubits
        }

        self.dimensions = {name: site["dimension"] for name, site in self.sites.items()}
        self.operators = {
            "site_operators": {},
            "bond_operators": {},
            "loop_operators": {},
            "global_operators": _GlobalOperators(self._load_global_ops),
        }
        self._constraints_loaded = False
        self._unavailable_global_ops: Set[str] = set()
        self._subsystems_cache = {}
        self._jw_strings = None
        if _load_operators:
            if not self.qubit_representation and any(
                getattr(op, "fermionic", False)
                for site in self.physical_sites.values()
                for op in site.get("operators", {}).values()
            ):
                warnings.warn(
                    f"The model <<{model.name}>> has fermionic operators, but "
                    "fermionic signs are not implemented: operators on different "
                    "sites are assumed to commute, so in general the results "
                    "correspond to hard-core particles, not to fermions.",
                    FermionicSignWarning,
                    stacklevel=2,
                )
            self._load_site_operators()

    def __eq__(self, other):
        """Check equality."""
        # To be the equal, two SystemDescriptors
        # should have the same values in the
        # `spec` attribute:
        if self is other:
            return True
        if other is None:
            return False
        assert isinstance(other, SystemDescriptor)
        for key, my_spec in self.spec.items():
            if other.spec[key] != my_spec:
                return False
        for site in other.sites:
            if site not in self.sites:
                return False

        for site, descr in self.sites.items():
            if descr != other.sites[site]:
                return False

        return self._same_fermion_order(other)

    def _same_fermion_order(self, other) -> bool:
        """Check that the fermionic qubits of both systems have the same order.

        The order fixes the Jordan-Wigner strings: operators defined with
        different orders cannot be combined.
        """
        if not getattr(self, "qubit_representation", False):
            return True
        other_sites = other.sites
        common = [
            name
            for name, basis in self.sites.items()
            if basis.get("fermionic", False) and name in other_sites
        ]
        common_set = set(common)
        return common == [name for name in other_sites if name in common_set]

    def __repr__(self):
        """Build repr str."""
        result = (
            "graph:"
            + repr(self.spec["graph"])
            + "\n"
            + "sites:"
            + repr(self.sites.keys())
            + "\n"
            + "dimensions:"
            + repr(self.dimensions)
        )
        return result

    def __getstate__(self):
        """Get state."""
        # Copy the object's state and exclude _subsystems_cache and operators
        if hasattr(self, "_serialized"):
            return self._serialized

        state = {
            key: {} if key in ("_subsystems_cache", "operators") else val
            for key, val in self.__dict__.items()
        }
        self._serialized = pickle.dumps(state)
        return self._serialized

    def __iter__(self):
        """Iterate over sites."""
        yield from self.sites

    def __setstate__(self, state):
        """Set state."""
        state_dict = pickle.loads(state)
        # Files written before the qubit representation was introduced.
        if "physical_sites" not in state_dict:
            sites = state_dict.get("sites", {})
            state_dict["physical_sites"] = sites
            state_dict["site_qubits"] = {node: (node,) for node in sites}
            state_dict["qubit_parent"] = {node: node for node in sites}
            state_dict["qubit_representation"] = False
            state_dict["qubit_split"] = False
        if "_site_splits" not in state_dict:
            # Files written before the rest subsites were introduced.
            layout = None
            if state_dict.get("qubit_representation", False):
                layout = _qubit_layout(
                    state_dict["physical_sites"], state_dict.get("qubit_split", None)
                )
            state_dict["_site_splits"] = layout or {}
        # Systems pickled before the parameters became read-only.
        spec = state_dict["spec"]
        if not isinstance(spec["parms"], _ReadOnlyParameters):
            spec["parms"] = _ReadOnlyParameters(spec["parms"])
        state_dict["_jw_strings"] = None
        state_dict["operators"] = {
            "site_operators": {},
            "bond_operators": {},
            "loop_operators": {},
            "global_operators": _GlobalOperators(self._load_global_ops),
        }
        state_dict["_constraints_loaded"] = False
        state_dict["_unavailable_global_ops"] = set()
        self.__dict__.update(state_dict)

    def with_parms(self, changes: Optional[dict] = None, /, **kwargs):
        """Return a copy of the system with other values of some parameters.

        The parameters of a system are read-only: the operators that it
        builds depend on them, and it keeps them in caches. To explore a range
        of values (a parameter sweep), build a new system for each one::

            for coupling in (0.5, 1.0, 1.5):
                hamiltonian = system.with_parms(Jz=coupling).global_operator(
                    "Hamiltonian"
                )

        The new system shares the graph, the model and the local spaces with
        this one, so it is cheap to build; its operators are evaluated when
        they are requested. The original system is not modified.

        Parameters
        ----------
        changes : dict, optional
            Parameters to change, as a dictionary. It is useful for names that
            are not valid keyword arguments.
        **kwargs
            Parameters to change. They take precedence over ``changes``.

        Returns
        -------
        SystemDescriptor
            A system with the same graph, model and sites, and the parameters
            of this one updated with the given values.

        Notes
        -----
        The graph and the local spaces of the model are built when the system
        is created, so the parameters that define them (the size of the
        lattice, the lattice constants, the spin of the sites...) cannot be
        changed with this method: their values would be updated, but the graph
        and the sites would not. Build a new system with
        :func:`~qalma.model.build_system` to change them.

        A name that is not a parameter of the system is added to them, with a
        warning, since it is often a misspelled name.

        The parameters of the system are ``system.spec["parms"]``. The graph
        and the model keep, as information, the values with which they were
        built, and the operators do not depend on them; because of that, the
        new system is not ``==`` to one built from scratch with the same
        parameters, although both build the same operators.
        """
        new_parms = dict(changes) if changes else {}
        new_parms.update(kwargs)
        current = self.spec["parms"]
        unknown = sorted(name for name in new_parms if name not in current)
        if unknown:
            warnings.warn(
                f"{unknown} are not parameters of the system {self.name!r}.",
                stacklevel=2,
            )
        parms = dict(current)
        parms.update(new_parms)
        result = SystemDescriptor(
            self.spec["graph"],
            self.spec["model"],
            parms,
            sites=dict(self.sites),
            qubit_split=self.qubit_split,
        )
        root_order = self.__dict__.get("_root_order")
        if root_order is not None:
            result._root_order = root_order
        return result

    def subsystem(self, sites: frozenset):
        """Build a subsystem including the sites listed in sites."""
        # Try to find the subsystem in the cache
        assert isinstance(sites, frozenset)
        result = self._subsystems_cache.get(sites, None)
        if result is not None:
            return result

        # To avoid circular references, the cache
        # only stores proper subsystems
        self_sites = self.sites
        if len(self_sites) == len(sites):
            if all(name in self_sites for name in sites):
                return self

        # Build a new subsystem
        parms = self.spec["parms"].copy()
        model = self.spec["model"]
        if self.qubit_representation:
            # ``sites`` are qubits: keep the nodes they belong to, and the
            # qubits in the same order as in ``self``.
            qubit_parent = self.qubit_parent
            graph = self.spec["graph"].subgraph(
                frozenset(qubit_parent[qubit] for qubit in sites)
            )
            qubits = {q: basis for q, basis in self_sites.items() if q in sites}
            result = SystemDescriptor(
                graph,
                model,
                parms,
                sites=qubits,
                _load_operators=False,
                qubit_split=self.qubit_split,
            )
            result._root_order = self._root_sites
            return self._subsystems_cache.setdefault(sites, result)
        graph = self.spec["graph"].subgraph(sites)
        result = SystemDescriptor(
            graph, model, parms, _load_operators=False, qubit_split=self.qubit_split
        )
        result._root_order = self._root_sites
        return self._subsystems_cache.setdefault(sites, result)

    def _load_site_operators(self):
        for site_name, site in self.physical_sites.items():
            for op_name in site["operators"]:
                op_site = f"{op_name}@{site_name}"
                self.site_operator(op_site)

    def _load_global_ops(self):
        """Evaluate all the global operators of the model."""
        self._load_constraint_operators()
        names = list(self.spec["model"].global_ops)
        for gop in names:
            self.global_operator(gop)

    def _load_constraint_operators(self):
        """Evaluate the conserved quantum numbers and the unphysical sites."""
        if self._constraints_loaded:
            return
        self._constraints_loaded = True
        # Import here to avoid circular dependency
        # pylint: disable=import-outside-toplevel
        from qalma.operators import LocalOperator, OneBodyOperator

        # First, load conserved quantum numbers:
        for constraint_qn in self.spec["model"].constraints:
            if self.qubit_representation:
                local_terms = tuple(
                    self.site_operator(
                        site_basis["qn"][constraint_qn]["operator"], node
                    )
                    for node, site_basis in self.physical_sites.items()
                    if constraint_qn in site_basis["qn"]
                )
                if local_terms:
                    global_qn = self.combine_split_terms(local_terms)
                    if bool(global_qn):
                        self.operators["global_operators"][constraint_qn] = global_qn
                continue
            global_qn_terms = []
            for site, site_basis in self.sites.items():
                local_qn = site_basis["qn"].get(constraint_qn, None)
                if local_qn is None:
                    continue
                op_name = local_qn["operator"]
                operator = site_basis["operators"][op_name]

                global_qn_terms.append(LocalOperator(site, operator, self))

            global_qn = OneBodyOperator(tuple(global_qn_terms), self, True).simplify()

            if bool(global_qn):
                self.operators["global_operators"][constraint_qn] = global_qn

        # Number of sites outside the physical subspace of constrained
        # split sites (e.g. t-J sites with the spin of an empty site, or a
        # spinless occupied site).
        unphysical = self.unphysical_sites_operator()
        if unphysical is not None:
            self.operators["global_operators"]["unphysical_sites"] = unphysical

    def __mul__(self, system):
        """Return the union of two models."""
        if system is None or system is self:
            return self
        return self.union(system)

    def __len__(self):
        """Return the number of sites in the model."""
        return len(self.sites)

    def _repr_latex_(self):
        return "System \textbf{" + self.name + "}"

    def contains(self, system):
        """Check if the object contains `system` as a subsystem."""
        if self is system:
            return True
        block = frozenset(system.sites)
        if system is self._subsystems_cache.get(block, None):
            return True

        for subsystem in self._subsystems_cache.values():
            if subsystem.contains(system):
                self._subsystems_cache[block] = system
                return True

        logger.info("check model and graph")
        if (
            self.spec["model"] == system.spec["model"]
            and self.spec["graph"].contains(system.spec["graph"])
            and all(site in self.sites for site in system.sites)
        ):
            self._subsystems_cache[block] = system
            return True
        if not self.spec["model"] == system.spec["model"]:
            logger.debug(
                "models differ: %s vs %s", self.spec["model"], system.spec["model"]
            )
        if not self.spec["graph"].contains(system.spec["graph"]):
            logger.debug(
                "graph %s does not contain %s", self.spec["graph"], system.spec["graph"]
            )
        return False

    @property
    def _root_sites(self) -> Tuple[str, ...]:
        """Sites of the system this one is a subsystem of (or its own)."""
        return self.__dict__.get("_root_order") or tuple(self.sites)

    def union(self, system):
        """Return a SystemDescritor containing system and self."""
        if system is None or system is self:
            return self
        if not self._same_fermion_order(system):
            raise ValueError(
                "The systems order their fermionic sites in different ways, so "
                "their Jordan-Wigner strings are not compatible. Build both with "
                "the same ``site_order``."
            )
        if all(site in self.sites for site in system.sites):
            return self
        if all(site in system.sites for site in self.sites):
            return system

        model = self.spec["model"]
        assert (
            model is system.spec["model"]
        ), "Join systems with different base models is not supported."
        parms = self.spec["parms"].copy()
        union_graph = self.spec["graph"] + system.spec["graph"]
        sites = self.sites.copy()
        sites.update(system.sites)
        # Subsystems of the same system are joined in the order they have
        # there, so the Jordan-Wigner strings are preserved.
        root = self._root_sites
        if root == system._root_sites:
            sites = {name: sites[name] for name in root if name in sites}
            parents = self.qubit_parent if self.qubit_representation else {}
            parents = {
                **parents,
                **(system.qubit_parent if system.qubit_representation else {}),
            }
            union_graph.nodes = {
                node: union_graph.nodes[node]
                for node in dict.fromkeys(parents.get(name, name) for name in sites)
            }
        # raise NotImplementedError("Union of disjoint systems are not implemented.")
        result = SystemDescriptor(
            union_graph, model, parms, sites, qubit_split=self.qubit_split
        )
        if root == system._root_sites:
            result._root_order = root
        result._subsystems_cache[frozenset(self.sites)] = self
        result._subsystems_cache[frozenset(system.sites)] = system

        return result

    def site_identity(self, site: str):  # -> Qobj
        """
        Return the identity operator for the site.

        Returns the internal representation of the identity associated to
        `site`.
        """
        return self.sites[site]["identity"]

    def site_operator(self, name: str, site: str = ""):  # -> "Operator"
        """Return a site operator.

        Return a global operator representing an operator `name` acting over
        the site `site`.

        By default, the name is assumed to specify both the name and
        site in the form `"name@site"`.
        """
        # Import here to avoid circular dependency
        # pylint: disable=import-outside-toplevel
        from qalma.operators import LocalOperator

        if site != "":
            op_name = name
            name = f"{name}@{site}"
        else:
            op_name, site = name.split("@")

        site_op = self.operators["site_operators"].get(site, {}).get(op_name, None)
        if site_op is not None:
            return site_op

        local_op = self.physical_sites[site]["operators"].get(op_name, None)
        if local_op is None:
            return None
        if self.qubit_representation:
            result_op = self.jordan_wigner_operator(site, local_op)
        else:
            result_op = LocalOperator(site, local_op, system=self)
        self.operators["site_operators"].setdefault(site, {})
        self.operators["site_operators"][site][op_name] = result_op
        return result_op

    @property
    def jordan_wigner(self) -> bool:
        """``True`` if the fermionic modes are mapped to Pauli strings.

        That is, if the system uses the qubit representation and some qubit
        is a fermionic mode.
        """
        return self.qubit_representation and any(
            basis.get("fermionic", False) for basis in self.sites.values()
        )

    def jordan_wigner_string(self, qubit: str):
        r"""Return :math:`\prod_{q' < q} (-1)^{N_{q'}}` as a Pauli string.

        The product runs over the fermionic qubits that come before
        ``qubit`` in ``self.sites``. Only available when
        ``self.qubit_representation`` is ``True``.
        """
        # pylint: disable=import-outside-toplevel
        from qalma.operators.pauli import PauliStringOperator

        code, sign = self._jordan_wigner_strings()[qubit]
        return PauliStringOperator(code, sign, self)

    def _jordan_wigner_strings(self) -> dict:
        """Map each qubit to ``(code, sign)`` of its Jordan-Wigner string."""
        if self._jw_strings is not None:
            return self._jw_strings
        assert self.qubit_representation, "the system is not represented by qubits."
        result = {}
        code, sign = 0, 1.0
        for position, (qubit, basis) in enumerate(self.sites.items()):
            result[qubit] = (code, sign)
            if basis.get("fermionic", False):
                # (-1)^N = parity0 * sigma_z
                code |= 3 << (2 * position)
                sign *= basis["parity0"]
        self._jw_strings = result
        return result

    @property
    def constrained(self) -> bool:
        """``True`` if some split site has states outside its physical subspace."""
        return any(split["constrained"] for split in self._site_splits.values())

    def unphysical_sites_operator(self):
        r"""Return :math:`Q = \sum_i (1 - \Pi_i)`, or ``None`` if there is no constraint.

        :math:`\Pi_i` is the projector of the node ``i`` onto its physical
        local states. :math:`Q` is diagonal, commutes with every operator
        built from the model, and counts the sites outside the physical
        subspace: the physical states are those with :math:`Q = 0`.
        """
        # pylint: disable=import-outside-toplevel
        from qalma.operators import ScalarOperator

        terms = []
        for node, split in self._site_splits.items():
            if not split["constrained"] or any(
                name not in self.sites for name in split["names"]
            ):
                continue
            dimension = len(self.physical_sites[node]["localstates"])
            projector = self.jordan_wigner_operator(node, np.eye(dimension))
            terms.extend([ScalarOperator(1.0, self), -projector])
        if not terms:
            return None
        return self.combine_split_terms(terms)

    def combine_split_terms(self, terms):
        """Add operators of a split system, merging the Pauli parts symbolically.

        Sums of Pauli strings are collected in a single
        :class:`~qalma.operators.PauliSumOperator`; the other terms (tensor
        products, products and local operators on rest subsites) are kept.
        """
        # pylint: disable=import-outside-toplevel
        from qalma.operators import ScalarOperator, SumOperator
        from qalma.operators.pauli import is_pauli_sum, to_pauli_sum

        pauli_parts = []
        others = []

        def visit(term):
            """Sort ``term`` (recursively through sums) into Pauli parts and others."""
            if isinstance(term, (int, float, complex, np.number)):
                if term:
                    pauli_parts.append(ScalarOperator(term, self))
            elif is_pauli_sum(term):
                pauli_parts.append(term)
            elif isinstance(term, SumOperator):
                for sub_term in term.terms:
                    visit(sub_term)
            elif term:
                others.append(term)

        for term in terms:
            visit(term)
        result = []
        if pauli_parts:
            pauli = (
                pauli_parts[0]
                if len(pauli_parts) == 1
                else SumOperator(tuple(pauli_parts), self)
            )
            pauli = to_pauli_sum(pauli)
            if pauli:
                result.append(pauli)
        result.extend(others)
        if not result:
            return ScalarOperator(0, self)
        if len(result) == 1:
            return result[0]
        return SumOperator(tuple(result), self)

    def jordan_wigner_operator(self, site: str, local_op):
        r"""Map an operator on the node ``site`` to its split representation.

        The local space of ``site`` is embedded in the product of its
        qubits (one per fermionic quantum number) and its rest subsite (the
        other quantum numbers), by mapping each local state to the values
        of its quantum numbers. The embedded operator vanishes outside the
        physical local states.

        The operator is expanded as :math:`\sum_a \sigma_a \otimes B_a`,
        with :math:`\sigma_a` products of Pauli matrices on the qubits and
        :math:`B_a` matrices on the rest. A :math:`\sigma_a` with an even
        number of :math:`\sigma^{x,y}` on fermionic qubits is kept as it
        is. One with an odd number is read as the product of single-mode
        operators in the order of the quantum numbers, with each
        :math:`\sigma^{x,y}` on a fermionic qubit replaced by its
        Jordan-Wigner image
        :math:`\prod_{q'<q}(-1)^{N_{q'}}\,\sigma^{x,y}_q`.

        This is the convention in which the local matrices of the ALPS
        library are written: ``c_up`` and ``c_down`` act on their own
        quantum number with matrix element 1, and the operators that do not
        change the fermion parity of the site are the matrices themselves:
        ``Splus`` is :math:`c^\dagger_\uparrow c_\downarrow`, ``Sminus``
        is :math:`c^\dagger_\downarrow c_\uparrow`, and so on. The
        resulting mode operators satisfy the canonical anticommutation
        relations, also between modes of the same site.

        Returns a sum of Pauli strings if the site has no rest subsite, and
        otherwise a sum of :class:`~qalma.operators.TensorProductOperator`,
        Pauli strings and local operators on the rest subsite.
        """
        # pylint: disable=import-outside-toplevel
        from qalma.operators import LocalOperator
        from qalma.operators.pauli import (
            _I_POWERS,
            PAULI_MATRICES,
            _product_phase,
            _site_index,
            pauli_dict_to_operator,
        )
        from qalma.operators.tensor_product import TensorProductOperator
        from qalma.qutip_tools.tools import _to_array

        split = self._site_splits[site]
        if split["whole"]:
            return LocalOperator(site, local_op, system=self)
        names = split["names"]
        qubit_names = names[: len(split["qubits"])]
        rest_name = names[-1] if split["rest"] else None
        n_qubits = len(qubit_names)
        rest_values = split["rest_values"]
        rest_dim = len(rest_values)
        site_basis = self.physical_sites[site]

        # Embed the local matrix in (qubits) x (rest).
        matrix = _to_array(local_op)
        embedding = np.array(
            [
                sum(
                    int(round(state[position] - lower)) << (n_qubits - 1 - r)
                    for r, (_, position, lower, _) in enumerate(split["qubits"])
                )
                * rest_dim
                + rest_values.index(tuple(state[p] for _, p in split["rest"]))
                for state in site_basis["localstates"]
            ]
        )
        size = 2**n_qubits * rest_dim
        embedded = np.zeros((size, size), dtype=complex)
        embedded[np.ix_(embedding, embedding)] = matrix
        blocks = embedded.reshape(2**n_qubits, rest_dim, 2**n_qubits, rest_dim)

        index = _site_index(self)
        mask = index.mask
        qubit_shift = [2 * index.position[q] for q in qubit_names]
        fermionic = [entry[3] for entry in split["qubits"]]
        strings = self._jordan_wigner_strings()
        components: dict = {}
        scale = 2.0**n_qubits
        for labels in itertools.product(range(4), repeat=n_qubits):
            pauli = PAULI_MATRICES[labels[0]]
            for label in labels[1:]:
                pauli = np.kron(pauli, PAULI_MATRICES[label])
            # B_a = Tr_qubits[(sigma_a x 1) M] / 2**n_qubits
            rest_matrix = np.einsum("uv,vrus->rs", pauli, blocks) / scale
            if np.abs(rest_matrix).max() < 1e-14:
                continue
            flips = sum(
                1 for r, label in enumerate(labels) if label in (1, 2) and fermionic[r]
            )
            if flips % 2 == 0:
                # Even in the fermions of the site: the Jordan-Wigner strings
                # cancel, and the local matrix is the operator itself (e.g.
                # Splus = c^+_up c_down, Sminus = c^+_down c_up, n_up n_down).
                code = 0
                for r, label in enumerate(labels):
                    code |= label << qubit_shift[r]
                value = 1.0 + 0j
            else:
                # Odd: ordered product of the single-mode factors, each
                # sigma^{x,y} on a fermionic qubit carrying its string.
                code, value = 0, 1.0 + 0j
                for r, label in enumerate(labels):
                    if label == 0:
                        continue
                    factor_code = label << qubit_shift[r]
                    if label in (1, 2) and fermionic[r]:
                        string_code, sign = strings[qubit_names[r]]
                        factor_code |= string_code
                        value *= sign
                    k, code = _product_phase(code, factor_code, mask)
                    value *= _I_POWERS[k]
            components[code] = components.get(code, 0) + value * rest_matrix

        if rest_name is None:
            return pauli_dict_to_operator(
                {
                    code: complex(block[0, 0])
                    for code, block in components.items()
                    if abs(block[0, 0]) > 1e-14
                },
                self,
            )
        pauli_coefficients = {}
        terms: list = []
        identity = np.eye(rest_dim)
        for code, block in components.items():
            if np.abs(block).max() < 1e-14:
                continue
            if np.allclose(block, block[0, 0] * identity, atol=1e-14):
                pauli_coefficients[code] = complex(block[0, 0])
            elif code == 0:
                terms.append(LocalOperator(rest_name, block, self))
            else:
                terms.append(
                    TensorProductOperator._new(code, {rest_name: block}, 1.0, self)
                )
        if pauli_coefficients:
            terms.insert(0, pauli_dict_to_operator(pauli_coefficients, self))
        return self.combine_split_terms(terms)

    def _reduced_spec_parms(self) -> dict:
        """The parameters of the system, with the evaluable ones reduced.

        The reduction is done once, and repeated if the parameters change.
        """
        parms = self.spec["parms"]
        if not parms:
            return parms
        cache = getattr(self, "_reduced_parms_cache", None)
        if cache is None or cache[0] != parms:
            cache = (dict(parms), _reduce_parameters(parms))
            self._reduced_parms_cache = cache
        return cache[1]

    def bond_operator(self, name: str, src: str, dst: str, skip=None):  # -> "Operator":
        """Return a bond operator by name and sites."""
        result_op = dict.get(self.operators["global_operators"], (name, src, dst))
        if result_op is not None:
            return result_op
        # Bond operators already built are kept in the cache.
        result_op = self.operators["bond_operators"].get((name, src, dst))
        if result_op is not None:
            return result_op
        # Try to build the bond operator from the descriptors.
        bond_op_descriptors = self.spec["model"].bond_ops
        bond_op_descriptor = bond_op_descriptors.get(name, None)
        if bond_op_descriptor is None:
            return None

        bond_dependencies = [
            bop
            for bop in bond_op_descriptors
            if bond_op_descriptor.find(bop + "@") >= 0
        ]
        bond_op_descriptor = bond_op_descriptor.replace("@", "__")
        src_operators = self.physical_sites[src]["operators"]
        dst_operators = self.physical_sites[dst]["operators"]

        # Load site operators on src and dst
        parms_and_ops = {
            f"{name_src}__src": self.site_operator(name_src, src)
            for name_src in src_operators
        }
        parms_and_ops.update(
            {
                f"{name_dst}__dst": self.site_operator(name_dst, dst)
                for name_dst in dst_operators
            }
        )
        self_parms = self._reduced_spec_parms()
        if self_parms:
            parms_and_ops.update(self_parms)

        # Try to evaluate
        result = eval_expr(bond_op_descriptor, parms_and_ops)
        if not (result is None or isinstance(result, str)):
            self.operators["bond_operators"][
                (
                    name,
                    src,
                    dst,
                )
            ] = result
            return result
        # Now, try to include existent bond operators
        parms_and_ops.update(
            {
                f"{tup_op[0]}__src_dst": op
                for tup_op, op in dict.items(self.operators["global_operators"])
                if tup_op[0] == src and tup_op[1] == dst
            }
        )
        parms_and_ops.update(
            {
                f"{tup_op[0]}__dst_src": op
                for tup_op, op in dict.items(self.operators["global_operators"])
                if tup_op[0] == dst and tup_op[1] == src
            }
        )

        result = eval_expr(bond_op_descriptor, parms_and_ops)
        if not (result is None or isinstance(result, str)):
            self.operators["bond_operators"][
                tuple(
                    (
                        name,
                        src,
                        dst,
                    )
                )
            ] = result
            return result

        # Finally, try to load other operators
        if skip is None:
            skip = [name]
        else:
            skip.append(name)
        for bop in bond_dependencies:
            # Skip this name
            if bop in skip:
                continue

            # src->dst
            new_bond_op = self.bond_operator(bop, src, dst, skip)
            if new_bond_op is None:
                continue

            parms_and_ops[f"{bop}__src_dst"] = new_bond_op

            new_bond_op = self.bond_operator(bop, dst, src, skip)
            if new_bond_op is None:
                continue

            parms_and_ops[f"{bop}__dst_src"] = new_bond_op

            result = eval_expr(bond_op_descriptor, parms_and_ops)
            if result is not None and not isinstance(result, str):
                result = result.simplify()
                self.operators["bond_operators"][
                    (
                        name,
                        src,
                        dst,
                    )
                ] = result
                return result

        # If this fails after exploring all the operators, then it means that
        # the operator is not in the basis.
        # if skip[-1]==name:
        #    self.bond_operators[(name, src, dst,)] = None
        return None

    def loop_operator(self, name: str, loop: Tuple[str], _skip=None):  # -> "Operator":
        """Return a loop operator by name and sites."""
        result_op = dict.get(self.operators["global_operators"], (name, loop))
        if result_op is not None:
            return result_op
        loop_op_descriptors = self.spec["model"].loop_ops
        loop_op_descriptor = loop_op_descriptors.get(name, None)
        if loop_op_descriptor is None:
            return None

        # loop_dependencies = [
        #    bop
        #    for bop in loop_op_descriptors
        #    if loop_op_descriptor.find(bop + "@") >= 0
        # ]
        loop_op_descriptor = loop_op_descriptor.replace("@", "__")
        # vertex_operators  = tuple((self.sites[src]["operators"] for src in loop))
        raise ValueError(f"{loop_op_descriptor} not implemented for  {loop}.")

    def site_term_from_descriptor(self, term_spec, graph, parms):
        """Build a site term from a site term specification."""
        # Import here to avoid circular dependency
        # pylint: disable=import-outside-toplevel
        from qalma.operators import OneBodyOperator, ScalarOperator

        expr = term_spec["expr"]
        site_type = term_spec.get("type", None)
        term_ops = []
        t_parm = {}
        t_parm.update(term_spec.get("parms", {}))
        if parms:
            t_parm.update(parms)
        for node_name, node in graph.nodes.items():
            node_type = node.get("type", None)
            if site_type is not None and site_type != node_type:
                continue
            s_expr = expr.replace("#", node_type)
            operator_names = set(re.findall(r"\b([a-zA-Z_]+)\b@", s_expr))

            s_expr = s_expr.replace("@", "__")
            s_parm = {
                replace_variable_type(key, node_type): replace_variable_type(
                    val, node_type
                )
                for key, val in t_parm.items()
            }
            s_parm.update(
                {
                    f"{name_op}_local": local_op
                    for name_op, local_op in self.operators["site_operators"][
                        node_name
                    ].items()
                }
            )
            term_op = eval_expr(s_expr, s_parm)
            if term_op is None or isinstance(term_op, str):
                raise ValueError(
                    f"<<{s_expr}>> could not be evaluated.", operator_names
                )
            term_ops.append(term_op)

        if len(term_ops) == 0:
            return ScalarOperator(0, self)
        if len(term_ops) == 1:
            return term_ops[0]
        if self.qubit_representation:
            # Odd site terms carry Jordan-Wigner strings: they are not
            # one-body operators in the split representation.
            return self.combine_split_terms(term_ops)
        return OneBodyOperator(tuple(term_ops), self)

    def bond_term_from_descriptor(self, term_spec, graph, model, parms):
        """Build a bond term from a bond term specification."""
        # Import here to avoid circular dependency
        # pylint: disable=import-outside-toplevel
        from qalma.operators import ScalarOperator, SumOperator

        expr = term_spec["expr"]
        term_type = term_spec.get("type", None)
        t_parm = {}
        t_parm.update(term_spec.get("parms", {}))
        if parms:
            t_parm.update(parms)
        result_terms = []
        for edge_type, edges in graph.edges.items():
            if term_type is not None and term_type != edge_type:
                continue

            e_expr = expr.replace("#", edge_type)
            operator_names = set(re.findall(r"\b([a-zA-Z_]+)\b@", e_expr))
            used_names = set(re.findall(r"\b([A-Za-z_]\w*)@", e_expr))
            bond_names = [name for name in model.bond_ops if name in used_names]
            e_expr = e_expr.replace("@", "__")
            # The parameters are the same for all the edges of the type.
            edge_parm = _reduce_parameters(
                {
                    replace_variable_type(key, edge_type): replace_variable_type(
                        val, edge_type
                    )
                    for key, val in t_parm.items()
                }
            )
            for src, dst in edges:
                term_op = self._evaluate_on_pair(
                    e_expr, src, dst, model, edge_parm, bond_names
                )
                if isinstance(term_op, str):
                    raise ValueError(
                        f"   Bond term <<{term_op}>> could not be evaluated for {operator_names}."
                    )

                result_terms.append(term_op)

        if len(result_terms) == 0:
            return ScalarOperator(0.0, self)
        if len(result_terms) == 1:
            return result_terms[0]
        return SumOperator(tuple(result_terms), self, True)

    def _evaluate_on_pair(self, e_expr, src, dst, model, t_parm, bond_names):
        """Evaluate the expression ``e_expr`` on the pair of sites ``src, dst``.

        ``bond_names`` are the names of the bond operators used by the
        expression: the other ones of the model are not evaluated.
        """
        e_parms = dict(t_parm)
        for op_idx in ([src, "src"], [dst, "dst"]):
            e_parms.update(
                {
                    f"{key}__{op_idx[1]}": val
                    for key, val in self.operators["site_operators"][op_idx[0]].items()
                }
            )

        # Try to compute using only site terms
        term_op = eval_expr(e_expr, e_parms)
        if not isinstance(term_op, str):
            return term_op

        # Try now adding the bond operators
        for name_bop in bond_names:
            self.bond_operator(name_bop, src, dst)
            # Fermionic signs come from the Jordan-Wigner mapping when the
            # system is split into qubits (see ``FermionicSignWarning``).
            self.bond_operator(name_bop, dst, src)

        # The bond operators of this pair: those built from ``src`` to
        # ``dst`` and, with precedence, those built from ``dst`` to ``src``.
        bond_cache = self.operators["bond_operators"]
        for name_bop in model.bond_ops:
            for key in ((name_bop, src, dst), (name_bop, dst, src)):
                val = bond_cache.get(key)
                if val is not None:
                    e_parms[f"{name_bop}__src_dst"] = val

        return eval_expr(e_expr, e_parms)

    def _compact_operator(self, terms, builder=None):
        """Collect the two-body part of ``terms`` in a coupling operator.

        Terms already added to ``builder`` are not part of ``terms``.
        """
        # pylint: disable=import-outside-toplevel
        from qalma.operators import LocalOperator, ScalarOperator, SumOperator
        from qalma.operators.coupling import CouplingBuilder, dense_block

        if builder is None:
            builder = CouplingBuilder(self)
        rest = []
        pending = list(terms)
        while pending:
            term = pending.pop()
            if isinstance(term, SumOperator):
                pending.extend(term.terms)
                continue
            acts_over = term.acts_over()
            if len(acts_over) == 2:
                first, second = sorted(acts_over)
                pair = (first, second)
                builder.add(first, second, dense_block(term, pair, self.dimensions))
            else:
                rest.append(term)

        coupling = builder.build()
        rest.extend(
            LocalOperator(
                site, qutip.Qobj(matrix, dims=[[len(matrix)], [len(matrix)]]), self
            )
            for site, matrix in builder.local.items()
            if np.any(np.abs(matrix) > 0)
        )
        if builder.constant:
            rest.append(ScalarOperator(builder.constant, self))
        if not rest:
            return coupling if coupling is not None else ScalarOperator(0.0, self)
        result = SumOperator(tuple(rest), self, True).simplify()
        if coupling is None:
            return result
        return result + coupling

    def pair_term_from_descriptor(self, term_spec, graph, model, parms, builder=None):
        """Build a long-range term, which couples pairs of sites by their type.

        If a ``CouplingBuilder`` is given, the two-body operators are added to
        it instead of being returned.

        The expression is evaluated once for each unordered pair of sites of
        the required types, with the variables ``r``, ``dx``, ``dy``, ``dz``,
        ``nx``, ``ny`` and ``nz`` of the displacement from the source to the
        target, and the site parameters of both. Along periodic directions the
        displacement is the one to the closest image of the target (flat torus);
        if several images are at the same distance, the term is their average.

        Raises
        ------
        ValueError
            If the positions of the sites are not defined, the expression
            cannot be evaluated, or it is not invariant under the exchange of
            two sites that can play both roles.
        """
        # pylint: disable=import-outside-toplevel
        from qalma.operators import ScalarOperator, SumOperator
        from qalma.operators.coupling import dense_block

        convention = term_spec.get("periodic") or "minimum-image"
        if convention not in ("minimum-image", "ewald"):
            raise ValueError(f"Unknown periodic convention <<{convention}>>.")
        kernel = term_spec.get("kernel")
        ewald = None
        if convention == "ewald":
            if kernel not in ("coulomb", "dipolar"):
                raise ValueError(
                    'periodic="ewald" requires kernel="coulomb" or kernel="dipolar".'
                )
            if term_spec.get("rmax") is not None:
                raise ValueError('periodic="ewald" cannot be combined with rmax.')
            surface = term_spec.get("surface")
            if surface is not None and kernel != "dipolar":
                raise ValueError(
                    'The attribute surface only applies to kernel="dipolar".'
                )
            ewald = EwaldSummation(_period_vectors(graph), surface or "tinfoil")
        elif kernel is not None or term_spec.get("surface") is not None:
            raise ValueError('kernel and surface require periodic="ewald".')
        positions = _site_positions(graph)
        periods = _period_vectors(graph)
        t_parm = dict(term_spec.get("parms", {}))
        t_parm.update(parms or {})
        t_parm = _reduce_parameters(t_parm)

        site_parms = term_spec.get("site parms", {})
        reserved = sorted(_RESERVED_NAMES.intersection(site_parms))
        if reserved:
            raise ValueError(f"{reserved} cannot be used as site parameters.")

        expr = term_spec["expr"]
        used_names = set(re.findall(r"\b([A-Za-z_]\w*)@", expr))
        bond_names = [name for name in model.bond_ops if name in used_names]
        e_expr = expr.replace("@", "__")

        rmax = term_spec.get("rmax")
        if rmax is not None:
            rmax = eval_expr(rmax, t_parm)
            if rmax is None or isinstance(rmax, str):
                raise ValueError(f"The range <<{rmax}>> could not be evaluated.")

        def site_values(node_name):
            """The site parameters of the node ``node_name``."""
            node = graph.nodes[node_name]
            values = {}
            for name, default in site_parms.items():
                if name in self.operators["site_operators"][node_name]:
                    raise ValueError(
                        f"<<{name}>> is both a site operator and a site parameter."
                    )
                candidates = (
                    node.get(name),
                    (parms or {}).get(f"{name}{node['type']}"),
                    (parms or {}).get(name),
                    default,
                )
                value = next((v for v in candidates if v is not None), None)
                value = eval_expr(value, t_parm)
                if value is None or isinstance(value, str):
                    raise ValueError(
                        f"The site parameter <<{name}>> of {node_name} is not defined."
                    )
                values[name] = value
            return values

        def evaluate_with(src, dst, variables, src_values, dst_values):
            """Evaluate the expression with the given ``r``, ``d*`` and ``n*``."""
            pair_parm = dict(t_parm)
            pair_parm.update(variables)
            for suffix, values in (("src", src_values), ("dst", dst_values)):
                pair_parm.update(
                    {f"{name}__{suffix}": val for name, val in values.items()}
                )
            result = self._evaluate_on_pair(
                e_expr, src, dst, model, pair_parm, bond_names
            )
            if result is None or isinstance(result, str):
                raise ValueError(
                    f"Pair term <<{expr}>> could not be evaluated on ({src}, {dst})."
                )
            if isinstance(result, (int, float, complex, np.number)):
                return ScalarOperator(result, self)
            return result

        def evaluate(src, dst, delta, src_values, dst_values):
            """Evaluate the term for the source ``src`` and the target ``dst``."""
            distance = float(np.linalg.norm(delta))
            if distance == 0:
                raise ValueError(f"The sites {src} and {dst} are at the same place.")
            variables = {"r": distance}
            for axis, component in zip("xyz", delta):
                variables[f"d{axis}"] = float(component)
                variables[f"n{axis}"] = float(component) / distance
            return evaluate_with(src, dst, variables, src_values, dst_values)

        def probe(src, dst, src_values, dst_values, distance, direction):
            """Evaluate at ``r=distance`` with the vector ``n=direction``."""
            variables = {"r": distance}
            for axis, component in zip("xyz", direction):
                variables[f"n{axis}"] = float(component)
                variables[f"d{axis}"] = float(component) * distance
            return evaluate_with(src, dst, variables, src_values, dst_values)

        def lattice_sum(src, dst, phi, tensor, src_values, dst_values):
            """Operator of the term with the kernel replaced by its lattice sum."""
            args = (src, dst, src_values, dst_values)
            zero = np.zeros(3)
            base = probe(*args, 1.0, zero)
            if kernel == "coulomb":
                return base * phi
            axes = np.eye(3)
            diag = [(base - probe(*args, 1.0, axes[a])) * (1 / 3) for a in range(3)]
            result = None
            for a in range(3):
                piece = diag[a] * (-tensor[a, a])
                result = piece if result is None else result + piece
            for a, b in ((0, 1), (0, 2), (1, 2)):
                cross = (base - probe(*args, 1.0, axes[a] + axes[b])) * (1 / 3)
                cross = cross - diag[a] - diag[b]
                result = result + cross * (-tensor[a, b])
            return result

        def check_lattice_kernel(src, dst, src_values, dst_values):
            """Check that the expression has the form of the ``kernel``."""
            block = self.site_qubits[src] + self.site_qubits[dst]
            args = (src, dst, src_values, dst_values)

            def matrix(operator):
                return operator.to_qutip(block).full()

            direction = np.array([0.3, -0.4, 0.5])
            at_one = matrix(probe(*args, 1.0, direction))
            scale = max(1.0, np.abs(at_one).max())
            power = 1 if kernel == "coulomb" else 3
            at_two = matrix(probe(*args, 2.0, direction))
            error = np.abs(at_two * 2**power - at_one).max()
            if kernel == "coulomb":
                error = max(
                    error,
                    np.abs(matrix(probe(*args, 1.0, np.zeros(3))) - at_one).max(),
                )
            else:
                axes = np.eye(3)
                base = matrix(probe(*args, 1.0, np.zeros(3)))
                diag = [
                    (base - matrix(probe(*args, 1.0, axes[a]))) / 3 for a in range(3)
                ]
                rebuilt = base - 3 * sum(direction[a] ** 2 * diag[a] for a in range(3))
                for a, b in ((0, 1), (0, 2), (1, 2)):
                    cross = (base - matrix(probe(*args, 1.0, axes[a] + axes[b]))) / 3
                    rebuilt = rebuilt - 3 * direction[a] * direction[b] * (
                        cross - diag[a] - diag[b]
                    )
                error = max(
                    error,
                    np.abs(rebuilt - at_one).max(),
                    np.abs(base - sum(diag)).max(),
                )
            if error > 1e-9 * scale:
                shape = (
                    "c/r"
                    if kernel == "coulomb"
                    else "(A - 3 (n.K.n))/r^3 with A the trace of K"
                )
                raise ValueError(
                    f"Pair term <<{expr}>> does not have the form {shape} of "
                    f'kernel="{kernel}".'
                )

        def check_exchange_symmetry(src, dst):
            """Compare the term with the one with the two sites exchanged.

            A generic displacement and generic site parameters are used.
            """
            delta = np.array([0.31, -0.57, 0.76])
            first = {name: 1.3 for name in site_parms}
            second = {name: 0.6 for name in site_parms}
            direct = evaluate(src, dst, delta, first, second)
            exchanged = evaluate(dst, src, -delta, second, first)
            block = self.site_qubits[src] + self.site_qubits[dst]
            matrix = direct.to_qutip(block).full()
            error = np.abs(matrix - exchanged.to_qutip(block).full()).max()
            if error > 1e-10 * max(1.0, np.abs(matrix).max()):
                raise ValueError(
                    f"Pair term <<{expr}>> is not invariant under the exchange of "
                    "the two sites: restrict it with different sourcetype and "
                    "targettype."
                )

        source_type = term_spec.get("sourcetype")
        target_type = term_spec.get("targettype")

        def allowed(node_name, node_type):
            return node_type is None or graph.nodes[node_name]["type"] == node_type

        checked = set()
        terms = []
        for site_a, site_b in itertools.combinations(graph.nodes, 2):
            direct = allowed(site_a, source_type) and allowed(site_b, target_type)
            reverse = allowed(site_b, source_type) and allowed(site_a, target_type)
            if not (direct or reverse):
                continue
            src, dst = (site_a, site_b) if direct else (site_b, site_a)
            if direct and reverse:
                types = (graph.nodes[src]["type"], graph.nodes[dst]["type"])
                if types not in checked:
                    check_exchange_symmetry(src, dst)
                    checked.add(types)
            if ewald is not None:
                src_values, dst_values = site_values(src), site_values(dst)
                types = ("kernel", graph.nodes[src]["type"], graph.nodes[dst]["type"])
                if types not in checked:
                    check_lattice_kernel(src, dst, src_values, dst_values)
                    checked.add(types)
                phi, tensor = ewald.pair(positions[dst] - positions[src])
                term = lattice_sum(src, dst, phi, tensor, src_values, dst_values)
                if term:
                    terms.append(term.simplify())
                continue
            deltas = _minimal_images(positions[dst] - positions[src], periods)
            if rmax is not None and np.linalg.norm(deltas[0]) > rmax * (1 + 1e-10):
                continue
            term = evaluate(src, dst, delta, site_values(src), site_values(dst))
            if builder is not None and len(term.acts_over()) == 2:
                first, second = sorted((src, dst))
                matrix = dense_block(term, (first, second), self.dimensions)
                builder.add(first, second, matrix)
                continue
            if term:
                terms.append(term)

        if ewald is not None:
            # Interaction of every site with its own images
            phi, tensor = ewald.self_image()
            for node in graph.nodes:
                if not (allowed(node, source_type) and allowed(node, target_type)):
                    continue
                values = site_values(node)
                term = lattice_sum(node, node, phi, tensor, values, values)
                term = (term * 0.5).simplify()
                if term:
                    terms.append(term)

        if not terms:
            return ScalarOperator(0.0, self)
        if len(terms) == 1:
            return terms[0]
        return SumOperator(tuple(terms), self, True)

    def loop_term_from_descriptor(self, term_spec, graph, model, parms):
        """Build loop term from aloop term specification."""
        # Import here to avoid circular dependency
        # pylint: disable=import-outside-toplevel
        from qalma.operators import ScalarOperator, SumOperator

        def process_loop(loop_expr, loop_type, vertices_map, _model, t_parm):
            """Evaluate the loop expression ``loop_expr`` on the sites of a loop."""
            loop_parms = {
                replace_variable_type(key, loop_type): replace_variable_type(
                    val, loop_type
                )
                for key, val in t_parm.items()
            }

            for key, site in vertices_map.items():
                loop_expr = loop_expr.replace(f"@[{key}]", f"__{key}_")
                loop_parms.update(
                    {
                        f"{op_key}__{key}_": val
                        for op_key, val in self.operators["site_operators"][
                            site
                        ].items()
                    }
                )

            # If some operator of the expression is not defined on the
            # sites of the loop, ``eval_expr`` returns the expression as a
            # string. The caller turns that into a ``ValueError``.
            return eval_expr(loop_expr, loop_parms)

        expr = term_spec["expr"]
        term_type = term_spec.get("type", None)
        index_names = term_spec.get("indices", None)
        t_parm = {}
        t_parm.update(term_spec.get("parms", {}))
        if parms:
            t_parm.update(parms)
        result_terms = []
        for loop_type, loops in graph.loops.items():
            if term_type is not None and term_type != loop_type:
                continue
            loop_expr = expr.replace("#", loop_type)
            operator_names = set(re.findall(r"\b([a-zA-Z_]+)\b@", loop_expr))
            for vertices in loops:
                vertices_site_map = dict(zip(index_names, vertices))
                term_op = process_loop(
                    loop_expr, loop_type, vertices_site_map, model, t_parm
                )
                if isinstance(term_op, str):
                    raise ValueError(
                        f"Loop term <<{expr}>> of type <<{loop_type}>> could "
                        f"not be evaluated on the sites {tuple(vertices)}: "
                        "some of the operators "
                        f"{sorted(operator_names)} are not defined there."
                    )

                result_terms.append(term_op)

        if len(result_terms) == 0:
            return ScalarOperator(0.0, self)
        if len(result_terms) == 1:
            return result_terms[0]
        return SumOperator(tuple(result_terms), self, True)

    def global_operator(self, name, compact: bool = False):
        """Return a global operator by its name.

        With ``compact=True``, the two-body terms are collected in a single
        :class:`~qalma.operators.CouplingOperator`, which stores only their
        coupling matrix. This saves memory when most pairs of sites are
        coupled; the result is not cached.
        """
        # pylint: disable=import-outside-toplevel
        from qalma.operators import OneBodyOperator, SumOperator

        if len(self.operators["site_operators"]) == 0:
            self._load_site_operators()
        self._load_constraint_operators()

        if name in self._unavailable_global_ops:
            return None
        if compact and self.qubit_representation:
            raise NotImplementedError("compact operators for split site types.")
        result = dict.get(self.operators["global_operators"], name)
        if result is not None:
            logger.info("%s already defined. Return from cache.", name)
            return self._compact_operator((result,)) if compact else result
        # Build the global_operator from the descriptor
        op_descr = self.spec["model"].global_ops.get(name, None)
        if op_descr is None:
            logger.warning(
                "%s not defined in %s.", name, str(self.spec["model"].global_ops.keys())
            )
            return None

        graph = self.spec["graph"]
        parms = self.spec["parms"]
        model = self.spec["model"]

        # Process site terms
        try:
            candidates = (
                self.site_term_from_descriptor(term_spec, graph, parms)
                for term_spec in op_descr["site terms"]
            )
            site_terms = tuple(term for term in candidates if term)
        except ValueError as exc:
            logger.debug("%s aborting evaluation of %s.", exc.args, name)
            self._unavailable_global_ops.add(name)
            return None

        # Process bond terms
        try:
            bond_terms = tuple(
                self.bond_term_from_descriptor(term_spec, graph, model, parms)
                for term_spec in op_descr["bond terms"]
            )
            bond_terms = tuple(term for term in bond_terms if term)

        except ValueError as exc:
            logger.debug("%s aborting evaluation of %s.", exc.args, name)
            self._unavailable_global_ops.add(name)
            return None

        # Process loop terms
        try:
            loop_terms = tuple(
                self.loop_term_from_descriptor(term_spec, graph, model, parms)
                for term_spec in op_descr["loop terms"]
            )
            loop_terms = tuple(term for term in loop_terms if term)

        except ValueError as exc:
            logger.debug("%s Aborting evaluation of %s.", exc.args, name)
            self._unavailable_global_ops.add(name)
            return None

        # Long-range terms. Their errors are not caught: an operator without
        # them would be silently wrong.
        builder = None
        if compact:
            # pylint: disable=import-outside-toplevel
            from qalma.operators.coupling import CouplingBuilder

            builder = CouplingBuilder(self)
        pair_terms = tuple(
            self.pair_term_from_descriptor(term_spec, graph, model, parms, builder)
            for term_spec in op_descr.get("pair terms", ())
        )
        pair_terms = tuple(term for term in pair_terms if term)

        interaction_terms = bond_terms + loop_terms + pair_terms
        if compact:
            return self._compact_operator(site_terms + interaction_terms, builder)
        if self.qubit_representation:
            result = self.combine_split_terms(site_terms + interaction_terms)
            self.operators["global_operators"][name] = result
            return result
        if interaction_terms:
            result = SumOperator(site_terms + interaction_terms, self, True)
        else:
            result = OneBodyOperator(site_terms, self, True)
        result = result.simplify()
        self.operators["global_operators"][name] = result
        logger.debug("  return operator of type %s.", str(type(result)))
        return result


def build_spin_chain(length: int = 2, field: float = 0.0) -> "SystemDescriptor":
    """Build a nn spin chain of length ``l`` in an external magnetic field."""
    parameters: Dict[str, Any] = {
        "L": length,
        "a": 1,
        "h": field,
        "J": 1,
        "Jz0": 1,
        "Jxy0": 1,
    }
    return build_system("chain lattice", "spin", **parameters)


def build_system(
    graph: GraphDescriptor | str = "chain lattice",
    model_name: str = "spin",
    models_lib_file: str = MODEL_LIB_FILE,
    lattice_lib_file: str = LATTICE_LIB_FILE,
    qubit_split: Optional[bool] = None,
    geometry_name: str | None = None,
    site_order: Union[str, Sequence[str]] = "lattice",
    **kwargs,
) -> SystemDescriptor:
    """Build a SystemDescriptor from a model and a lattice geometry.

    The function constructs a quantum system by combining a local model
    specification with a graph describing the connectivity of the system.

    The model is loaded from an ALPS XML model library using ``model_name``.
    The underlying graph is set by the ``graph`` attribute. It can be
    either an explicit ``GraphDescriptor`` object or loaded by name
    from an ALPS XML lattice library.

    A common set of model and geometry parameters is used in both
    constructions. Default parameter values are ``L=4``, ``J=1`` and
    ``a=1``, which can be overridden through additional keyword arguments.

    Parameters
    ----------
    graph : GraphDescriptor | str, default="chain lattice"
        Graph describing the system geometry and connectivity. If a
        ``GraphDescriptor`` object is provided, this graph is used directly.
        If a ``str`` is passed, it is used as the name of a graph to be
        loaded from ``lattice_lib_file``.

    model_name : str, default="spin"
        Name of the model specification in ``models_lib_file``. The
        corresponding entry is used to construct the local
        :class:`ModelDescriptor`.

    models_lib_file : str, default=MODEL_LIB_FILE
        Path to the ALPS XML file containing the model specifications.

    lattice_lib_file : str, default=LATTICE_LIB_FILE
        Path to the ALPS XML file containing the lattice and graph
        geometry specifications.

    qubit_split : bool or None, default=None
        Whether to represent local quantum degrees of freedom in terms
        of qubits, with one qubit per two-level quantum number. Fermionic
        degrees of freedom are mapped to qubits using the Jordan-Wigner
        transformation.

        If None, the default behavior of :class:`SystemDescriptor` is
        used. In particular, fermionic models whose local Hilbert spaces
        admit such a decomposition are represented using qubits.

    site_order : str or sequence of str, default="lattice"
        Order of the nodes of the graph, which fixes the order of the
        Jordan-Wigner strings of the fermions.

        * ``"lattice"``: the order in which the graph defines them. The chain
          of the matrix product states uses, by default, the natural order of
          the names.
        * ``"auto"``: an order in which the nodes linked by a bond are close
          to each other (spectral order of the graph, improved by moving one
          node at a time).
        * a sequence with all the node names, in the desired order.

        With ``"auto"`` or an explicit sequence, the same order is used by
        default for the chain of the matrix product states.

    **kwargs
        Additional model and geometry parameters. These are passed to
        both the model and graph constructors, overriding the default
        values ``L=4``, ``J=1`` and ``a=1``.

    Returns
    -------
    SystemDescriptor
        Descriptor of the resulting quantum system, combining the
        specified local model, graph geometry and parameter set.


    See Also
    --------
    SystemDescriptor
    ModelDescriptor
    GraphDescriptor
    """

    # pylint: disable=import-outside-toplevel
    from qalma.alpsmodels import model_from_alps_xml

    # pylint: disable=import-outside-toplevel
    from qalma.geometry import graph_from_alps_xml

    graph_spec: GraphDescriptor
    logger.info("loading model %s over graph %s.", model_name, str(graph))

    parms = {"L": 4, "J": 1, "a": 1}
    parms.update(kwargs)
    model = model_from_alps_xml(models_lib_file, model_name, parms)
    if geometry_name is not None:
        warnings.warn(
            "parameter ``geometry_name`` is deprecated. Please use ``graph`` instead.",
            DeprecationWarning,
        )
        graph = geometry_name

    if isinstance(graph, str):
        graph_spec = graph_from_alps_xml(lattice_lib_file, graph, parms)
    elif isinstance(graph, GraphDescriptor):
        graph_spec = graph
    else:
        raise ValueError(
            f"``graph`` attribute must be a str or a GraphDescriptor. Got {type(graph)}."
        )
    graph_spec = _order_graph(graph_spec, site_order)
    return SystemDescriptor(graph_spec, model, parms, qubit_split=qubit_split)


def _order_graph(
    graph: GraphDescriptor, site_order: Union[str, Sequence[str]]
) -> GraphDescriptor:
    """Return ``graph`` with its nodes in the order given by ``site_order``."""
    if isinstance(site_order, str) and site_order == "lattice":
        return graph
    nodes = list(graph.nodes)
    if isinstance(site_order, str):
        if site_order != "auto":
            raise ValueError(
                "site_order must be 'lattice', 'auto' or a sequence of node "
                f"names. Got {site_order!r}."
            )
        weights = graph_weights(
            nodes, (bond[:2] for bonds in graph.edges.values() for bond in bonds)
        )
        position = {node: pos for pos, node in enumerate(nodes)}
        natural = [position[node] for node in natural_sort(nodes)]
        order = optimal_order(weights, (natural, list(range(len(nodes)))))
        names = [nodes[pos] for pos in order]
    else:
        names = list(site_order)
        if len(names) != len(nodes) or set(names) != set(nodes):
            raise ValueError(
                "site_order must contain each node of the graph exactly once."
            )
    result = copy.copy(graph)
    result.nodes = {name: graph.nodes[name] for name in names}
    result.subgraphs = {}
    result.chain_order = True
    return result


def build_system_from_dims(dims_by_name: Dict[str, int]) -> SystemDescriptor:
    """Build a System from the dimension of each site.

    Parameters
    ----------
    dims_by_name: dict[str, int]
       a dictionary specifying the dimension of each site in the system.

    Return
    =======

    system: SystemDescriptor
        A system with the specified local sites.

    """
    model = qutip_model_from_dims(dims_by_name.values())
    sitebasis = model.site_basis
    sites = {name: sitebasis[f"dim={dim}"] for name, dim in dims_by_name.items()}
    graph = GraphDescriptor(
        "disconnected graph",
        {name: {"type": f"dim={dim}"} for name, dim in dims_by_name.items()},
        {},
        {},
    )
    return SystemDescriptor(graph, model, sites=sites)
