"""A ProductOperator does not copy the site dimensions of its system."""

from qalma import graph_from_alps_xml, model_from_alps_xml
from qalma.model import SystemDescriptor


def test_product_operator_shares_system_dimensions():
    graph = graph_from_alps_xml(name="open chain lattice", parms={"L": 6, "a": 1})
    system = SystemDescriptor(
        graph, model_from_alps_xml(name="spin"), {"Jz": 1.0, "Jxy": 1.0}
    )
    site_a, site_b = sorted(system.sites)[:2]
    op = system.site_operator("Sz", site_a) * system.site_operator("Sz", site_b)
    assert op.system.dimensions is system.dimensions
    assert op.dimensions is system.dimensions
