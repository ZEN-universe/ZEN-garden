"""Overnight CAPEX of transport-capacity additions."""

import numpy as np

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.transport_technology.capex_specific_transport import (  # noqa: E501
    CapexSpecificTransport,
)
from zen_garden.model.component.parameter.transport_technology.distance import Distance
from zen_garden.model.component.parameter.transport_technology.transport_capex_distance import (  # noqa: E501
    TransportCapexDistance,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.energy_system.set_edges import SetEdges
from zen_garden.model.component.set.technology.set_transport_technologies import (
    SetTransportTechnologies,
)
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.component.variable.technology.technology_installation import (
    TechnologyInstallation,
)
from zen_garden.model.model_view import ModelViewProtocol


class TransportOvernightCapex(GenericExpression):
    """Fixed and distance-dependent investment cost of transport additions."""

    name = "transport_overnight_capex"
    symbol = r"I^{\mathrm{trans}}"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\sym[h,p,y]{capex_specific_transport} \, \sym{capacity_addition} "
        r"+ \sym[h,p,y]{transport_capex_distance} \, \sym{technology_installation} "
        r"\quad \text{if } h \in \set{set_transport_technologies},\ "
        r"p \in \set{set_edges},\ \sym[h,p]{distance} < \infty"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        """Return whether transport technologies exist in the model."""
        return bool(m.sets[SetTransportTechnologies])

    @staticmethod
    def define(m: ModelViewProtocol):
        selection = {
            "set_technologies": m.sets[SetTransportTechnologies],
            "set_location": m.sets[SetEdges],
        }
        renames = {
            "set_transport_technologies": "set_technologies",
            "set_edges": "set_location",
        }
        addition = m.var(CapacityAddition).sel(selection)
        installation = m.var(TechnologyInstallation).sel(selection)
        fixed = m.param(CapexSpecificTransport).rename(renames)
        distance_cost = m.param(TransportCapexDistance).rename(renames)
        available = ~np.isinf(m.param(Distance).rename(renames))
        return (fixed * addition + distance_cost * installation).where(available)
