"""Transport capacity proposed on unavailable edges."""

import numpy as np

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.energy_system.sets.set_edges import SetEdges
from zen_garden.elements.technology.sets.set_transport_technologies import (
    SetTransportTechnologies,
)
from zen_garden.elements.technology.variables.capacity_addition import CapacityAddition
from zen_garden.elements.transport_technology.parameters.distance import Distance
from zen_garden.model.component_types.expression import GenericExpression


class TransportCapacityOnUnavailableEdges(GenericExpression):
    """Transport capacity additions on edges whose distance is infinite."""

    name = "transport_capacity_on_unavailable_edges"
    symbol = r"\Delta K^{\mathrm{unavail}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\sym{capacity_addition} \quad \text{if } h \in "
        r"\set{set_transport_technologies},\ p \in \set{set_edges},\ "
        r"\sym[h,p]{distance} = \infty"
    )

    @classmethod
    def should_construct(cls, model_constructor):
        """Return whether transport technologies exist in the model."""
        return bool(model_constructor.optimization_model.sets[SetTransportTechnologies])

    @staticmethod
    def define(m):
        addition = m.var(CapacityAddition).sel(
            set_technologies=m.sets[SetTransportTechnologies],
            set_location=m.sets[SetEdges],
        )
        unavailable = np.isinf(
            m.param(Distance).rename(
                set_transport_technologies="set_technologies",
                set_edges="set_location",
            )
        )
        return addition.where(unavailable)
