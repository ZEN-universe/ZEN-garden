"""Transport capacity proposed on unavailable edges."""

import numpy as np

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.transport_technology.distance import Distance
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
from zen_garden.model.model_view import ModelViewProtocol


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
    def should_construct(cls, m: ModelViewProtocol):
        """Return whether transport technologies exist in the model."""
        return bool(m.sets[SetTransportTechnologies])

    @staticmethod
    def define(m: ModelViewProtocol):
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
