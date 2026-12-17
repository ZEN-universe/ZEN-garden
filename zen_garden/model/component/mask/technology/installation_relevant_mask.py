"""Mask for installation binaries with a nonzero model role."""

import numpy as np
import xarray as xr

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.parameter.technology.capacity_addition_max import (
    CapacityAdditionMax,
)
from zen_garden.model.component.parameter.technology.capacity_addition_min import (
    CapacityAdditionMin,
)
from zen_garden.model.component.parameter.technology.capacity_limit import CapacityLimit
from zen_garden.model.component.parameter.transport_technology.capex_per_distance_transport import (  # noqa: E501
    CapexPerDistanceTransport,
)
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
from zen_garden.model.model_view import ModelViewProtocol


class InstallationRelevantMask(GenericMask):
    """Positions where the installation binary has a nonzero model role."""

    name = "installation_relevant"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        mask = xr.zeros_like(m.param(CapacityLimit), dtype=bool)
        minimum = m.param(CapacityAdditionMin)
        maximum = m.param(CapacityAdditionMax)
        mask |= minimum.notnull() & (minimum != 0)
        mask |= maximum.notnull() & np.isfinite(maximum) & (maximum != 0)

        technologies = list(m.sets[SetTransportTechnologies])
        if technologies:
            edges = list(m.sets[SetEdges])
            distance_cost = (
                m.param(Distance).loc[technologies, edges]
                * m.param(CapexPerDistanceTransport).loc[technologies, edges]
                != 0
            ).rename(
                {
                    "set_transport_technologies": "set_technologies",
                    "set_edges": "set_location",
                }
            )
            mask.loc[technologies, edges, :] |= distance_cost
        return mask
