"""Mask for transport routes with finite distance."""

import numpy as np
import xarray as xr

from zen_garden.elements.energy_system.sets import SetLocation, SetTechnologies
from zen_garden.elements.energy_system.sets.set_edges import SetEdges
from zen_garden.elements.technology.sets.set_transport_technologies import (
    SetTransportTechnologies,
)
from zen_garden.elements.transport_technology.parameters.distance import Distance
from zen_garden.model.component_types.mask import GenericMask


class FiniteTransportRouteMask(GenericMask):
    """Transport routes with finite distance."""

    name = "finite_transport_route"
    indices = (SetTechnologies, SetLocation)

    @classmethod
    def get_mask(cls, m):
        technologies = list(m.sets[SetTransportTechnologies])
        edges = list(m.sets[SetEdges])
        mask = xr.DataArray(
            False,
            coords={"set_technologies": technologies, "set_location": edges},
            dims=("set_technologies", "set_location"),
        )
        if technologies:
            mask.loc[technologies, edges] = np.isfinite(
                m.param(Distance).loc[technologies, edges]
            ).data
        return mask
