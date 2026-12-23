"""Mask for transport routes with finite distance."""

import numpy as np
import xarray as xr

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.parameter.transport_technology.distance import Distance
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.energy_system.set_edges import SetEdges
from zen_garden.model.component.set.technology.set_transport_technologies import (
    SetTransportTechnologies,
)
from zen_garden.model.model_view import ModelViewProtocol


class FiniteTransportRouteMask(GenericMask):
    """Transport routes with finite distance."""

    name = "finite_transport_route"
    indices = (SetTechnologies, SetLocation)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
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
