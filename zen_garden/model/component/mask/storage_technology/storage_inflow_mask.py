"""Mask for nonzero exogenous storage inflow."""

import xarray as xr

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.parameter.storage_technology.flow_storage_inflow import (  # noqa: E501
    FlowStorageInflow,
)
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.energy_system.set_nodes import SetNodes
from zen_garden.model.component.set.energy_system.set_representative_hours import (
    SetRepresentativeHours,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.model_view import ModelViewProtocol


class StorageInflowMask(GenericMask):
    """Operational positions with nonzero exogenous storage inflow."""

    name = "storage_inflow"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        technologies = list(m.sets[SetStorageTechnologies])
        if not technologies:
            return xr.DataArray(
                False,
                coords={
                    "set_technologies": technologies,
                    "set_location": list(m.sets[SetNodes]),
                    "set_years": list(m.sets[SetYears]),
                    "set_representative_hours": list(m.sets[SetRepresentativeHours]),
                },
                dims=(
                    "set_technologies",
                    "set_location",
                    "set_years",
                    "set_representative_hours",
                ),
            )
        inflow = m.param(FlowStorageInflow)
        return (inflow.fillna(0) != 0).rename(
            {
                "set_storage_technologies": "set_technologies",
                "set_nodes": "set_location",
            }
        )
