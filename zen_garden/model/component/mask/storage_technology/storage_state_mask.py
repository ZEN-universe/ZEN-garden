"""Mask for storage state variables and constraints."""

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.storage_technology.energy_capacity_available_mask import (  # noqa: E501
    EnergyCapacityAvailableMask,
)
from zen_garden.model.component.mask.storage_technology.storage_inflow_mask import (
    StorageInflowMask,
)
from zen_garden.model.component.mask.technology import CapacityAvailableMask
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetRepresentativeHoursStorage,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.energy_system.set_nodes import SetNodes
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.model_view import ModelViewProtocol


class StorageStateMask(GenericMask):
    """Storage states required for a year containing capacity or inflow."""

    name = "storage_state"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHoursStorage,
    )

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        power_available = m.mask(CapacityAvailableMask)
        energy_available = m.mask(EnergyCapacityAvailableMask)
        inflow = m.mask(StorageInflowMask)
        storage_technologies = list(m.sets[SetStorageTechnologies])
        nodes = list(m.sets[SetNodes])
        valid_storage_hours = m.sets.resolve_indices(
            [
                "set_storage_technologies",
                "set_nodes",
                "set_years",
                "set_representative_hours_storage",
            ]
        ).structural_mask.rename(
            {
                "set_storage_technologies": "set_technologies",
                "set_nodes": "set_location",
            }
        )
        if not storage_technologies:
            return valid_storage_hours
        year_active = power_available.sel(
            set_technologies=storage_technologies,
            set_location=nodes,
        ) | energy_available.sel(
            set_technologies=storage_technologies,
            set_location=nodes,
        )
        year_active |= inflow.any("set_representative_hours")
        return valid_storage_hours & year_active
