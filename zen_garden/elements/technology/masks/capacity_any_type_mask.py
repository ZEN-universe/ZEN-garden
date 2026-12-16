"""Capacity-availability mask reduced across capacity types."""

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.masks.capacity_available_mask import (
    CapacityAvailableMask,
)
from zen_garden.model.component_types.mask import GenericMask


class CapacityAnyTypeMask(GenericMask):
    """Capacity availability reduced across power and energy capacity types."""

    name = "capacity_any_type"
    indices = (SetTechnologies, SetLocation, SetYears)
    dependencies = (CapacityAvailableMask,)

    @classmethod
    def get_mask(cls, m):
        return m.mask(CapacityAvailableMask)
