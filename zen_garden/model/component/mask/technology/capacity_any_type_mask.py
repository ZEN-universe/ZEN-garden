"""Capacity-availability mask reduced across capacity types."""

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.technology.capacity_available_mask import (
    CapacityAvailableMask,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityAnyTypeMask(GenericMask):
    """Capacity availability reduced across power and energy capacity types."""

    name = "capacity_any_type"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        return m.mask(CapacityAvailableMask)
