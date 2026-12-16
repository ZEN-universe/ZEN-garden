"""Capacity-addition mask reduced across capacity types."""

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.masks.capacity_addition_eligible_mask import (
    CapacityAdditionEligibleMask,
)
from zen_garden.model.component_types.mask import GenericMask


class CapacityAdditionAnyTypeMask(GenericMask):
    """Addition eligibility reduced across power and energy capacity types."""

    name = "capacity_addition_any_type"
    indices = (SetTechnologies, SetLocation, SetYears)
    dependencies = (CapacityAdditionEligibleMask,)

    @classmethod
    def get_mask(cls, m):
        return m.mask(CapacityAdditionEligibleMask)
