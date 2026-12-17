"""Capacity-addition mask reduced across capacity types."""

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.technology.capacity_addition_eligible_mask import (
    CapacityAdditionEligibleMask,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityAdditionAnyTypeMask(GenericMask):
    """Addition eligibility reduced across power and energy capacity types."""

    name = "capacity_addition_any_type"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        return m.mask(CapacityAdditionEligibleMask)
