"""Power-capacity addition mask."""

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.masks.capacity_addition_eligible_mask import (
    CapacityAdditionEligibleMask,
)
from zen_garden.model.component_types.mask import GenericMask


class PowerCapacityAdditionMask(GenericMask):
    """Eligible power-capacity additions without the capacity-type dimension."""

    name = "power_capacity_addition"
    indices = (SetTechnologies, SetLocation, SetYears)
    dependencies = (CapacityAdditionEligibleMask,)

    @classmethod
    def get_mask(cls, m):
        return m.mask(CapacityAdditionEligibleMask)
