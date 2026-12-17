"""Power-capacity addition mask."""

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


class PowerCapacityAdditionMask(GenericMask):
    """Eligible power-capacity additions without the capacity-type dimension."""

    name = "power_capacity_addition"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        return m.mask(CapacityAdditionEligibleMask)
