"""Power-capacity availability mask by year."""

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


class PowerCapacityYearMask(GenericMask):
    """Power-capacity availability without the capacity-type dimension."""

    name = "power_capacity_year"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        return m.mask(CapacityAvailableMask)
