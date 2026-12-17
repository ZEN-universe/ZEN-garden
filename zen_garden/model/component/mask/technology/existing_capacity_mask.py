"""Mask for capacity committed outside the optimization decisions."""

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.parameter.technology.existing_capacities import (
    ExistingCapacities,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class ExistingCapacityMask(GenericMask):
    """Capacity committed outside the current optimization decisions."""

    name = "existing_capacity"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        existing = m.param(ExistingCapacities)
        return existing.fillna(0) > 0
