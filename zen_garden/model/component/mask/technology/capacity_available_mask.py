"""Mask for capacity available by model year."""

from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.technology.existing_capacity_mask import (
    ExistingCapacityMask,
)
from zen_garden.model.component.mask.technology.potential_new_capacity_mask import (
    PotentialNewCapacityMask,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityAvailableMask(GenericMask):
    """Existing or potentially constructed capacity available by model year."""

    name = "capacity_available"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        return m.mask(ExistingCapacityMask) | m.mask(PotentialNewCapacityMask)
