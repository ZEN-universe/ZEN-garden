"""Mask for capacity available by model year."""

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.masks.existing_capacity_mask import (
    ExistingCapacityMask,
)
from zen_garden.elements.technology.masks.potential_new_capacity_mask import (
    PotentialNewCapacityMask,
)
from zen_garden.model.component_types.mask import GenericMask


class CapacityAvailableMask(GenericMask):
    """Existing or potentially constructed capacity available by model year."""

    name = "capacity_available"
    indices = (SetTechnologies, SetLocation, SetYears)
    dependencies = (ExistingCapacityMask, PotentialNewCapacityMask)

    @classmethod
    def get_mask(cls, m):
        return m.mask(ExistingCapacityMask) | m.mask(PotentialNewCapacityMask)
