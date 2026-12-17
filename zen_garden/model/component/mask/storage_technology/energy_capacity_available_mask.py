from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.storage_technology.energy_existing_capacity_mask import (  # noqa: E501
    EnergyExistingCapacityMask,
)
from zen_garden.model.component.mask.storage_technology.energy_potential_new_capacity_mask import (  # noqa: E501
    EnergyPotentialNewCapacityMask,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class EnergyCapacityAvailableMask(GenericMask):
    """Existing or potentially constructed storage energy capacity."""

    name = "energy_capacity_available"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        return m.mask(EnergyExistingCapacityMask) | m.mask(
            EnergyPotentialNewCapacityMask
        )
