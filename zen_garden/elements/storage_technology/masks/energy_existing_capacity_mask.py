from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.storage_technology.masks._utils import canonical_storage_array
from zen_garden.elements.storage_technology.parameters.existing_capacities_energy import (  # noqa: E501
    ExistingCapacitiesEnergy,
)
from zen_garden.model.component_types.mask import GenericMask


class EnergyExistingCapacityMask(GenericMask):
    """Existing storage energy capacity available by node and year."""

    name = "energy_existing_capacity"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m):
        existing = m.param(ExistingCapacitiesEnergy)
        return canonical_storage_array(existing.fillna(0) > 0)
