from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.storage_technology.masks._utils import canonical_storage_array
from zen_garden.elements.storage_technology.parameters.existing_capex_energy import (
    ExistingCapexEnergy,
)
from zen_garden.model.component_types.mask import GenericMask


class EnergyExistingCapexMask(GenericMask):
    """Outstanding CAPEX from existing storage energy capacity."""

    name = "energy_existing_capex"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m):
        existing = m.param(ExistingCapexEnergy)
        return canonical_storage_array(existing.fillna(0) != 0)
