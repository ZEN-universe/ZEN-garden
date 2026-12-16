from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.storage_technology.masks.energy_existing_capex_mask import (
    EnergyExistingCapexMask,
)
from zen_garden.elements.storage_technology.masks.energy_modeled_capex_mask import (
    EnergyModeledCapexMask,
)
from zen_garden.model.component_types.mask import GenericMask


class EnergyCapexActiveMask(GenericMask):
    """Existing or modeled storage-energy CAPEX active in a modeled year."""

    name = "energy_capex_active"
    indices = (SetTechnologies, SetLocation, SetYears)
    dependencies = (EnergyExistingCapexMask, EnergyModeledCapexMask)

    @classmethod
    def get_mask(cls, m):
        return m.mask(EnergyExistingCapexMask) | m.mask(EnergyModeledCapexMask)
