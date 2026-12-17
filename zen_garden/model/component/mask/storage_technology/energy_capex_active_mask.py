from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.storage_technology.energy_existing_capex_mask import (  # noqa: E501
    EnergyExistingCapexMask,
)
from zen_garden.model.component.mask.storage_technology.energy_modeled_capex_mask import (  # noqa: E501
    EnergyModeledCapexMask,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class EnergyCapexActiveMask(GenericMask):
    """Existing or modeled storage-energy CAPEX active in a modeled year."""

    name = "energy_capex_active"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        return m.mask(EnergyExistingCapexMask) | m.mask(EnergyModeledCapexMask)
