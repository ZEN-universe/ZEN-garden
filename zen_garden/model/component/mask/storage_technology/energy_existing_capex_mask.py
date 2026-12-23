from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.storage_technology._utils import (
    canonical_storage_array,
)
from zen_garden.model.component.parameter.storage_technology.existing_capex_energy import (  # noqa: E501
    ExistingCapexEnergy,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class EnergyExistingCapexMask(GenericMask):
    """Outstanding CAPEX from existing storage energy capacity."""

    name = "energy_existing_capex"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        existing = m.param(ExistingCapexEnergy)
        return canonical_storage_array(existing.fillna(0) != 0)
