from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.mask.storage_technology._utils import (
    canonical_storage_array,
)
from zen_garden.model.component.parameter.storage_technology.existing_capacities_energy import (  # noqa: E501
    ExistingCapacitiesEnergy,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class EnergyExistingCapacityMask(GenericMask):
    """Existing storage energy capacity available by node and year."""

    name = "energy_existing_capacity"
    indices = (SetTechnologies, SetLocation, SetYears)

    @classmethod
    def get_mask(cls, m: ModelViewProtocol):
        existing = m.param(ExistingCapacitiesEnergy)
        return canonical_storage_array(existing.fillna(0) > 0)
