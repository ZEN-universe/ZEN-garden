from zen_garden.model.component.helper.technology.capacity_bounds import (
    on_off_capacity_upper_bound,
)
from zen_garden.model.component.mask.storage_technology.energy_capacity_available_mask import (  # noqa: E501
    EnergyCapacityAvailableMask,
)
from zen_garden.model.component.parameter.storage_technology.capacity_addition_max_energy import (  # noqa: E501
    CapacityAdditionMaxEnergy,
)
from zen_garden.model.component.parameter.storage_technology.capacity_existing_energy import (  # noqa: E501
    CapacityExistingEnergy,
)
from zen_garden.model.component.parameter.storage_technology.capacity_limit_energy import (  # noqa: E501
    CapacityLimitEnergy,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.model_view import ModelViewProtocol


class CapacityEnergy(GenericVariable):
    """Installed energy capacity of a storage technology."""

    name = "capacity_energy"
    symbol = r"E"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Installed energy capacity of storage technology h at node n in year y."
    unit_category = {"energy_quantity": 1}
    masks = (EnergyCapacityAvailableMask,)
    mask_default_value = 0.0

    lower = 0.0

    @classmethod
    def get_bounds(cls, m: ModelViewProtocol):
        """Return finite upper bounds for technologies with on/off operation."""
        return cls.lower, on_off_capacity_upper_bound(
            m,
            existing=CapacityExistingEnergy,
            addition_max=CapacityAdditionMaxEnergy,
            limit=CapacityLimitEnergy,
        )
