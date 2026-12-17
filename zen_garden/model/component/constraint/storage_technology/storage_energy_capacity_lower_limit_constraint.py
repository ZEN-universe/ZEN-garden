from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.masks import EnergyCapacityAvailableMask
from zen_garden.elements.storage_technology.parameters.capacity_lower_limit_energy import (  # noqa: E501
    CapacityLowerLimitEnergy,
)
from zen_garden.elements.storage_technology.variables.capacity_energy import (
    CapacityEnergy,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.constraint.constraint import GenericConstraint


class StorageEnergyCapacityLowerLimitConstraint(GenericConstraint):
    """Keep storage energy capacity above its configured minimum."""

    name = "constraint_storage_energy_capacity_lower_limit"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    masks = (EnergyCapacityAvailableMask,)
    formulation = (
        r"\sym{capacity_energy} \ge \sym{capacity_lower_limit_energy} \quad "
        r"\text{if } \sym{capacity_lower_limit_energy} > 0"
    )

    @staticmethod
    def define(m):
        lower_limit = m.param(CapacityLowerLimitEnergy)
        mask = lower_limit > 0.0
        return m.var(CapacityEnergy).where(mask) >= lower_limit.where(mask, 0.0)
