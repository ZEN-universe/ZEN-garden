from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.storage_technology.capacity_previous_energy import (  # noqa: E501
    CapacityPreviousEnergy,
)
from zen_garden.model.component.mask.storage_technology import (
    EnergyCapacityAvailableMask,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies


class StorageEnergyLifetimePreviousConstraint(GenericConstraint):
    """Keep beginning-of-year storage energy capacity non-negative."""

    name = "constraint_storage_energy_lifetime_previous"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    masks = (EnergyCapacityAvailableMask,)
    formulation = r"\sym{capacity_previous_energy} \ge 0"

    @staticmethod
    def define(m):
        return m.expr(CapacityPreviousEnergy) >= 0
