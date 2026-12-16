from zen_garden.elements.storage_technology.expressions.capacity_previous_energy import (  # noqa: E501
    CapacityPreviousEnergy,
)
from zen_garden.elements.storage_technology.masks import EnergyCapacityAvailableMask
from zen_garden.model.component_types.constraint import GenericConstraint


class StorageEnergyLifetimePreviousConstraint(GenericConstraint):
    """Keep beginning-of-year storage energy capacity non-negative."""

    name = "constraint_storage_energy_lifetime_previous"
    indices = ("set_storage_technologies", "set_nodes", "set_years")
    masks = (EnergyCapacityAvailableMask,)
    formulation = r"\sym{capacity_previous_energy} \ge 0"

    @staticmethod
    def define(m):
        return m.expr(CapacityPreviousEnergy) >= 0
