"""Energy-capacity additions for storage technologies."""

from zen_garden.elements.storage_technology.variables.capacity_addition_energy import (
    CapacityAdditionEnergy,
)
from zen_garden.model.component_types.expression import GenericExpression


class StorageEnergyCapacityAddition(GenericExpression):
    """Energy-capacity additions of storage technologies."""

    name = "storage_energy_capacity_addition"
    symbol = r"\Delta E^{\mathrm{stor}}"
    unit_category = {"energy_quantity": 1}
    indices = ("set_storage_technologies", "set_nodes", "set_years")
    formulation = r"\sym{capacity_addition_energy}"

    @staticmethod
    def define(m):
        return m.var(CapacityAdditionEnergy)
