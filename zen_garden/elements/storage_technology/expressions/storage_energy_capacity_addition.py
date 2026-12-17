"""Energy-capacity additions for storage technologies."""

from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.variables.capacity_addition_energy import (
    CapacityAdditionEnergy,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.expression.expression import GenericExpression


class StorageEnergyCapacityAddition(GenericExpression):
    """Energy-capacity additions of storage technologies."""

    name = "storage_energy_capacity_addition"
    symbol = r"\Delta E^{\mathrm{stor}}"
    unit_category = {"energy_quantity": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = r"\sym{capacity_addition_energy}"

    @staticmethod
    def define(m):
        return m.var(CapacityAdditionEnergy)
