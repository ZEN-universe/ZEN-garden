"""Energy-capacity additions for storage technologies."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


class StorageEnergyCapacityAddition(GenericExpression):
    """Energy-capacity additions of storage technologies."""

    name = "storage_energy_capacity_addition"
    symbol = r"\Delta E^{\mathrm{stor}}"
    unit_category = {"energy_quantity": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = r"\sym{capacity_addition_energy}"

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.var(CapacityAdditionEnergy)
