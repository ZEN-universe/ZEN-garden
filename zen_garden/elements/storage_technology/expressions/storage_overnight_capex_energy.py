"""Overnight CAPEX of storage energy-capacity additions."""

from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.parameters.capex_specific_storage_energy import (  # noqa: E501
    CapexSpecificStorageEnergy,
)
from zen_garden.elements.storage_technology.variables.capacity_addition_energy import (
    CapacityAdditionEnergy,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.expression.expression import GenericExpression


class StorageOvernightCapexEnergy(GenericExpression):
    """Investment cost of storage energy-capacity additions."""

    name = "storage_overnight_capex_energy"
    symbol = r"I^{\mathrm{stor,E}}"
    unit_category = {"money": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = (
        r"\sym{capex_specific_storage_energy} \, \sym{capacity_addition_energy}"
    )

    @staticmethod
    def define(m):
        return m.param(CapexSpecificStorageEnergy) * m.var(CapacityAdditionEnergy)
