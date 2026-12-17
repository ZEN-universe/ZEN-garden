"""Overnight CAPEX of storage energy-capacity additions."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.storage_technology.capex_specific_storage_energy import (  # noqa: E501
    CapexSpecificStorageEnergy,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        return m.param(CapexSpecificStorageEnergy) * m.var(CapacityAdditionEnergy)
