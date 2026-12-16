from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.expressions.storage_overnight_capex_energy import (  # noqa: E501
    StorageOvernightCapexEnergy,
)
from zen_garden.elements.storage_technology.masks import (
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component_types.expression import GenericExpression


class CostCapexOvernightEnergy(GenericExpression):
    """Overnight cost of storage energy-capacity additions."""

    name = "cost_capex_overnight_energy"
    symbol = r"I^{\mathrm{E}}"
    unit_category = {"money": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    dependencies = (StorageOvernightCapexEnergy,)
    masks = (EnergyCapacityAdditionEligibleMask,)
    mask_default_value = 0.0
    formulation = r"\sym{storage_overnight_capex_energy}"

    @staticmethod
    def define(m):
        return m.expr(StorageOvernightCapexEnergy)
