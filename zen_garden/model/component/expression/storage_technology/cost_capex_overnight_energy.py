from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.storage_technology.storage_overnight_capex_energy import (  # noqa: E501
    StorageOvernightCapexEnergy,
)
from zen_garden.model.component.mask.storage_technology import (
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.model_view import ModelViewProtocol


class CostCapexOvernightEnergy(GenericExpression):
    """Overnight cost of storage energy-capacity additions."""

    name = "cost_capex_overnight_energy"
    symbol = r"I^{\mathrm{E}}"
    unit_category = {"money": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    masks = (EnergyCapacityAdditionEligibleMask,)
    mask_default_value = 0.0
    formulation = r"\sym{storage_overnight_capex_energy}"

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(StorageOvernightCapexEnergy)
