"""Power-capacity limit for storage operation."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.technology.capacity_limit import CapacityLimit
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.model_view import ModelViewProtocol


class StoragePowerCapacityLimit(GenericExpression):
    """Power-capacity limits of storage technologies."""

    name = "storage_power_capacity_limit"
    symbol = r"\overline{k}^{\mathrm{stor}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = r"\sym[h,n,y]{capacity_limit}"

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.param(CapacityLimit, restrict=True)
