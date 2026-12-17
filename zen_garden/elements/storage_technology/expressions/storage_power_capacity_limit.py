"""Power-capacity limit for storage operation."""

from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.technology.parameters.capacity_limit import CapacityLimit
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.expression.expression import GenericExpression


class StoragePowerCapacityLimit(GenericExpression):
    """Power-capacity limits of storage technologies."""

    name = "storage_power_capacity_limit"
    symbol = r"\overline{k}^{\mathrm{stor}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = r"\sym[h,n,y]{capacity_limit}"

    @staticmethod
    def define(m):
        return m.param(CapacityLimit, restrict=True)
