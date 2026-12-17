"""Power-capacity additions for storage technologies."""

from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.elements.technology.variables.capacity_addition import CapacityAddition
from zen_garden.model.component.expression.expression import GenericExpression


class StoragePowerCapacityAddition(GenericExpression):
    """Power-capacity additions of storage technologies."""

    name = "storage_power_capacity_addition"
    symbol = r"\Delta K^{\mathrm{stor}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = r"\sym[h,n,y]{capacity_addition}"

    @staticmethod
    def define(m):
        return m.var(CapacityAddition, restrict=True)
