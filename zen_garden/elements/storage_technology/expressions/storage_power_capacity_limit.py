"""Power-capacity limit for storage operation."""

from zen_garden.elements.technology.parameters.capacity_limit import CapacityLimit
from zen_garden.model.component_types.expression import GenericExpression


class StoragePowerCapacityLimit(GenericExpression):
    """Power-capacity limits of storage technologies."""

    name = "storage_power_capacity_limit"
    symbol = r"\overline{k}^{\mathrm{stor}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = ("set_storage_technologies", "set_nodes", "set_years")
    formulation = r"\sym[h,n,y]{capacity_limit}"

    @staticmethod
    def define(m):
        return m.param(CapacityLimit, restrict=True)
