from zen_garden.elements.storage_technology.expressions.storage_throughput import (
    StorageThroughput,
)
from zen_garden.elements.technology.masks import PowerOperationMask
from zen_garden.elements.technology.parameters.max_load import MaxLoad
from zen_garden.elements.technology.variables.capacity import Capacity
from zen_garden.model.component_types.constraint import GenericConstraint


class CapacityFactorStorageConstraint(GenericConstraint):
    """Limit charging plus discharging to the power capacity times the maximum load."""

    name = "constraint_capacity_factor_storage"
    indices = (
        "set_storage_technologies",
        "set_nodes",
        "set_years",
        "set_representative_hours",
    )
    masks = (PowerOperationMask,)
    formulation = (
        r"\sym[h,n,y,r]{storage_throughput} \le "
        r"\sym[h,n,y,r]{max_load} \, \sym[h,n,y]{capacity}"
    )

    @staticmethod
    def define(m):
        available = m.param(MaxLoad, restrict=True) * m.var(Capacity, restrict=True)
        return available - m.expr(StorageThroughput, restrict=True) >= 0
