from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.storage_technology.storage_throughput import (  # noqa: E501
    StorageThroughput,
)
from zen_garden.model.component.mask.technology import PowerOperationMask
from zen_garden.model.component.parameter.technology.max_load import MaxLoad
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.model_view import ModelViewProtocol


class CapacityFactorStorageConstraint(GenericConstraint):
    """Limit charging plus discharging to the power capacity times the maximum load."""

    name = "constraint_capacity_factor_storage"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    masks = (PowerOperationMask,)
    formulation = (
        r"\sym[h,n,y,r]{storage_throughput} \le "
        r"\sym[h,n,y,r]{max_load} \, \sym[h,n,y]{capacity}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        available = m.param(MaxLoad, restrict=True) * m.var(Capacity, restrict=True)
        return available - m.expr(StorageThroughput, restrict=True) >= 0
