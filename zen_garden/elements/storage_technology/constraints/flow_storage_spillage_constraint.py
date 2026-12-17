from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.storage_technology.masks import StorageOperationMask
from zen_garden.elements.storage_technology.parameters.flow_storage_inflow import (
    FlowStorageInflow,
)
from zen_garden.elements.storage_technology.variables.flow_storage_spillage import (
    FlowStorageSpillage,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.constraint.constraint import GenericConstraint


class FlowStorageSpillageConstraint(GenericConstraint):
    """Limit storage spillage to the exogenous storage inflow."""

    name = "constraint_flow_storage_spillage"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    masks = (StorageOperationMask,)
    formulation = r"\sym{flow_storage_spillage} \le \sym{flow_storage_inflow}"

    @staticmethod
    def define(m):
        # The lower bound 0 is the bound of the variable.
        return m.var(FlowStorageSpillage) - m.param(FlowStorageInflow) <= 0
