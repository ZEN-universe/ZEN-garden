from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.mask.storage_technology import StorageOperationMask
from zen_garden.model.component.parameter.storage_technology.flow_storage_inflow import (  # noqa: E501
    FlowStorageInflow,
)
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.flow_storage_spillage import (  # noqa: E501
    FlowStorageSpillage,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        # The lower bound 0 is the bound of the variable.
        return m.var(FlowStorageSpillage) - m.param(FlowStorageInflow) <= 0
