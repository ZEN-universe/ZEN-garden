from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.storage_technology.expressions.charging_mode_capacity_limit import (  # noqa: E501
    ChargingModeCapacityLimit,
)
from zen_garden.elements.storage_technology.variables.flow_storage_charge import (
    FlowStorageCharge,
)
from zen_garden.elements.technology.masks import PowerOperationMask
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.constraint.constraint import GenericConstraint


class ChargeStorageBinaryConstraint(GenericConstraint):
    """Allow charging only while the storage charging mode is active."""

    name = "constraint_charge_storage_binary"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    masks = (PowerOperationMask,)
    formulation = r"\sym{flow_storage_charge} \le \sym{charging_mode_capacity_limit}"

    @classmethod
    def should_construct(cls, m):
        return m.config.system.storage_charge_discharge_binary

    @staticmethod
    def define(m):
        return m.var(FlowStorageCharge) <= m.expr(ChargingModeCapacityLimit)
