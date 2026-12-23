from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.storage_technology.charging_mode_capacity_limit import (  # noqa: E501
    ChargingModeCapacityLimit,
)
from zen_garden.model.component.mask.technology import PowerOperationMask
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.flow_storage_charge import (
    FlowStorageCharge,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def should_construct(cls, m: ModelViewProtocol):
        return m.config.system.storage_charge_discharge_binary

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.var(FlowStorageCharge) <= m.expr(ChargingModeCapacityLimit)
