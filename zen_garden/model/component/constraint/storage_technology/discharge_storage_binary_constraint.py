from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.storage_technology.charging_mode_capacity_limit import (  # noqa: E501
    ChargingModeCapacityLimit,
)
from zen_garden.model.component.expression.storage_technology.storage_power_capacity_limit import (  # noqa: E501
    StoragePowerCapacityLimit,
)
from zen_garden.model.component.mask.technology import PowerOperationMask
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.flow_storage_discharge import (  # noqa: E501
    FlowStorageDischarge,
)
from zen_garden.model.model_view import ModelViewProtocol


class DischargeStorageBinaryConstraint(GenericConstraint):
    """Allow discharging only while the storage charging mode is inactive."""

    name = "constraint_discharge_storage_binary"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    masks = (PowerOperationMask,)
    formulation = (
        r"\sym{flow_storage_discharge} + \sym{charging_mode_capacity_limit} "
        r"\le \sym{storage_power_capacity_limit}"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        return m.config.system.storage_charge_discharge_binary

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.var(FlowStorageDischarge) + m.expr(
            ChargingModeCapacityLimit
        ) <= m.expr(StoragePowerCapacityLimit)
