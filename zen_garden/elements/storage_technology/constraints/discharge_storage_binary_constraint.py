from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.storage_technology.expressions.charging_mode_capacity_limit import (  # noqa: E501
    ChargingModeCapacityLimit,
)
from zen_garden.elements.storage_technology.expressions.storage_power_capacity_limit import (  # noqa: E501
    StoragePowerCapacityLimit,
)
from zen_garden.elements.storage_technology.variables.flow_storage_discharge import (
    FlowStorageDischarge,
)
from zen_garden.elements.technology.masks import PowerOperationMask
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component_types.constraint import GenericConstraint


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
    def should_construct(cls, model_constructor):
        return model_constructor.config.system.storage_charge_discharge_binary

    @staticmethod
    def define(m):
        return m.var(FlowStorageDischarge) + m.expr(
            ChargingModeCapacityLimit
        ) <= m.expr(StoragePowerCapacityLimit)
