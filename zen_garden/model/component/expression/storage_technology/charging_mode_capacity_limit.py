"""Storage capacity available while the charging binary is active."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.storage_technology.storage_power_capacity_limit import (  # noqa: E501
    StoragePowerCapacityLimit,
)
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.charge_storage_binary import (  # noqa: E501
    ChargeStorageBinary,
)
from zen_garden.model.model_view import ModelViewProtocol


class ChargingModeCapacityLimit(GenericExpression):
    """Storage power-capacity limit where the charging-mode binary is active."""

    name = "charging_mode_capacity_limit"
    symbol = r"\overline{K}^{\mathrm{ch}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = (
        r"\sym[h,n,y]{storage_power_capacity_limit} \, \sym{charge_storage_binary}"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        return m.config.system.storage_charge_discharge_binary

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.var(ChargeStorageBinary) * m.expr(StoragePowerCapacityLimit)
