"""Storage capacity available while the charging binary is active."""

from zen_garden.elements.storage_technology.expressions.storage_power_capacity_limit import (  # noqa: E501
    StoragePowerCapacityLimit,
)
from zen_garden.elements.storage_technology.variables.charge_storage_binary import (
    ChargeStorageBinary,
)
from zen_garden.model.component_types.expression import GenericExpression


class ChargingModeCapacityLimit(GenericExpression):
    """Storage power-capacity limit where the charging-mode binary is active."""

    name = "charging_mode_capacity_limit"
    symbol = r"\overline{K}^{\mathrm{ch}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        "set_storage_technologies",
        "set_nodes",
        "set_years",
        "set_representative_hours",
    )
    dependencies = (StoragePowerCapacityLimit,)
    formulation = (
        r"\sym[h,n,y]{storage_power_capacity_limit} \, \sym{charge_storage_binary}"
    )

    @classmethod
    def should_construct(cls, model_constructor):
        return model_constructor.config.system.storage_charge_discharge_binary

    @staticmethod
    def define(m):
        return m.var(ChargeStorageBinary) * m.expr(StoragePowerCapacityLimit)
