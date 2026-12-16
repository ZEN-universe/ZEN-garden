"""Net carrier supply at each model node."""

from zen_garden.elements.carrier.expressions.nodal_conversion_consumption import (
    NodalConversionConsumption,
)
from zen_garden.elements.carrier.expressions.nodal_conversion_production import (
    NodalConversionProduction,
)
from zen_garden.elements.carrier.expressions.nodal_storage_charging import (
    NodalStorageCharging,
)
from zen_garden.elements.carrier.expressions.nodal_storage_discharging import (
    NodalStorageDischarging,
)
from zen_garden.elements.carrier.expressions.nodal_transport_inflow import (
    NodalTransportInflow,
)
from zen_garden.elements.carrier.expressions.nodal_transport_outflow import (
    NodalTransportOutflow,
)
from zen_garden.elements.carrier.variables.flow_export import FlowExport
from zen_garden.elements.carrier.variables.flow_import import FlowImport
from zen_garden.elements.carrier.variables.shed_demand import ShedDemand
from zen_garden.elements.energy_system.sets import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.algebra import combine
from zen_garden.model.component_types.expression import GenericExpression


class NodalNetSupply(GenericExpression):
    """Combine all production, consumption, trade, and storage flows."""

    name = "nodal_net_supply"
    symbol = r"F^{\mathrm{net}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    dependencies = (
        NodalConversionConsumption,
        NodalConversionProduction,
        NodalTransportInflow,
        NodalTransportOutflow,
        NodalStorageCharging,
        NodalStorageDischarging,
    )
    formulation = (
        r"\sym{nodal_conversion_production} - \sym{nodal_conversion_consumption}"
        r" + \sym{nodal_transport_inflow} - \sym{nodal_transport_outflow}"
        r" - \sym{nodal_storage_charging} + \sym{nodal_storage_discharging}"
        r" + \sym{flow_import} - \sym{flow_export} + \sym{shed_demand}"
    )

    @staticmethod
    def define(m):
        return combine(
            m.expr(NodalConversionProduction),
            -m.expr(NodalConversionConsumption),
            m.expr(NodalTransportInflow),
            -m.expr(NodalTransportOutflow),
            -m.expr(NodalStorageCharging),
            m.expr(NodalStorageDischarging),
            m.var(FlowImport),
            -m.var(FlowExport),
            m.var(ShedDemand),
        )
