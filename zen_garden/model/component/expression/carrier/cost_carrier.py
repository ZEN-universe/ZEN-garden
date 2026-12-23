from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.carrier.price_export import PriceExport
from zen_garden.model.component.parameter.carrier.price_import import PriceImport
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.variable.carrier.flow_export import FlowExport
from zen_garden.model.component.variable.carrier.flow_import import FlowImport
from zen_garden.model.model_view import ModelViewProtocol


class CostCarrier(GenericExpression):
    """Hourly net cost of importing and exporting carriers."""

    name = "cost_carrier"
    symbol = r"C^{\mathrm{carrier}}"
    unit_category = {"money": 1, "time": -1}
    indices = (SetCarriers, SetNodes, SetYears, SetRepresentativeHours)
    formulation = (
        r"\sym{price_import} \, \sym{flow_import}"
        r" - \sym{price_export} \, \sym{flow_export}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        import_cost = m.param(PriceImport) * m.var(FlowImport)
        export_revenue = m.param(PriceExport) * m.var(FlowExport)
        return import_cost - export_revenue
