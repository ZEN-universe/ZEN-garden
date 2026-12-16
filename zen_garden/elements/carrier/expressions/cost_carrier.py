from zen_garden.elements.carrier.parameters.price_export import PriceExport
from zen_garden.elements.carrier.parameters.price_import import PriceImport
from zen_garden.elements.carrier.variables.flow_export import FlowExport
from zen_garden.elements.carrier.variables.flow_import import FlowImport
from zen_garden.model.component_types.expression import GenericExpression


class CostCarrier(GenericExpression):
    """Hourly net cost of importing and exporting carriers."""

    name = "cost_carrier"
    symbol = r"C^{\mathrm{carrier}}"
    unit_category = {"money": 1, "time": -1}
    indices = ("set_carriers", "set_nodes", "set_years", "set_representative_hours")
    formulation = (
        r"\sym{price_import} \, \sym{flow_import}"
        r" - \sym{price_export} \, \sym{flow_export}"
    )

    @staticmethod
    def define(m):
        import_cost = m.param(PriceImport) * m.var(FlowImport)
        export_revenue = m.param(PriceExport) * m.var(FlowExport)
        return import_cost - export_revenue
