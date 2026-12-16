from zen_garden.elements.carrier.expressions.annual_import_export_emissions import (
    AnnualImportExportEmissions,
)
from zen_garden.model.component_types.expression import GenericExpression


class CarbonEmissionsCarrierTotal(GenericExpression):
    """Annual emissions caused by carrier imports and exports."""

    name = "carbon_emissions_carrier_total"
    symbol = r"M^{\mathrm{carrier,tot}}"
    unit_category = {"emissions": 1}
    indices = ("set_years",)
    dependencies = (AnnualImportExportEmissions,)
    formulation = r"\sym{annual_import_export_emissions}"

    @staticmethod
    def define(m):
        return m.expr(AnnualImportExportEmissions)
