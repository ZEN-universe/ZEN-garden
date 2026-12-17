from zen_garden.model.component.expression.carrier.annual_import_export_emissions import (  # noqa: E501
    AnnualImportExportEmissions,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system import SetYears


class CarbonEmissionsCarrierTotal(GenericExpression):
    """Annual emissions caused by carrier imports and exports."""

    name = "carbon_emissions_carrier_total"
    symbol = r"M^{\mathrm{carrier,tot}}"
    unit_category = {"emissions": 1}
    indices = (SetYears,)
    formulation = r"\sym{annual_import_export_emissions}"

    @staticmethod
    def define(m):
        return m.expr(AnnualImportExportEmissions)
