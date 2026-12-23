"""Annual emissions associated with carrier imports and exports."""

from zen_garden.model.component.expression.carrier.carbon_emissions_carrier import (
    CarbonEmissionsCarrier,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.energy_system.weight_representative_hours import (  # noqa: E501
    WeightRepresentativeHours,
)
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class AnnualImportExportEmissions(GenericExpression):
    """Aggregate carrier-trading emissions over carriers, nodes, and hours."""

    name = "annual_import_export_emissions"
    symbol = r"M^{\mathrm{carrier,yr}}"
    unit_category = {"emissions": 1}
    indices = (SetYears,)
    formulation = (
        r"\sum_{\idx{set_carriers} \in \set{set_carriers}}"
        r" \sum_{\idx{set_nodes} \in \set{set_nodes}}"
        r" \sum_{\idx{set_representative_hours} \in \set{set_representative_hours}}"
        r" \sym{weight_representative_hours} \, \sym{carbon_emissions_carrier}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        return (
            m.expr(CarbonEmissionsCarrier) * m.param(WeightRepresentativeHours)
        ).sum(["set_carriers", "set_nodes", "set_representative_hours"])
