from zen_garden.elements.carrier.expressions.carbon_emissions_carrier_total import (
    CarbonEmissionsCarrierTotal,
)
from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.elements.technology.expressions.carbon_emissions_technology_total import (  # noqa: E501
    CarbonEmissionsTechnologyTotal,
)
from zen_garden.model.component_types.expression import GenericExpression


class CarbonEmissionsAnnual(GenericExpression):
    """Annual emissions from technologies and carrier trading."""

    name = "carbon_emissions_annual"
    symbol = r"M^{\mathrm{ann}}"
    unit_category = {"emissions": 1}
    indices = (SetYears,)
    dependencies = (CarbonEmissionsTechnologyTotal, CarbonEmissionsCarrierTotal)
    formulation = (
        r"\sym{carbon_emissions_technology_total}"
        r" + \sym{carbon_emissions_carrier_total}"
    )

    @staticmethod
    def define(m):
        return m.expr(CarbonEmissionsTechnologyTotal) + m.expr(
            CarbonEmissionsCarrierTotal
        )
