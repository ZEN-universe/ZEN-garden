from zen_garden.model.component.expression.carrier.carbon_emissions_carrier_total import (  # noqa: E501
    CarbonEmissionsCarrierTotal,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.technology.carbon_emissions_technology_total import (  # noqa: E501
    CarbonEmissionsTechnologyTotal,
)
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class CarbonEmissionsAnnual(GenericExpression):
    """Annual emissions from technologies and carrier trading."""

    name = "carbon_emissions_annual"
    symbol = r"M^{\mathrm{ann}}"
    unit_category = {"emissions": 1}
    indices = (SetYears,)
    formulation = (
        r"\sym{carbon_emissions_technology_total}"
        r" + \sym{carbon_emissions_carrier_total}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(CarbonEmissionsTechnologyTotal) + m.expr(
            CarbonEmissionsCarrierTotal
        )
