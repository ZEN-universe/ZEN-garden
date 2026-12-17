import xarray as xr

from zen_garden.model.component.expression.energy_system.carbon_emissions_annual import (  # noqa: E501
    CarbonEmissionsAnnual,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.energy_system.carbon_emissions_cumulative_existing import (  # noqa: E501
    CarbonEmissionsCumulativeExisting,
)
from zen_garden.model.component.parameter.energy_system.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class CarbonEmissionsCumulative(GenericExpression):
    """Cumulative emissions before and within the modeled horizon."""

    name = "carbon_emissions_cumulative"
    symbol = r"M^{\mathrm{cum}}"
    unit_category = {"emissions": 1}
    indices = (SetYears,)
    formulation = (
        r"\sym{carbon_emissions_cumulative_existing} + \sym{carbon_emissions_annual}"
        r" + \sym{interval_between_years}"
        r" \sum_{y' \in \set{set_years},\, y' < \idx{set_years}}"
        r" \sym[y']{carbon_emissions_annual}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        years = m.sets[SetYears].members.tolist()
        annual = m.expr(CarbonEmissionsAnnual)
        interval = m.param(IntervalBetweenYears)
        preceding_weights = xr.DataArray(
            [
                [interval if previous < year else 0 for previous in years]
                for year in years
            ],
            coords={"set_years": years, "set_years_previous": years},
            dims=("set_years", "set_years_previous"),
        )
        preceding = (
            annual.rename(set_years="set_years_previous") * preceding_weights
        ).sum("set_years_previous")
        return m.param(CarbonEmissionsCumulativeExisting) + annual + preceding
