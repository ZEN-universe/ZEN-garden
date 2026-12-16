import xarray as xr

from zen_garden.elements.energy_system.expressions.carbon_emissions_annual import (
    CarbonEmissionsAnnual,
)
from zen_garden.elements.energy_system.parameters.carbon_emissions_cumulative_existing import (  # noqa: E501
    CarbonEmissionsCumulativeExisting,
)
from zen_garden.elements.energy_system.parameters.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.elements.energy_system.sets.set_years import SetYears
from zen_garden.model.component_types.expression import GenericExpression


class CarbonEmissionsCumulative(GenericExpression):
    """Cumulative emissions before and within the modeled horizon."""

    name = "carbon_emissions_cumulative"
    symbol = r"M^{\mathrm{cum}}"
    unit_category = {"emissions": 1}
    indices = ("set_years",)
    dependencies = (CarbonEmissionsAnnual,)
    formulation = (
        r"\sym{carbon_emissions_cumulative_existing} + \sym{carbon_emissions_annual}"
        r" + \sym{interval_between_years}"
        r" \sum_{y' \in \set{set_years},\, y' < \idx{set_years}}"
        r" \sym[y']{carbon_emissions_annual}"
    )

    @staticmethod
    def define(m):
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
