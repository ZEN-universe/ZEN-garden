import xarray as xr
from linopy.expressions import LinearExpression

from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.expressions.annualized_capex_from_existing_capacity_energy import (  # noqa: E501
    AnnualizedCapexFromExistingCapacityEnergy,
)
from zen_garden.elements.storage_technology.expressions.annualized_capex_from_new_investments_energy import (  # noqa: E501
    AnnualizedCapexFromNewInvestmentsEnergy,
)
from zen_garden.elements.storage_technology.masks import EnergyCapexActiveMask
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component_types.expression import GenericExpression


class CostCapexYearlyEnergy(GenericExpression):
    """Annualized storage energy-capacity CAPEX."""

    name = "cost_capex_yearly_energy"
    symbol = r"C^{\mathrm{cap,E}}"
    unit_category = {"money": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    dependencies = (
        AnnualizedCapexFromNewInvestmentsEnergy,
        AnnualizedCapexFromExistingCapacityEnergy,
    )
    masks = (EnergyCapexActiveMask,)
    mask_default_value = 0.0
    formulation = (
        r"\sym{annualized_capex_from_new_investments_energy} "
        r"+ \sym{annualized_capex_from_existing_capacity_energy}"
    )

    @staticmethod
    def define(m):
        # Add the existing-capacity CAPEX (a constant) to the constant of the
        # expression on its coordinates.
        expression = m.expr(AnnualizedCapexFromNewInvestmentsEnergy)
        data = xr.Dataset(
            {
                "coeffs": expression.coeffs,
                "vars": expression.vars,
                "const": expression.const
                + m.expr(AnnualizedCapexFromExistingCapacityEnergy),
            }
        )
        return LinearExpression(data, expression.model)
