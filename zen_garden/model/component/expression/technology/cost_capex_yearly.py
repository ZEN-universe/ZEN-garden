import xarray as xr
from linopy.expressions import LinearExpression

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.technology.annualized_capex_from_existing_capacity import (  # noqa: E501
    AnnualizedCapexFromExistingCapacity,
)
from zen_garden.model.component.expression.technology.annualized_capex_from_new_investments import (  # noqa: E501
    AnnualizedCapexFromNewInvestments,
)
from zen_garden.model.component.mask.technology import CapexActiveMask
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class CostCapexYearly(GenericExpression):
    """Annualized CAPEX of existing capacity and modeled investments."""

    name = "cost_capex_yearly"
    symbol = r"C^{\mathrm{cap}}"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    masks = (CapexActiveMask,)
    mask_default_value = 0.0
    formulation = (
        r"\sym{annualized_capex_from_existing_capacity}"
        r" + \sym{annualized_capex_from_new_investments}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        new = m.expr(AnnualizedCapexFromNewInvestments)
        # The existing CAPEX is a parameter: add it to the constant.
        data = xr.Dataset(
            {
                "coeffs": new.coeffs,
                "vars": new.vars,
                "const": new.const + m.expr(AnnualizedCapexFromExistingCapacity),
            }
        )
        return LinearExpression(data, new.model)
