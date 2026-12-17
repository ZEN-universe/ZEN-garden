"""Annualized CAPEX attributable to existing capacity."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.energy_system.discount_rate import (
    DiscountRate,
)
from zen_garden.model.component.parameter.technology.depreciation_time import (
    DepreciationTime,
)
from zen_garden.model.component.parameter.technology.existing_capex import ExistingCapex
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class AnnualizedCapexFromExistingCapacity(GenericExpression):
    """Annualized remaining overnight CAPEX of existing capacity."""

    name = "annualized_capex_from_existing_capacity"
    symbol = r"C^{\mathrm{cap,ex}}"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\frac{\sym{discount_rate} "
        r"(1 + \sym{discount_rate})^{\sym{depreciation_time}}}"
        r"{(1 + \sym{discount_rate})^{\sym{depreciation_time}} - 1} \, "
        r"\sym{existing_capex} \quad \text{or } \sym{existing_capex} / "
        r"\sym{depreciation_time} \text{ if } \sym{discount_rate} = 0"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        discount_rate = m.param(DiscountRate)
        depreciation_time = m.param(DepreciationTime)
        annuity = (
            ((1 + discount_rate) ** depreciation_time * discount_rate)
            / ((1 + discount_rate) ** depreciation_time - 1)
            if discount_rate != 0
            else 1 / depreciation_time
        )
        return annuity * m.param(ExistingCapex)
