"""Annualized CAPEX from existing storage energy capacity."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.energy_system.discount_rate import (
    DiscountRate,
)
from zen_garden.model.component.parameter.storage_technology.existing_capex_energy import (  # noqa: E501
    ExistingCapexEnergy,
)
from zen_garden.model.component.parameter.technology.depreciation_time import (
    DepreciationTime,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.model_view import ModelViewProtocol


class AnnualizedCapexFromExistingCapacityEnergy(GenericExpression):
    """Annualized remaining CAPEX of existing storage energy capacity."""

    name = "annualized_capex_from_existing_capacity_energy"
    symbol = r"C^{\mathrm{cap,ex,E}}"
    unit_category = {"money": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = (
        r"\alpha_h \, \sym{existing_capex_energy} \quad \text{with } \alpha_h = "
        r"\frac{\sym{discount_rate} "
        r"(1 + \sym{discount_rate})^{\sym{depreciation_time}}}"
        r"{(1 +\sym{discount_rate})^{\sym{depreciation_time}} - 1} "
        r"\text{ if } \sym{discount_rate} \ne 0, \text{ else } "
        r"\alpha_h = 1 / \sym{depreciation_time}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        discount_rate = m.param(DiscountRate)
        depreciation_time = m.param(DepreciationTime, restrict=True)
        annuity = (
            ((1 + discount_rate) ** depreciation_time * discount_rate)
            / ((1 + discount_rate) ** depreciation_time - 1)
            if discount_rate != 0
            else 1 / depreciation_time
        )
        return annuity * m.param(ExistingCapexEnergy)
