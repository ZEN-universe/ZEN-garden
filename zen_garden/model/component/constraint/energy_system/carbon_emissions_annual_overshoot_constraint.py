import numpy as np

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.parameter.energy_system.carbon_emissions_annual_limit import (  # noqa: E501
    CarbonEmissionsAnnualLimit,
)
from zen_garden.model.component.parameter.energy_system.price_carbon_emissions_annual_overshoot import (  # noqa: E501
    PriceCarbonEmissionsAnnualOvershoot,
)
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.component.variable.energy_system.carbon_emissions_annual_overshoot import (  # noqa: E501
    CarbonEmissionsAnnualOvershoot,
)
from zen_garden.model.model_view import ModelViewProtocol


class CarbonEmissionsAnnualOvershootConstraint(GenericConstraint):
    """Forbid annual overshoot when exactly one disabling condition holds."""

    name = "constraint_carbon_emissions_annual_overshoot"
    indices = (SetYears,)
    formulation = (
        r"\sym{carbon_emissions_annual_overshoot} = 0"
        r" \quad \text{if exactly one holds: the annual overshoot price is"
        r" infinite, or the annual limit is infinite in every year}"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        no_price = m.param(PriceCarbonEmissionsAnnualOvershoot) == np.inf
        no_limit = (m.param(CarbonEmissionsAnnualLimit) == np.inf).all()
        return bool(no_price) != bool(no_limit)

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.var(CarbonEmissionsAnnualOvershoot) == 0
