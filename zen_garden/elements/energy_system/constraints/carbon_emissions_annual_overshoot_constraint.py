import numpy as np

from zen_garden.elements.energy_system.parameters.carbon_emissions_annual_limit import (
    CarbonEmissionsAnnualLimit,
)
from zen_garden.elements.energy_system.parameters.price_carbon_emissions_annual_overshoot import (  # noqa: E501
    PriceCarbonEmissionsAnnualOvershoot,
)
from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.elements.energy_system.variables.carbon_emissions_annual_overshoot import (  # noqa: E501
    CarbonEmissionsAnnualOvershoot,
)
from zen_garden.model.component_types.constraint import GenericConstraint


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
    def should_construct(cls, model_constructor):
        model = model_constructor.optimization_model
        no_price = model.parameters[PriceCarbonEmissionsAnnualOvershoot] == np.inf
        no_limit = (model.parameters[CarbonEmissionsAnnualLimit] == np.inf).all()
        return bool(no_price) != bool(no_limit)

    @staticmethod
    def define(m):
        return m.var(CarbonEmissionsAnnualOvershoot) == 0
