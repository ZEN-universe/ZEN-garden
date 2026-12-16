"""Beyond-horizon investment constraint."""

from zen_garden.elements.energy_system.sets import SetLocation, SetTechnologies
from zen_garden.elements.technology.expressions.investments_beyond_horizon import (
    InvestmentsBeyondHorizon,
)
from zen_garden.model.component_types.constraint import GenericConstraint
from zen_garden.model.component_types.index import SetConstructionTimeSteps


class TechnologyConstructionTimeOutsideConstraint(GenericConstraint):
    """Prevent investments that commission only after the modeled horizon."""

    name = "constraint_technology_construction_time_outside"
    indices = (
        SetTechnologies,
        SetLocation,
        SetConstructionTimeSteps,
    )
    formulation = r"\sym{investments_beyond_horizon} = 0"

    @classmethod
    def should_construct(cls, model_constructor):
        """Return whether any modeled investment lies beyond the horizon."""
        expression = model_constructor.optimization_model.expressions[
            InvestmentsBeyondHorizon
        ]
        return bool((expression.labels >= 0).any())

    @staticmethod
    def define(m):
        return m.expr(InvestmentsBeyondHorizon) == 0
