"""Beyond-horizon investment constraint."""

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.technology.investments_beyond_horizon import (  # noqa: E501
    InvestmentsBeyondHorizon,
)
from zen_garden.model.component.index import SetConstructionTimeSteps
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.model_view import ModelViewProtocol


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
    def should_construct(cls, m: ModelViewProtocol):
        """Return whether any modeled investment lies beyond the horizon."""
        expression = m.expr(InvestmentsBeyondHorizon)
        return bool((expression.labels >= 0).any())

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(InvestmentsBeyondHorizon) == 0
