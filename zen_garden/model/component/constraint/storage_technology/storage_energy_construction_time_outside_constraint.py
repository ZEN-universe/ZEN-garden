from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.storage_technology.investments_beyond_horizon_energy import (  # noqa: E501
    InvestmentsBeyondHorizonEnergy,
)
from zen_garden.model.component.index import SetConstructionTimeSteps
from zen_garden.model.component.set.energy_system import SetNodes
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.model_view import ModelViewProtocol


class StorageEnergyConstructionTimeOutsideConstraint(GenericConstraint):
    """Prevent storage energy investments completed after the horizon."""

    name = "constraint_storage_energy_construction_time_outside"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetConstructionTimeSteps,
    )
    formulation = r"\sym{investments_beyond_horizon_energy} = 0"

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        expression = m.expr(InvestmentsBeyondHorizonEnergy)
        return bool((expression.labels >= 0).any())

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(InvestmentsBeyondHorizonEnergy) == 0
