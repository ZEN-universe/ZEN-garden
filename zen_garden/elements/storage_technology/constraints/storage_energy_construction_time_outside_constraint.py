from zen_garden.elements.storage_technology.expressions.investments_beyond_horizon_energy import (  # noqa: E501
    InvestmentsBeyondHorizonEnergy,
)
from zen_garden.model.component_types.constraint import GenericConstraint


class StorageEnergyConstructionTimeOutsideConstraint(GenericConstraint):
    """Prevent storage energy investments completed after the horizon."""

    name = "constraint_storage_energy_construction_time_outside"
    indices = (
        "set_storage_technologies",
        "set_nodes",
        "set_time_steps_construction",
    )
    formulation = r"\sym{investments_beyond_horizon_energy} = 0"

    @classmethod
    def should_construct(cls, model_constructor):
        expression = model_constructor.optimization_model.expressions[
            InvestmentsBeyondHorizonEnergy
        ]
        return bool((expression.labels >= 0).any())

    @staticmethod
    def define(m):
        return m.expr(InvestmentsBeyondHorizonEnergy) == 0
