import numpy as np

from zen_garden.elements.energy_system.parameters.knowledge_spillover_rate import (
    KnowledgeSpilloverRate,
)
from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.expressions.capacity_growth_from_existing_capacity_with_spillovers_energy import (  # noqa: E501
    CapacityGrowthFromExistingCapacityWithSpilloversEnergy,
)
from zen_garden.elements.storage_technology.expressions.capacity_growth_from_spillovers_energy import (  # noqa: E501
    CapacityGrowthFromSpilloversEnergy,
)
from zen_garden.elements.storage_technology.expressions.capacity_growth_from_unbounded_market_energy import (  # noqa: E501
    CapacityGrowthFromUnboundedMarketEnergy,
)
from zen_garden.elements.storage_technology.parameters.capacity_addition_unbounded_energy import (  # noqa: E501
    CapacityAdditionUnboundedEnergy,
)
from zen_garden.elements.storage_technology.variables.capacity_addition_energy import (
    CapacityAdditionEnergy,
)
from zen_garden.elements.technology.diffusion import storage_energy_diffusion_rate
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component_types.constraint import GenericConstraint
from zen_garden.model.linear_expression import align_and_mask


class StorageEnergyDiffusionLimitLocationConstraint(GenericConstraint):
    """Limit storage energy additions at each node using market knowledge."""

    name = "constraint_storage_energy_diffusion_limit"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = (
        r"\sym{capacity_addition_energy} \le "
        r"\sym{capacity_growth_from_existing_capacity_with_spillovers_energy} + "
        r"\sym{capacity_growth_from_spillovers_energy} + "
        r"\sym{capacity_growth_from_unbounded_market_energy} + "
        r"\sym{capacity_addition_unbounded_energy} \quad \text{if } "
        r"(1 + \sym{max_diffusion_rate})^{\sym{interval_between_years}} - 1 < \infty"
    )

    @classmethod
    def should_construct(cls, model_constructor):
        model = model_constructor.optimization_model
        return model.parameters[KnowledgeSpilloverRate] != np.inf and bool(
            (storage_energy_diffusion_rate(model_constructor) != np.inf).any().item()
        )

    @staticmethod
    def define(m):
        rate = storage_energy_diffusion_rate(m)
        lhs = (
            m.var(CapacityAdditionEnergy)
            - m.expr(CapacityGrowthFromSpilloversEnergy)
            - m.expr(CapacityGrowthFromUnboundedMarketEnergy)
        )
        free_growth = m.param(CapacityAdditionUnboundedEnergy).broadcast_like(rate)
        rhs = (
            m.expr(CapacityGrowthFromExistingCapacityWithSpilloversEnergy) + free_growth
        ).broadcast_like(lhs.const)
        mask = rate != np.inf
        return align_and_mask(lhs, mask) <= align_and_mask(rhs, mask)
