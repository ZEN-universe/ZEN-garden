import numpy as np

from zen_garden.model.component.algebra import align_and_mask
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.storage_technology.capacity_growth_from_existing_capacity_with_spillovers_energy import (  # noqa: E501
    CapacityGrowthFromExistingCapacityWithSpilloversEnergy,
)
from zen_garden.model.component.expression.storage_technology.capacity_growth_from_spillovers_energy import (  # noqa: E501
    CapacityGrowthFromSpilloversEnergy,
)
from zen_garden.model.component.expression.storage_technology.capacity_growth_from_unbounded_market_energy import (  # noqa: E501
    CapacityGrowthFromUnboundedMarketEnergy,
)
from zen_garden.model.component.helper.technology.diffusion import (
    storage_energy_diffusion_rate,
)
from zen_garden.model.component.parameter.energy_system.knowledge_spillover_rate import (  # noqa: E501
    KnowledgeSpilloverRate,
)
from zen_garden.model.component.parameter.storage_technology.capacity_addition_unbounded_energy import (  # noqa: E501
    CapacityAdditionUnboundedEnergy,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def should_construct(cls, m: ModelViewProtocol):
        return m.param(KnowledgeSpilloverRate) != np.inf and bool(
            (storage_energy_diffusion_rate(m) != np.inf).any().item()
        )

    @staticmethod
    def define(m: ModelViewProtocol):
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
