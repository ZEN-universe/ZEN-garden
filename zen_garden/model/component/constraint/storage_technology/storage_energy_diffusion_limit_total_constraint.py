import numpy as np

from zen_garden.model.component.algebra import align_and_mask
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.storage_technology.capacity_growth_from_existing_capacity_energy import (  # noqa: E501
    CapacityGrowthFromExistingCapacityEnergy,
)
from zen_garden.model.component.expression.storage_technology.capacity_growth_from_local_learning_energy import (  # noqa: E501
    CapacityGrowthFromLocalLearningEnergy,
)
from zen_garden.model.component.expression.storage_technology.capacity_growth_from_unbounded_market_energy import (  # noqa: E501
    CapacityGrowthFromUnboundedMarketEnergy,
)
from zen_garden.model.component.helper.technology.diffusion import (
    storage_energy_diffusion_rate,
)
from zen_garden.model.component.parameter.storage_technology.capacity_addition_unbounded_energy import (  # noqa: E501
    CapacityAdditionUnboundedEnergy,
)
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


class StorageEnergyDiffusionLimitTotalConstraint(GenericConstraint):
    """Limit aggregate storage energy additions without double-counting spillovers."""

    name = "constraint_storage_energy_diffusion_limit_total"
    indices = (SetStorageTechnologies, SetYears)
    formulation = (
        r"\sum_{\idx{set_nodes} \in \set{set_nodes}} \sym{capacity_addition_energy}"
        r" \le \sum_{\idx{set_nodes} \in \set{set_nodes}} \left("
        r"\sym{capacity_growth_from_existing_capacity_energy} + "
        r"\sym{capacity_growth_from_local_learning_energy} + "
        r"\sym{capacity_growth_from_unbounded_market_energy} + "
        r"\sym{capacity_addition_unbounded_energy}\right) \quad \text{if } "
        r"(1 + \sym{max_diffusion_rate})^{\sym{interval_between_years}} - 1 < \infty"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        return bool((storage_energy_diffusion_rate(m) != np.inf).any().item())

    @staticmethod
    def define(m: ModelViewProtocol):
        rate = storage_energy_diffusion_rate(m)
        lhs = (
            m.var(CapacityAdditionEnergy)
            - m.expr(CapacityGrowthFromLocalLearningEnergy)
            - m.expr(CapacityGrowthFromUnboundedMarketEnergy)
        ).sum("set_nodes")
        free_growth = m.param(CapacityAdditionUnboundedEnergy).broadcast_like(rate)
        rhs = (m.expr(CapacityGrowthFromExistingCapacityEnergy) + free_growth).sum(
            "set_nodes"
        )
        rhs = rhs.broadcast_like(lhs.const)
        mask = rate.sum("set_nodes") != np.inf
        return align_and_mask(lhs, mask) <= align_and_mask(rhs, mask)
