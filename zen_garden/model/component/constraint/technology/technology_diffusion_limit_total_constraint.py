import numpy as np

from zen_garden.model.component.algebra import align_and_mask
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.technology.capacity_growth_from_existing_capacity import (  # noqa: E501
    CapacityGrowthFromExistingCapacity,
)
from zen_garden.model.component.expression.technology.capacity_growth_from_local_learning import (  # noqa: E501
    CapacityGrowthFromLocalLearning,
)
from zen_garden.model.component.expression.technology.capacity_growth_from_unbounded_market import (  # noqa: E501
    CapacityGrowthFromUnboundedMarket,
)
from zen_garden.model.component.helper.technology.diffusion import (
    diffusion_rate,
    technology_location_mask,
)
from zen_garden.model.component.parameter.technology.capacity_addition_unbounded import (  # noqa: E501
    CapacityAdditionUnbounded,
)
from zen_garden.model.component.set.energy_system import SetTechnologies, SetYears
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.model_view import ModelViewProtocol


class TechnologyDiffusionLimitTotalConstraint(GenericConstraint):
    """Limit aggregate additions without counting cross-location spillovers twice."""

    name = "constraint_technology_diffusion_limit_total"
    indices = (SetTechnologies, SetYears)
    formulation = (
        r"\sum_{\idx{set_location} \in \set{set_location}} \sym{capacity_addition}"
        r" \le \sum_{\idx{set_location} \in \set{set_location}} \left("
        r"\sym{capacity_growth_from_existing_capacity}"
        r" + \sym{capacity_growth_from_local_learning}"
        r" + \sym{capacity_growth_from_unbounded_market}"
        r" + \sym{capacity_addition_unbounded}\right)"
        r" \quad \text{if } (1 + \sym{max_diffusion_rate})"
        r"^{\sym{interval_between_years}} - 1 < \infty"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        return bool((diffusion_rate(m) != np.inf).any().item())

    @staticmethod
    def define(m: ModelViewProtocol):
        rate = diffusion_rate(m)
        lhs = (
            m.var(CapacityAddition)
            - m.expr(CapacityGrowthFromLocalLearning)
            - m.expr(CapacityGrowthFromUnboundedMarket)
        ).sum("set_location")
        # The unbounded addition applies only to valid technology locations.
        free_growth = (
            m.param(CapacityAdditionUnbounded)
            .broadcast_like(rate)
            .where(technology_location_mask(m), 0)
        )
        rhs = (m.expr(CapacityGrowthFromExistingCapacity) + free_growth).sum(
            "set_location"
        )
        rhs = rhs.broadcast_like(lhs.const)
        mask = rate.sum("set_location") != np.inf
        return align_and_mask(lhs, mask) <= align_and_mask(rhs, mask)
