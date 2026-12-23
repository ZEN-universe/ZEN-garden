import numpy as np

from zen_garden.model.component.algebra import align_and_mask
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.technology.capacity_growth_from_existing_capacity_with_spillovers import (  # noqa: E501
    CapacityGrowthFromExistingCapacityWithSpillovers,
)
from zen_garden.model.component.expression.technology.capacity_growth_from_spillovers import (  # noqa: E501
    CapacityGrowthFromSpillovers,
)
from zen_garden.model.component.expression.technology.capacity_growth_from_unbounded_market import (  # noqa: E501
    CapacityGrowthFromUnboundedMarket,
)
from zen_garden.model.component.helper.technology.diffusion import (
    diffusion_rate,
    technology_location_mask,
)
from zen_garden.model.component.parameter.energy_system.knowledge_spillover_rate import (  # noqa: E501
    KnowledgeSpilloverRate,
)
from zen_garden.model.component.parameter.technology.capacity_addition_unbounded import (  # noqa: E501
    CapacityAdditionUnbounded,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.model_view import ModelViewProtocol


class TechnologyDiffusionLimitLocationConstraint(GenericConstraint):
    """Limit additions at each location using available installation knowledge."""

    name = "constraint_technology_diffusion_limit"
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\sym{capacity_addition} \le"
        r" \sym{capacity_growth_from_existing_capacity_with_spillovers}"
        r" + \sym{capacity_growth_from_spillovers}"
        r" + \sym{capacity_growth_from_unbounded_market}"
        r" + \sym{capacity_addition_unbounded}"
        r" \quad \text{if } (1 + \sym{max_diffusion_rate})"
        r"^{\sym{interval_between_years}} - 1 < \infty"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        return m.param(KnowledgeSpilloverRate) != np.inf and bool(
            (diffusion_rate(m) != np.inf).any().item()
        )

    @staticmethod
    def define(m: ModelViewProtocol):
        rate = diffusion_rate(m)
        lhs = (
            m.var(CapacityAddition)
            - m.expr(CapacityGrowthFromSpillovers)
            - m.expr(CapacityGrowthFromUnboundedMarket)
        )
        # The unbounded addition applies only to valid technology locations.
        free_growth = (
            m.param(CapacityAdditionUnbounded)
            .broadcast_like(rate)
            .where(technology_location_mask(m), 0)
        )
        rhs = (
            m.expr(CapacityGrowthFromExistingCapacityWithSpillovers) + free_growth
        ).broadcast_like(lhs.const)
        mask = rate != np.inf
        return align_and_mask(lhs, mask) <= align_and_mask(rhs, mask)
