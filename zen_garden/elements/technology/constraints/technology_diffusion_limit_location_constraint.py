import numpy as np

from zen_garden.elements.energy_system.parameters.knowledge_spillover_rate import (
    KnowledgeSpilloverRate,
)
from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.diffusion import (
    diffusion_rate,
    technology_location_mask,
)
from zen_garden.elements.technology.expressions.capacity_growth_from_existing_capacity_with_spillovers import (  # noqa: E501
    CapacityGrowthFromExistingCapacityWithSpillovers,
)
from zen_garden.elements.technology.expressions.capacity_growth_from_spillovers import (
    CapacityGrowthFromSpillovers,
)
from zen_garden.elements.technology.expressions.capacity_growth_from_unbounded_market import (  # noqa: E501
    CapacityGrowthFromUnboundedMarket,
)
from zen_garden.elements.technology.parameters.capacity_addition_unbounded import (
    CapacityAdditionUnbounded,
)
from zen_garden.elements.technology.variables.capacity_addition import CapacityAddition
from zen_garden.model.component_types.constraint import GenericConstraint
from zen_garden.model.linear_expression import align_and_mask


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
    def should_construct(cls, model_constructor):
        model = model_constructor.optimization_model
        return model.parameters[KnowledgeSpilloverRate] != np.inf and bool(
            (diffusion_rate(model_constructor) != np.inf).any().item()
        )

    @staticmethod
    def define(m):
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
