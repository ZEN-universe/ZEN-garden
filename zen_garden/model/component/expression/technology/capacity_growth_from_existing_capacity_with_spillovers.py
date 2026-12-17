from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.diffusion import (
    diffusion_rate,
    technology_type_mask,
)
from zen_garden.model.component.parameter.energy_system.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.model.component.parameter.energy_system.knowledge_depreciation_rate import (  # noqa: E501
    KnowledgeDepreciationRate,
)
from zen_garden.model.component.parameter.energy_system.knowledge_spillover_rate import (  # noqa: E501
    KnowledgeSpilloverRate,
)
from zen_garden.model.component.parameter.technology.capacity_existing import (
    CapacityExisting,
)
from zen_garden.model.component.parameter.technology.lifetime import Lifetime
from zen_garden.model.component.parameter.technology.lifetime_existing import (
    LifetimeExisting,
)
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityGrowthFromExistingCapacityWithSpillovers(GenericExpression):
    """Capacity growth supported by existing capacity with location spillovers."""

    name = "capacity_growth_from_existing_capacity_with_spillovers"
    symbol = r"K^{\mathrm{diff,ex,spillover}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\left((1 + \sym{max_diffusion_rate})^{\sym{interval_between_years}} - 1"
        r"\right) \sum_{\idx{set_existing_capacity_ids}} \left(\sym{capacity_existing}"
        r" + \sym{knowledge_spillover_rate} \sum_{p' \ne p} "
        r"\sym[h,p',v]{capacity_existing}\right) "
        r"(1 - \sym{knowledge_depreciation_rate})^{\sym{interval_between_years} "
        r"(y - y_0) - 1 + \sym{lifetime} - \sym{lifetime_existing}} "
        r"\quad \text{summing only vintages with } \sym{lifetime} \ge "
        r"\sym{lifetime_existing} - \sym{interval_between_years} (y - y_0)"
        r"\text{; no spillover term for } h \in \set{set_transport_technologies}"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        return m.param(KnowledgeSpilloverRate) != float("inf")

    @staticmethod
    def define(m: ModelViewProtocol):
        # y_0 is the first modeled year.
        years = m.template(CapacityAddition).coords["set_years"]
        years_from_start = m.param(IntervalBetweenYears) * (years - m.sets[SetYears][0])
        lifetime_existing = m.param(LifetimeExisting)
        lifetime = m.param(Lifetime)
        depreciation = m.param(KnowledgeDepreciationRate)
        factor = (1 - depreciation) ** (
            years_from_start - 1 + lifetime - lifetime_existing
        )
        factor = factor.where(lifetime >= lifetime_existing - years_from_start, 0)
        capacity_existing = m.param(CapacityExisting)
        # Spillovers from other locations apply to node technologies only.
        capacity_existing = capacity_existing + m.param(KnowledgeSpilloverRate) * (
            capacity_existing.sum("set_location") - capacity_existing
        ).where(technology_type_mask(m), 0)
        return diffusion_rate(m) * (capacity_existing * factor).sum(
            "set_existing_capacity_ids"
        )
