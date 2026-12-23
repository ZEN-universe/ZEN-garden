from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.diffusion import (
    storage_energy_diffusion_rate,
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
from zen_garden.model.component.parameter.storage_technology.capacity_existing_energy import (  # noqa: E501
    CapacityExistingEnergy,
)
from zen_garden.model.component.parameter.technology.lifetime import Lifetime
from zen_garden.model.component.parameter.technology.lifetime_existing import (
    LifetimeExisting,
)
from zen_garden.model.component.set.energy_system import SetNodes
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityGrowthFromExistingCapacityWithSpilloversEnergy(GenericExpression):
    """Storage energy growth from existing capacity at all nodes."""

    name = "capacity_growth_from_existing_capacity_with_spillovers_energy"
    symbol = r"E^{\mathrm{diff,ex,spillover}}"
    unit_category = {"energy_quantity": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = (
        r"\left((1 + \sym{max_diffusion_rate})^{\sym{interval_between_years}} - 1"
        r"\right) \sum_{\idx{set_existing_capacity_ids}} "
        r"\left(\sym{capacity_existing_energy} + \sym{knowledge_spillover_rate} "
        r"\sum_{n' \ne n} \sym[h,n',v]{capacity_existing_energy}\right) "
        r"(1 - \sym{knowledge_depreciation_rate})^{\sym{interval_between_years} "
        r"(y - y_0) - 1 + \sym{lifetime} - \sym[h,n,v]{lifetime_existing}} "
        r"\quad \text{summing only vintages with } \sym{lifetime} \ge "
        r"\sym[h,n,v]{lifetime_existing} - \sym{interval_between_years} (y - y_0)"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        return m.param(KnowledgeSpilloverRate) != float("inf")

    @staticmethod
    def define(m: ModelViewProtocol):
        # y_0 is the first modeled year.
        years = m.template(CapacityAdditionEnergy).coords["set_years"]
        years_from_start = m.param(IntervalBetweenYears) * (years - m.sets[SetYears][0])
        existing_lifetime = m.param(LifetimeExisting, restrict=True)
        lifetime = m.param(Lifetime, restrict=True)
        depreciation = m.param(KnowledgeDepreciationRate)
        factor = (1 - depreciation) ** (
            years_from_start - 1 + lifetime - existing_lifetime
        )
        factor = factor.where(lifetime >= existing_lifetime - years_from_start, 0)
        existing = m.param(CapacityExistingEnergy)
        existing = existing + m.param(KnowledgeSpilloverRate) * (
            existing.sum("set_nodes") - existing
        )
        return storage_energy_diffusion_rate(m) * (existing * factor).sum(
            "set_existing_capacity_ids"
        )
