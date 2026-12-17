from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.diffusion import diffusion_rate
from zen_garden.model.component.parameter.energy_system.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.model.component.parameter.energy_system.knowledge_depreciation_rate import (  # noqa: E501
    KnowledgeDepreciationRate,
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


class CapacityGrowthFromExistingCapacity(GenericExpression):
    """Capacity growth supported by depreciated pre-horizon capacity."""

    name = "capacity_growth_from_existing_capacity"
    symbol = r"K^{\mathrm{diff,ex}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\left((1 + \sym{max_diffusion_rate})^{\sym{interval_between_years}} - 1"
        r"\right) \sum_{\idx{set_existing_capacity_ids}} "
        r"\sym{capacity_existing} \, "
        r"(1 - \sym{knowledge_depreciation_rate})^{\sym{interval_between_years} "
        r"(y - y_0) - 1 + \sym{lifetime} - \sym{lifetime_existing}} "
        r"\quad \text{summing only vintages with } \sym{lifetime} \ge "
        r"\sym{lifetime_existing} - \sym{interval_between_years} (y - y_0)"
    )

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
        return diffusion_rate(m) * (m.param(CapacityExisting) * factor).sum(
            "set_existing_capacity_ids"
        )
