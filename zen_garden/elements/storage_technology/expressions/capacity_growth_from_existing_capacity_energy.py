from zen_garden.elements.energy_system.parameters.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.elements.energy_system.parameters.knowledge_depreciation_rate import (
    KnowledgeDepreciationRate,
)
from zen_garden.elements.energy_system.sets.set_years import SetYears
from zen_garden.elements.storage_technology.parameters.capacity_existing_energy import (
    CapacityExistingEnergy,
)
from zen_garden.elements.storage_technology.variables.capacity_addition_energy import (
    CapacityAdditionEnergy,
)
from zen_garden.elements.technology.diffusion import storage_energy_diffusion_rate
from zen_garden.elements.technology.parameters.lifetime import Lifetime
from zen_garden.elements.technology.parameters.lifetime_existing import LifetimeExisting
from zen_garden.model.component_types.expression import GenericExpression


class CapacityGrowthFromExistingCapacityEnergy(GenericExpression):
    """Storage energy growth supported by pre-horizon capacity."""

    name = "capacity_growth_from_existing_capacity_energy"
    unit_category = {"energy_quantity": 1}
    indices = ("set_storage_technologies", "set_nodes", "set_years")

    @staticmethod
    def define(m):
        r"""Summary:
            Measure growth supported by depreciated pre-horizon capacity.

        Formulation:

        .. math::

            d_{h,n,y}\sum_v e^{existing}_{h,n,v}
            (1-\delta_h)^{\Delta y(y-y_0)-1+\tau_h-\tau^{existing}_{h,n,v}}

        Notation:
            Symbols and indices follow ``sets_params_constraints.rst``.
        """
        addition = m.var(CapacityAdditionEnergy)
        years_from_start = m.param(IntervalBetweenYears) * (
            addition.coords["set_years"] - m.sets[SetYears][0]
        )
        existing_lifetime = m.param(LifetimeExisting, restrict=True)
        lifetime = m.param(Lifetime, restrict=True)
        depreciation = m.param(KnowledgeDepreciationRate)
        factor = (1 - depreciation) ** (
            years_from_start - 1 + lifetime - existing_lifetime
        )
        factor = factor.where(lifetime >= existing_lifetime - years_from_start, 0)
        return storage_energy_diffusion_rate(m.model_constructor) * (
            m.param(CapacityExistingEnergy) * factor
        ).sum("set_existing_capacity_ids")
