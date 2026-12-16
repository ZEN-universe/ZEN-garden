from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.expressions.technology_activity import (
    TechnologyActivity,
)
from zen_garden.elements.technology.parameters.min_load import MinLoad
from zen_garden.elements.technology.sets.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.elements.technology.variables.capacity_on_off_helper_var import (
    CapacityOnOffHelperVar,
)
from zen_garden.model.component_types.constraint import GenericConstraint
from zen_garden.model.linear_expression import align_and_mask


class TechnologyOnOffOperationLowerBoundConstraint(GenericConstraint):
    """Enforce minimum load while a technology is switched on."""

    name = "constraint_technology_on_off_operation_lower_bound"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = (
        r"\sym{technology_activity} \ge \sym{min_load} \, "
        r"\sym{capacity_on_off_helper_var}"
    )

    @classmethod
    def should_construct(cls, model_constructor):
        sets = model_constructor.optimization_model.sets
        return bool(sets[SetOnOffTechnologies])

    @staticmethod
    def define(m):
        helper = m.var(CapacityOnOffHelperVar)
        activity = m.expr(TechnologyActivity).reindex_like(helper.mask)
        lhs = m.param(MinLoad) * helper - activity
        return align_and_mask(lhs, helper.mask) <= 0
