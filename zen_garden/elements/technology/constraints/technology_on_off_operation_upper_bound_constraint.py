from zen_garden.elements.technology.expressions.technology_activity import (
    TechnologyActivity,
)
from zen_garden.elements.technology.sets.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.elements.technology.variables.capacity_on_off_helper_var import (
    CapacityOnOffHelperVar,
)
from zen_garden.model.component_types.constraint import GenericConstraint
from zen_garden.model.linear_expression import align_and_mask


class TechnologyOnOffOperationUpperBoundConstraint(GenericConstraint):
    """Limit technology activity to capacity while switched on."""

    name = "constraint_technology_on_off_operation_upper_bound"
    indices = (
        "set_technologies",
        "set_location",
        "set_years",
        "set_representative_hours",
    )
    formulation = r"\sym{technology_activity} \le \sym{capacity_on_off_helper_var}"

    @classmethod
    def should_construct(cls, model_constructor):
        sets = model_constructor.optimization_model.sets
        return bool(sets[SetOnOffTechnologies])

    @staticmethod
    def define(m):
        helper = m.var(CapacityOnOffHelperVar)
        activity = m.expr(TechnologyActivity).reindex_like(helper.mask)
        return align_and_mask(activity - helper, helper.mask) <= 0
