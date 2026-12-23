from zen_garden.model.component.algebra import align_and_mask
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.technology.technology_activity import (
    TechnologyActivity,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.technology.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.model.component.variable.technology.capacity_on_off_helper_var import (
    CapacityOnOffHelperVar,
)
from zen_garden.model.model_view import ModelViewProtocol


class TechnologyOnOffOperationUpperBoundConstraint(GenericConstraint):
    """Limit technology activity to capacity while switched on."""

    name = "constraint_technology_on_off_operation_upper_bound"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = r"\sym{technology_activity} \le \sym{capacity_on_off_helper_var}"

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        sets = m.sets
        return bool(sets[SetOnOffTechnologies])

    @staticmethod
    def define(m: ModelViewProtocol):
        helper = m.var(CapacityOnOffHelperVar)
        activity = m.expr(TechnologyActivity).reindex_like(helper.mask)
        return align_and_mask(activity - helper, helper.mask) <= 0
