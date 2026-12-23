from zen_garden.model.component.algebra import align_and_mask
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.technology.on_off_capacity_limit import (
    OnOffCapacityLimit,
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
from zen_garden.model.component.variable.technology.tech_on_var import TechOnVar
from zen_garden.model.model_view import ModelViewProtocol


class TechnologyOnOffCapacityHelperConstraint(GenericConstraint):
    """Limit the on/off capacity helper by the active binary state."""

    name = "constraint_technology_on_off_capacity_helper"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = (
        r"\sym{capacity_on_off_helper_var} \le \sym{on_off_capacity_limit} \, "
        r"\sym{tech_on_var}"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        sets = m.sets
        return bool(sets[SetOnOffTechnologies])

    @staticmethod
    def define(m: ModelViewProtocol):
        helper = m.var(CapacityOnOffHelperVar)
        lhs = helper - m.expr(OnOffCapacityLimit) * m.var(TechOnVar)
        return align_and_mask(lhs, helper.mask) <= 0
