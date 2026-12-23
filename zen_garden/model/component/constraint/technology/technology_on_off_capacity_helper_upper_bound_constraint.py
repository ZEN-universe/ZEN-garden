from zen_garden.model.component.algebra import align_and_mask
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.technology.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.component.variable.technology.capacity_on_off_helper_var import (
    CapacityOnOffHelperVar,
)
from zen_garden.model.model_view import ModelViewProtocol


class TechnologyOnOffCapacityHelperUpperBoundConstraint(GenericConstraint):
    """Apply the upper capacity bound to the on/off capacity helper."""

    name = "constraint_technology_on_off_capacity_helper_upper_bound"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = r"\sym{capacity_on_off_helper_var} \le \sym{capacity}"

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        sets = m.sets
        return bool(sets[SetOnOffTechnologies])

    @staticmethod
    def define(m: ModelViewProtocol):
        helper = m.var(CapacityOnOffHelperVar)
        return align_and_mask(helper - m.var(Capacity), helper.mask) <= 0
