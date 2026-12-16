from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.expressions.on_off_capacity_limit import (
    OnOffCapacityLimit,
)
from zen_garden.elements.technology.sets.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.elements.technology.variables.capacity import Capacity
from zen_garden.elements.technology.variables.capacity_on_off_helper_var import (
    CapacityOnOffHelperVar,
)
from zen_garden.elements.technology.variables.tech_on_var import TechOnVar
from zen_garden.model.component_types.constraint import GenericConstraint
from zen_garden.model.linear_expression import align_and_mask


class TechnologyOnOffCapacityHelperLowerBoundConstraint(GenericConstraint):
    """Apply the lower McCormick bound to the on/off capacity helper."""

    name = "constraint_technology_on_off_capacity_helper_lower_bound"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = (
        r"\sym{capacity_on_off_helper_var} \ge \sym{capacity}"
        r" - \sym{on_off_capacity_limit} \, (1 - \sym{tech_on_var})"
    )

    @classmethod
    def should_construct(cls, model_constructor):
        sets = model_constructor.optimization_model.sets
        return bool(sets[SetOnOffTechnologies])

    @staticmethod
    def define(m):
        helper = m.var(CapacityOnOffHelperVar)
        limit = m.expr(OnOffCapacityLimit)
        lhs = m.var(Capacity) + limit * m.var(TechOnVar) - helper
        return align_and_mask(lhs, helper.mask) <= limit
