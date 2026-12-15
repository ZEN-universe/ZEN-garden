"""End-of-year available-capacity constraint."""

from zen_garden.elements.technology.expressions.surviving_capacity_additions import (
    SurvivingCapacityAdditions,
)
from zen_garden.elements.technology.masks import CapacityAvailableMask
from zen_garden.elements.technology.parameters.existing_capacities import (
    ExistingCapacities,
)
from zen_garden.elements.technology.variables.capacity import Capacity
from zen_garden.model.algebra import align_to, combine
from zen_garden.model.component_types.constraint import GenericConstraint


class TechnologyLifetimeConstraint(GenericConstraint):
    """Define end-of-year capacity from existing and surviving vintages."""

    name = "constraint_technology_lifetime"
    indices = ("set_technologies", "set_location", "set_years")
    masks = (CapacityAvailableMask,)

    @staticmethod
    def define(m):
        """Summary:
            Define end-of-year capacity from existing and surviving vintages.

        Formulation:

        .. math::

            K_{h,q,p,y} =k^{existing}_{h,q,p,y} + \\sum_{v \\in \\mathcal
            V^{active}_{h,y}} \\Delta K_{h,q,p,v}

        Notation:
            Symbols and indices follow ``sets_params_constraints.rst``.
        """
        lhs = combine(m.var(Capacity), -m.expr(SurvivingCapacityAdditions))
        return lhs == align_to(m.param(ExistingCapacities), lhs, fill=None)
