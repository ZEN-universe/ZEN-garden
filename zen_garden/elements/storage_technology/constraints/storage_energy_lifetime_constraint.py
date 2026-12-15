from zen_garden.elements.storage_technology.expressions.surviving_capacity_additions_energy import (  # noqa: E501
    SurvivingCapacityAdditionsEnergy,
)
from zen_garden.elements.storage_technology.masks import EnergyCapacityAvailableMask
from zen_garden.elements.storage_technology.parameters.existing_capacities_energy import (  # noqa: E501
    ExistingCapacitiesEnergy,
)
from zen_garden.elements.storage_technology.variables.capacity_energy import (
    CapacityEnergy,
)
from zen_garden.model.algebra import align_to, combine
from zen_garden.model.component_types.constraint import GenericConstraint


class StorageEnergyLifetimeConstraint(GenericConstraint):
    """Define storage energy capacity from existing and surviving vintages."""

    name = "constraint_storage_energy_lifetime"
    indices = ("set_storage_technologies", "set_nodes", "set_years")
    masks = (EnergyCapacityAvailableMask,)

    @classmethod
    def get_constraint(cls, model_constructor):
        r"""Construct end-of-year storage energy capacity.

        Summary:
            Combine existing and surviving modeled storage energy capacity.

        Formulation:

        .. math::

            E_{h,n,y}=e^{existing}_{h,n,y}
            +\sum_{v\in\mathcal V^{active}_{h,y}}\Delta E_{h,n,v}

        Notation:
            Symbols and indices follow ``sets_params_constraints.rst``.

        Args:
            model_constructor: Object containing the optimization model.

        Returns:
            End-of-year storage energy-capacity constraint.
        """
        model = model_constructor.optimization_model
        lhs = combine(
            model.variables[CapacityEnergy],
            -model.expressions[SurvivingCapacityAdditionsEnergy],
        )
        rhs = align_to(model.parameters[ExistingCapacitiesEnergy], lhs, fill=None)
        return lhs == rhs
