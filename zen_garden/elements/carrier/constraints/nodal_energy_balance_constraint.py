from zen_garden.elements.carrier.expressions.nodal_net_supply import NodalNetSupply
from zen_garden.elements.carrier.parameters.demand import Demand
from zen_garden.elements.energy_system.sets import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.algebra import align_to
from zen_garden.model.component.constraint.constraint import GenericConstraint


class NodalEnergyBalanceConstraint(GenericConstraint):
    """Balance net carrier supply and demand at every node and time step."""

    name = "constraint_nodal_energy_balance"
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = r"\sym{nodal_net_supply} = \sym{demand}"

    @staticmethod
    def define(m):
        net_supply = m.expr(NodalNetSupply)
        return net_supply == align_to(m.param(Demand), net_supply, fill=None)
