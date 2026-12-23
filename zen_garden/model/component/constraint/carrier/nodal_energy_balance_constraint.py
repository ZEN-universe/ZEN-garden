from zen_garden.model.component.algebra import align_to
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.carrier.nodal_net_supply import (
    NodalNetSupply,
)
from zen_garden.model.component.parameter.carrier.demand import Demand
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        net_supply = m.expr(NodalNetSupply)
        return net_supply == align_to(m.param(Demand), net_supply, fill=None)
