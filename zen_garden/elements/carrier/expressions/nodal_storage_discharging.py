"""Nodal carrier production from storage discharging."""

from linopy.expressions import LinearExpression

from zen_garden.elements.carrier.variables.flow_import import FlowImport
from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.energy_system.sets.set_carriers import SetCarriers
from zen_garden.elements.storage_technology.variables.flow_storage_discharge import (
    FlowStorageDischarge,
)
from zen_garden.elements.technology.sets.relation_technology_reference_carrier import (  # noqa: E501
    RelationTechnologyReferenceCarrier,
)
from zen_garden.model.component.expression.expression import GenericExpression


class NodalStorageDischarging(GenericExpression):
    """Aggregate discharging flow by storage reference carrier and node."""

    name = "nodal_storage_discharging"
    symbol = r"F^{\mathrm{dis}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = (
        r"\sum_{\idx{set_storage_technologies} \in \set{set_storage_technologies}:"
        r"\, c^{\mathrm{ref}}_{\idx{set_storage_technologies}} = \idx{set_carriers}}"
        r" \sym{flow_storage_discharge}"
    )

    @staticmethod
    def define(m):
        flow = m.var(FlowStorageDischarge)
        if flow.size == 0:
            # No storage technologies: an expression without terms on the
            # carrier grid.
            return LinearExpression(m.template(FlowImport), flow.model)
        carrier_mask = m.relation(
            RelationTechnologyReferenceCarrier,
            dimensions=("set_storage_technologies", SetCarriers),
        ).reindex(
            {SetCarriers.name: m.sets[SetCarriers].coordinate_values},
            fill_value=False,
        )
        return flow.where(carrier_mask).sum("set_storage_technologies")
