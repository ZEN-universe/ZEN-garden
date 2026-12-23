"""Nodal carrier production from storage discharging."""

from linopy.expressions import LinearExpression

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.energy_system.set_carriers import SetCarriers
from zen_garden.model.component.set.technology.relation_technology_reference_carrier import (  # noqa: E501
    RelationTechnologyReferenceCarrier,
)
from zen_garden.model.component.variable.carrier.flow_import import FlowImport
from zen_garden.model.component.variable.storage_technology.flow_storage_discharge import (  # noqa: E501
    FlowStorageDischarge,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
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
