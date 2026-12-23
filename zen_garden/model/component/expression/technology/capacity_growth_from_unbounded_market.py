import pandas as pd

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.technology.capacity_previous import (
    CapacityPrevious,
)
from zen_garden.model.component.parameter.energy_system.market_share_unbounded import (
    MarketShareUnbounded,
)
from zen_garden.model.component.set.energy_system import SetLocation, SetYears
from zen_garden.model.component.set.energy_system.set_carriers import SetCarriers
from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.technology.relation_technology_reference_carrier import (  # noqa: E501
    RelationTechnologyReferenceCarrier,
)
from zen_garden.model.model_view import ModelViewProtocol


def _class_technologies(m: ModelViewProtocol, technology):
    """Return the technologies of the same element type as ``technology``.

    The element type is looked up in the element registry (not a model
    component), so this is not recorded as a read.
    """
    element = m.elements.get_element_by_name(technology)
    if element is None:
        raise ValueError(f"Element {technology} not found")
    return m.sets[element.label]


class CapacityGrowthFromUnboundedMarket(GenericExpression):
    """Capacity growth supported by peers serving the same reference carrier."""

    name = "capacity_growth_from_unbounded_market"
    symbol = r"K^{\mathrm{diff,free}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\sum_{h' \ne h:\ c^{\mathrm{ref}}_{h'} = c^{\mathrm{ref}}_{h}} "
        r"\sym{market_share_unbounded} \, \sym[h',p,y]{capacity_previous}"
        r" \quad \text{summing over the technologies } h' \text{ of the same "
        r"technology type as } h"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        capacity_previous = m.expr(CapacityPrevious)
        market_share = m.param(MarketShareUnbounded)
        reference_carriers = {
            technology: m.sets.project_relation(
                RelationTechnologyReferenceCarrier,
                SetCarriers,
                set_technologies=technology,
            )[0]
            for technology in m.sets[SetTechnologies]
        }
        share_by_pair = {
            (technology, other): (
                market_share
                if other != technology
                and reference_carriers[technology] == reference_carriers[other]
                else 0
            )
            for technology in m.sets[SetTechnologies]
            for other in _class_technologies(m, technology)
        }
        share_series = pd.Series(share_by_pair)
        share_series.index.names = ["set_technologies", "set_other_technologies"]
        previous_other = capacity_previous.rename(
            {"set_technologies": "set_other_technologies"}
        )
        shares = share_series.to_xarray().reindex(
            set_other_technologies=previous_other.indexes["set_other_technologies"],
            fill_value=0,
        )
        shares = shares.broadcast_like(capacity_previous.const).fillna(0)
        return (
            (shares * previous_other).where(shares != 0).sum("set_other_technologies")
        )
