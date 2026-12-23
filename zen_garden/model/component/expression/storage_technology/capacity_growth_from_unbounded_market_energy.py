import pandas as pd

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.storage_technology.capacity_previous_energy import (  # noqa: E501
    CapacityPreviousEnergy,
)
from zen_garden.model.component.parameter.energy_system.market_share_unbounded import (
    MarketShareUnbounded,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.energy_system.set_carriers import SetCarriers
from zen_garden.model.component.set.technology.relation_technology_reference_carrier import (  # noqa: E501
    RelationTechnologyReferenceCarrier,
)
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityGrowthFromUnboundedMarketEnergy(GenericExpression):
    """Storage energy growth supported by peer technologies."""

    name = "capacity_growth_from_unbounded_market_energy"
    symbol = r"E^{\mathrm{diff,free}}"
    unit_category = {"energy_quantity": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = (
        r"\sum_{h' \in \set{set_storage_technologies} \setminus \{h\},\ "
        r"c_{h'} = c_h} \sym{market_share_unbounded} \, "
        r"\sym[h',n,y]{capacity_previous_energy} \quad \text{with } c_h "
        r"\text{ the reference carrier of } h"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        previous = m.expr(CapacityPreviousEnergy)
        market_share = m.param(MarketShareUnbounded)
        technologies = m.sets[SetStorageTechnologies]
        reference_carriers = {
            technology: m.sets.project_relation(
                RelationTechnologyReferenceCarrier,
                SetCarriers,
                set_storage_technologies=technology,
            )[0]
            for technology in technologies
        }
        share_by_pair = {
            (technology, other): (
                market_share
                if other != technology
                and reference_carriers[technology] == reference_carriers[other]
                else 0
            )
            for technology in technologies
            for other in technologies
        }
        share_series = pd.Series(share_by_pair)
        share_series.index.names = [
            "set_storage_technologies",
            "set_other_storage_technologies",
        ]
        previous_other = previous.rename(
            {"set_storage_technologies": "set_other_storage_technologies"}
        )
        shares = share_series.to_xarray().reindex(
            set_other_storage_technologies=previous_other.indexes[
                "set_other_storage_technologies"
            ],
            fill_value=0,
        )
        shares = shares.broadcast_like(previous.const).fillna(0)
        return (
            (shares * previous_other)
            .where(shares != 0)
            .sum("set_other_storage_technologies")
        )
