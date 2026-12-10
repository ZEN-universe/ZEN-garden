import pandas as pd

from zen_garden.elements.energy_system.parameters.market_share_unbounded import (
    MarketShareUnbounded,
)
from zen_garden.elements.energy_system.sets.set_carriers import SetCarriers
from zen_garden.elements.energy_system.sets.set_technologies import SetTechnologies
from zen_garden.elements.technology.expressions.capacity_previous import (
    CapacityPrevious,
)
from zen_garden.elements.technology.sets.relation_technology_reference_carrier import (  # noqa: E501
    RelationTechnologyReferenceCarrier,
)
from zen_garden.model.component_types.expression import GenericExpression


class CapacityGrowthFromUnboundedMarket(GenericExpression):
    """Capacity growth supported by peers serving the same reference carrier."""

    name = "capacity_growth_from_unbounded_market"
    type = "technology"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = ("set_technologies", "set_location", "set_years")
    dependencies = (CapacityPrevious,)

    @staticmethod
    def _class_technologies(model_constructor, technology):
        """Return technologies belonging to the same concrete element class."""
        model = model_constructor.optimization_model
        element = model_constructor.element_registry.get_element_by_name(technology)
        if element is None:
            raise ValueError(f"Element {technology} not found")
        return model.sets[element.label]

    @classmethod
    def get_expression(cls, model_constructor):
        """Construct the model component.

        Summary:
            Capacity growth supported by peers serving the same reference carrier.

        Formulation:

        .. math::

             \\sum_{h\\prime\\ne h:c_{h\\prime}^{ref}
            =c_h^{ref}}s^{market}K^{previous}_{h\\prime,q,p,y}

        The formulation applies over valid combinations of the declared indices.
        Empty or masked combinations are not constructed.

        Notation:
            Symbols and indices follow ``sets_params_constraints.rst``.

        Args:
            model_constructor: Object containing the optimization model.

        Returns:
            Expression over its declared model indices.
        """
        model = model_constructor.optimization_model
        capacity_previous = model.expressions[CapacityPrevious]
        reference_carriers = {
            technology: model.sets.project_relation(
                RelationTechnologyReferenceCarrier,
                SetCarriers,
                set_technologies=technology,
            )[0]
            for technology in model.sets[SetTechnologies]
        }
        shares = {
            (technology, other): (
                model.parameters[MarketShareUnbounded]
                if other != technology
                and reference_carriers[technology] == reference_carriers[other]
                else 0
            )
            for technology in model.sets[SetTechnologies]
            for other in cls._class_technologies(model_constructor, technology)
        }
        shares = pd.Series(shares)
        shares.index.names = ["set_technologies", "set_other_technologies"]
        previous_other = capacity_previous.rename(
            {"set_technologies": "set_other_technologies"}
        )
        shares = shares.to_xarray().reindex(
            set_other_technologies=previous_other.indexes["set_other_technologies"],
            fill_value=0,
        )
        shares = shares.broadcast_like(capacity_previous.const).fillna(0)
        return (
            (shares * previous_other).where(shares != 0).sum("set_other_technologies")
        )
