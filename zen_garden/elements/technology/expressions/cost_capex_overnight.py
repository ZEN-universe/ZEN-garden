from zen_garden.elements.conversion_technology.expressions.conversion_overnight_capex import (  # noqa: E501
    ConversionOvernightCapex,
)
from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.storage_technology.expressions.storage_overnight_capex import (
    StorageOvernightCapex,
)
from zen_garden.elements.technology.masks import CapacityAdditionEligibleMask
from zen_garden.elements.transport_technology.expressions.transport_overnight_capex import (  # noqa: E501
    TransportOvernightCapex,
)
from zen_garden.model.algebra import combine
from zen_garden.model.component_types.expression import GenericExpression


class CostCapexOvernight(GenericExpression):
    """Overnight investment cost of power-capacity additions of every technology."""

    name = "cost_capex_overnight"
    symbol = r"I"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    dependencies = (
        ConversionOvernightCapex,
        StorageOvernightCapex,
        TransportOvernightCapex,
    )
    masks = (CapacityAdditionEligibleMask,)
    mask_default_value = 0.0
    formulation = (
        r"\sym{conversion_overnight_capex} + \sym{storage_overnight_capex}"
        r" + \sym{transport_overnight_capex}"
        r" \quad \text{(a term that is not defined counts as zero)}"
    )

    @staticmethod
    def define(m):
        # A skipped expression (no technologies of its type) gives 0 and is left
        # out of the sum.
        pieces = [
            m.expr(expression, default=0)
            for expression in (
                ConversionOvernightCapex,
                StorageOvernightCapex,
                TransportOvernightCapex,
            )
        ]
        return combine(*[piece for piece in pieces if not isinstance(piece, int)])
