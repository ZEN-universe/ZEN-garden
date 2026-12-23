from zen_garden.model.component.algebra import combine
from zen_garden.model.component.expression.conversion_technology.conversion_overnight_capex import (  # noqa: E501
    ConversionOvernightCapex,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.storage_technology.storage_overnight_capex import (  # noqa: E501
    StorageOvernightCapex,
)
from zen_garden.model.component.expression.transport_technology.transport_overnight_capex import (  # noqa: E501
    TransportOvernightCapex,
)
from zen_garden.model.component.mask.technology import CapacityAdditionEligibleMask
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class CostCapexOvernight(GenericExpression):
    """Overnight investment cost of power-capacity additions of every technology."""

    name = "cost_capex_overnight"
    symbol = r"I"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    masks = (CapacityAdditionEligibleMask,)
    mask_default_value = 0.0
    formulation = (
        r"\sym{conversion_overnight_capex} + \sym{storage_overnight_capex}"
        r" + \sym{transport_overnight_capex}"
        r" \quad \text{(a term that is not defined counts as zero)}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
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
