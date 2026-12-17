from typing import ClassVar

import xarray as xr

from zen_garden.model.component.mask.technology import PowerOperationMask
from zen_garden.model.component.parameter.conversion_technology.conversion_factor import (  # noqa: E501
    ConversionFactor,
)
from zen_garden.model.component.set.conversion_technology.relation_conversion_technology_input_carrier import (  # noqa: E501
    RelationConversionTechnologyInputCarrier,
)
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.energy_system.set_carriers import SetCarriers
from zen_garden.model.component.set.set import GenericRelationSet
from zen_garden.model.component.set.technology import SetConversionTechnologies
from zen_garden.model.component.set.technology.relation_technology_reference_carrier import (  # noqa: E501
    RelationTechnologyReferenceCarrier,
)
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.model_view import ModelViewProtocol


class FlowConversionInput(GenericVariable):
    """Variable for carrier input of conversion technologies."""

    name = "flow_conversion_input"
    symbol = r"F^{\mathrm{conv,in}}"
    indices = (
        SetConversionTechnologies,
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Carrier input of conversion technologies."
    unit_category = {"energy_quantity": 1, "time": -1}
    masks = (PowerOperationMask,)
    mask_default_value = 0.0
    index_relations: ClassVar[tuple[type[GenericRelationSet], ...]] = (
        RelationConversionTechnologyInputCarrier,
    )

    @classmethod
    def get_bounds(cls, m: ModelViewProtocol):
        """Bound the flow by the capacity bounds times the conversion factor.

        The reference carrier has factor 1; other carriers use the smallest and
        largest conversion factor of the technology over nodes and time.
        """
        technologies_carriers = ("set_conversion_technologies", "set_carriers")
        carriers = list(m.sets[SetCarriers])
        factor = m.param(ConversionFactor).sel(set_nodes=list(m.sets["set_nodes"]))
        other_dims = [dim for dim in factor.dims if dim not in technologies_carriers]
        reference = m.relation(
            RelationTechnologyReferenceCarrier, technologies_carriers
        )
        flows = m.relation(cls.index_relations[0], technologies_carriers)
        factor_lower = factor.min(other_dims).reindex(set_carriers=carriers)
        factor_upper = factor.max(other_dims).reindex(set_carriers=carriers)
        factor_lower = xr.where(reference, 1.0, factor_lower)
        factor_upper = xr.where(reference, 1.0, factor_upper)
        zero = flows & (factor_upper == 0)
        if zero.any():
            technology, carrier = (
                zero.where(zero, drop=True).stack(_i=zero.dims)["_i"].values[0]
            )
            rounding = m.config.solver.rounding_decimal_points_tsa
            raise ValueError(
                f"Maximum conversion factor of {technology} for carrier {carrier} "
                "is 0.\n Potentially, the conversion factor is too small "
                f"(1e-{rounding}), so that it is rounded to 0 after the time "
                "series aggregation."
            )
        capacity = m.var(Capacity, restrict=True)
        return capacity.lower * factor_lower, capacity.upper * factor_upper
