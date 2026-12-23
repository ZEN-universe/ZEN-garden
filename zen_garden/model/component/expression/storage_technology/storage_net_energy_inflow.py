"""Net energy entering storage during a storage time step."""

from zen_garden.model.component.algebra import map_and_expand
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.storage_technology.storage_time import (
    get_previous_storage_time_step_arrays,
)
from zen_garden.model.component.parameter.energy_system.duration_representative_hours_storage import (  # noqa: E501
    DurationRepresentativeHoursStorage,
)
from zen_garden.model.component.parameter.storage_technology.efficiency_charge import (
    EfficiencyCharge,
)
from zen_garden.model.component.parameter.storage_technology.efficiency_discharge import (  # noqa: E501
    EfficiencyDischarge,
)
from zen_garden.model.component.parameter.storage_technology.flow_storage_inflow import (  # noqa: E501
    FlowStorageInflow,
)
from zen_garden.model.component.parameter.storage_technology.self_discharge import (
    SelfDischarge,
)
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHoursStorage,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.flow_storage_charge import (
    FlowStorageCharge,
)
from zen_garden.model.component.variable.storage_technology.flow_storage_discharge import (  # noqa: E501
    FlowStorageDischarge,
)
from zen_garden.model.component.variable.storage_technology.flow_storage_spillage import (  # noqa: E501
    FlowStorageSpillage,
)
from zen_garden.model.model_view import ModelViewProtocol


class StorageNetEnergyInflow(GenericExpression):
    """Net storage inflow from charge, discharge, inflow and spillage."""

    name = "storage_net_energy_inflow"
    symbol = r"F^{\mathrm{stor,net}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHoursStorage,
    )
    formulation = (
        r"\mu_{h,n,y,\tilde{r}} \left(\sym{efficiency_charge} \, "
        r"\sym{flow_storage_charge} - \sym{flow_storage_discharge} / "
        r"\sym{efficiency_discharge} + \sym{flow_storage_inflow} - "
        r"\sym{flow_storage_spillage}\right) \quad \text{if } (y, \tilde{r}) "
        r"\text{ is coupled to its predecessor, else } 0, \quad \text{with } r "
        r"\text{ the operational hour of } \tilde{r}, \ \mu_{h,n,y,\tilde{r}} = "
        r"\frac{1 - (1 - \sym{self_discharge})"
        r"^{\sym{duration_representative_hours_storage}}}{\sym{self_discharge}} "
        r"\text{ if } \sym{self_discharge} \ne 0, \text{ else } "
        r"\mu_{h,n,y,\tilde{r}} = \sym{duration_representative_hours_storage}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        self_discharge = m.param(SelfDischarge)
        duration = m.param(DurationRepresentativeHoursStorage)
        with_discharge = (1 - (1 - self_discharge) ** duration) / self_discharge
        multiplier = with_discharge.where(self_discharge != 0, 0.0) + duration.where(
            self_discharge == 0, 0.0
        )
        net_flow = (
            m.var(FlowStorageCharge) * m.param(EfficiencyCharge)
            - m.var(FlowStorageDischarge).to_linexpr() / m.param(EfficiencyDischarge)
            + m.param(FlowStorageInflow)
            - m.var(FlowStorageSpillage)
        )
        # Operational representative hour selected by each storage hour.
        to_operation = m.time_steps.storage_to_operation
        assert to_operation is not None
        years = list(m.sets[SetYears])
        to_operation = to_operation.loc[
            to_operation.index.get_level_values("set_years").isin(years)
        ]
        mapped = map_and_expand(net_flow, to_operation)
        _, _, coupling_mask = get_previous_storage_time_step_arrays(m)
        return (mapped * multiplier).where(coupling_mask, 0.0)
