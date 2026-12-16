from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.elements.storage_technology.expressions.cost_capex_yearly_energy import (  # noqa: E501
    CostCapexYearlyEnergy,
)
from zen_garden.elements.technology.expressions.cost_capex_yearly import CostCapexYearly
from zen_garden.model.component_types.expression import GenericExpression


class CostCapexYearlyTotal(GenericExpression):
    """Total annualized CAPEX of power and storage energy capacity."""

    name = "cost_capex_yearly_total"
    symbol = r"C^{\mathrm{cap,tot}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    dependencies = (CostCapexYearly, CostCapexYearlyEnergy)
    formulation = (
        r"\sum_{\idx{set_technologies},\idx{set_location}} \sym{cost_capex_yearly}"
        r" + \sum_{\idx{set_storage_technologies},\idx{set_nodes}} "
        r"\sym{cost_capex_yearly_energy}"
    )

    @staticmethod
    def define(m):
        total = m.expr(CostCapexYearly).sum(["set_technologies", "set_location"])
        # 0 if the storage energy CAPEX was skipped (no storage technologies).
        energy = m.expr(CostCapexYearlyEnergy, default=0)
        if not isinstance(energy, int):
            total += energy.sum(["set_storage_technologies", "set_nodes"])
        return total
