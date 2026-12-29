from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.set import GenericDomainSet


class SetOnOffTechnologies(GenericDomainSet):
    name = "set_on_off_technologies"
    set_symbol = r"\mathcal{H}^{\mathrm{on}}"
    doc = "Set of technologies with a minimum load, modeled with on/off binaries."
    subset_of = SetTechnologies

    @classmethod
    def get_data(cls, builder):
        """Return the technologies whose minimum load is not zero everywhere."""
        data = builder.input_data
        on_off = []
        for technology in builder.model_schema.set_technologies:
            values = data.values[data.get_element(technology, SetTechnologies)]
            if "min_load" not in values:
                raise KeyError(f"Technology {technology!r} has no min_load")
            if set(values["min_load"].values) != {0}:
                on_off.append(technology)
        return on_off
