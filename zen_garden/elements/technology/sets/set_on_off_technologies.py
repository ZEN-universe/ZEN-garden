from zen_garden.elements.energy_system.sets.set_technologies import SetTechnologies
from zen_garden.model.component_types.set import GenericDomainSet


class SetOnOffTechnologies(GenericDomainSet):
    name = "set_on_off_technologies"
    set_symbol = r"\mathcal{H}^{\mathrm{on}}"
    doc = "Set of technologies with a minimum load, modeled with on/off binaries."
    subset_of = SetTechnologies

    @classmethod
    def get_data(cls, model_constructor):
        """Return the technologies whose minimum load is not zero everywhere."""
        registry = model_constructor.element_registry
        on_off = []
        for technology in model_constructor.model_schema.set_technologies:
            element = registry.get_element_by_name(technology)
            if element is None:
                raise KeyError(f"Technology {technology!r} is not registered")
            if not hasattr(element, "min_load"):
                raise AttributeError(f"Technology {technology!r} has no min_load")
            if set(element.min_load.values) != {0}:
                on_off.append(technology)
        return on_off
