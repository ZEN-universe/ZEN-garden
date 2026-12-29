"""Containers for the input data of a model."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, NamedTuple

from zen_garden.model.element_type import ENERGY_SYSTEM, Owner, lineage


class ElementId(NamedTuple):
    """Identify the energy system, a carrier or a technology.

    The type is part of the identity because a carrier and a technology may have
    the same name.
    """

    name: str
    type: Owner


ENERGY_SYSTEM_ELEMENT = ElementId("EnergySystem", ENERGY_SYSTEM)
"""The energy system. Users address it by this name, e.g. in scenarios."""


class LoadedInputData:
    """The input data of all elements, as read from the dataset.

    Attributes:
        elements: All elements in the order in which they are loaded. This order
            determines the order of the time series, which can influence the time
            series aggregation.
        values: The parameter values by element and parameter name. Time series
            are added by the time series aggregation.
        time_series: The full-resolution time series of one year by element and
            parameter name, ``None`` for a parameter without data.
        yearly_variation: The yearly variation of time series by element and
            parameter name, only if there is an input file for it.
        year_specific: The time series that replace ``time_series`` in one year,
            by year and (element name, parameter name).
        units: The units by element and parameter name.
        reference_carrier: The reference carrier of each technology.
        input_carrier: The input carriers of each conversion technology.
        output_carrier: The output carriers of each conversion technology.
        retrofit_base_technology: The base technology of each retrofitting
            technology.
        existing_capacity_ids: The identifiers of the existing capacities of each
            technology.
    """

    def __init__(self) -> None:
        """Create a container without elements."""
        self.elements: list[ElementId] = []
        self.values: dict[ElementId, dict[str, Any]] = {}
        self.time_series: dict[ElementId, dict[str, Any]] = {}
        self.yearly_variation: dict[ElementId, dict[str, Any]] = {}
        self.year_specific: dict[int, dict[tuple[str, str], Any]] = {}
        self.units: dict[ElementId, dict[str, Any]] = {}
        self.reference_carrier: dict[str, list[str]] = {}
        self.input_carrier: dict[str, list[str]] = {}
        self.output_carrier: dict[str, list[str]] = {}
        self.retrofit_base_technology: dict[str, list[str]] = {}
        self.existing_capacity_ids: dict[str, Iterable[int]] = {}

    def add_element(self, element: ElementId) -> None:
        """Add an element without data after the existing elements."""
        self.elements.append(element)
        for data in (self.values, self.time_series, self.yearly_variation, self.units):
            data[element] = {}

    def elements_of(self, element_type: Owner) -> list[ElementId]:
        """Return the elements of a type, including those of its subtypes."""
        return [
            element
            for element in self.elements
            if element_type in lineage(element.type)
        ]

    def find_element(
        self, name: str, element_type: Owner | None = None
    ) -> ElementId | None:
        """Return the first element with this name (and type), or ``None``."""
        elements = (
            self.elements if element_type is None else self.elements_of(element_type)
        )
        return next((element for element in elements if element.name == name), None)

    def get_element(self, name: str, element_type: Owner) -> ElementId:
        """Return the element with this name and type.

        Raises:
            KeyError: If there is no such element.
        """
        element = self.find_element(name, element_type)
        if element is None:
            raise KeyError(f"Element {name!r} is not part of the model")
        return element
