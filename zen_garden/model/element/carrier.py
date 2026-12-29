"""Class defining a generic energy carrier."""

import logging

from zen_garden.model.element.element import Element

logger = logging.getLogger(__name__)


class Carrier(Element):
    """Class defining a generic energy carrier."""

    # set label
    name = "Carrier"
    label = "set_carriers"
    # empty list of elements
    list_of_elements: list[str] = []
