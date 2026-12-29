"""Class defining retrofitting technologies."""

import logging

from zen_garden.model.element.conversion_technology import ConversionTechnology

logger = logging.getLogger(__name__)


class RetrofittingTechnology(ConversionTechnology):
    """Class defining retrofitting technologies."""

    # set label
    label = "set_retrofitting_technologies"
    location_type = "set_nodes"

    def prepare_input_data(self) -> None:
        """Load the retrofit relationship before generic parameter loading."""
        super().prepare_input_data()
        self.input_data.retrofit_base_technology[self.name] = (
            self.element_data_loader.extract_retrofit_base_technology()
        )
