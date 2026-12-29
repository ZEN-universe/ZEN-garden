"""Functions to apply time series aggregation to time series."""

import copy
import logging
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from zen_garden.input.input_data import (
    ENERGY_SYSTEM_ELEMENT,
    ElementId,
    LoadedInputData,
    PreparedInputData,
)
from zen_garden.model.component_registry import element_type_named
from zen_garden.model.horizon_state import HORIZON_PARAMETERS

if TYPE_CHECKING:
    from zen_garden.input.attribute_data_loader import AttributeDataLoader
    from zen_garden.model.schema import ModelSchema
    from zen_garden.model.time_steps import TimeStepsDicts

logger = logging.getLogger(__name__)


def _unstack_time(series: pd.Series, time_level: str) -> pd.DataFrame:
    """Equivalent of ``series.unstack(level=time_level).T``.

    If the index is a full product with the time steps as last level (as
    created for default outputs), the values are reshaped with numpy, which is
    much faster than unstacking. Rows and columns are sorted by their codes,
    as unstack does. Otherwise, pandas' unstack is used.

    :param series: time series with a MultiIndex containing the time level
    :param time_level: name of the time level
    :return: DataFrame with the time steps as index and the other levels as columns
    """
    fast = _unstack_time_by_reshape(series, time_level)
    if fast is not None:
        return fast
    return series.unstack(level=time_level).T


def _unstack_time_by_reshape(series: pd.Series, time_level: str):
    """Reshape-based unstacking, returns None if the index is not supported."""
    index = series.index
    if (
        not isinstance(index, pd.MultiIndex)
        or index.nlevels < 2
        or index.names[-1] != time_level
        or len(index) == 0
    ):
        return None
    codes = np.vstack([np.asarray(level_codes) for level_codes in index.codes])
    if (codes < 0).any():
        return None
    # only full products in which all level values are used (as for default
    # outputs), since unstack orders differently with unused level values
    for level_codes, level in zip(codes, index.levels, strict=True):
        if len(np.unique(level_codes)) != len(level):
            return None
    time_codes = codes[-1]
    other_codes = codes[:-1]
    # the time steps of one column form a contiguous block
    changes = np.flatnonzero((other_codes[:, 1:] != other_codes[:, :-1]).any(axis=0))
    n_time = changes[0] + 1 if len(changes) else len(index)
    if len(index) % n_time != 0:
        return None
    n_columns = len(index) // n_time
    # all blocks must contain the same time steps in the same order
    time_blocks = time_codes.reshape(n_columns, n_time)
    if not (time_blocks == time_blocks[0]).all():
        return None
    if len(np.unique(time_blocks[0])) != n_time:
        return None
    # the other levels must be constant within a block and unique across blocks
    other_blocks = other_codes.reshape(len(other_codes), n_columns, n_time)
    if not (other_blocks == other_blocks[:, :, :1]).all():
        return None
    column_codes = other_blocks[:, :, 0]
    if np.unique(column_codes, axis=1).shape[1] != n_columns:
        return None
    # sort rows and columns by their codes, as unstack does
    time_order = np.argsort(time_blocks[0], kind="stable")
    column_order = np.lexsort(column_codes[::-1])
    values = series.to_numpy().reshape(n_columns, n_time)
    values = values[column_order][:, time_order].T
    # same memory layout as the result of unstack (column-wise contiguous), since
    # the layout affects the floating point rounding of sums and means
    values = np.asfortranarray(values)
    time_index = index.levels[-1].take(time_blocks[0][time_order])
    time_index.name = time_level
    sorted_column_codes = column_codes[:, column_order]
    if len(other_codes) == 1:
        columns = index.levels[0].take(sorted_column_codes[0])
        columns.name = index.names[0]
    else:
        columns = pd.MultiIndex(
            levels=list(index.levels[:-1]),  # type: ignore[arg-type]
            codes=sorted_column_codes,  # type: ignore[arg-type]
            names=index.names[:-1],
            verify_integrity=False,
        ).remove_unused_levels()
    return pd.DataFrame(values, index=time_index, columns=columns, copy=False)


def _is_constant(df: pd.DataFrame) -> np.ndarray:
    """Equivalent of ``df.nunique(dropna=False) == 1`` for numeric frames.

    :param df: DataFrame whose columns are checked
    :return: boolean array, True for constant columns
    """
    values = df.to_numpy()
    if len(values) == 0 or values.dtype.kind not in "fiub":
        return (df.nunique(dropna=False) == 1).to_numpy()
    first = values[0]
    is_equal = values == first
    if values.dtype.kind == "f":
        # NaN counts as one distinct value
        is_equal |= np.isnan(values) & np.isnan(first)
    return is_equal.all(axis=0)


class TimeSeriesAggregation(object):
    """Aggregate the time series of the loaded input data.

    :meth:`aggregate` returns the data the model is built from and sets the time
    steps in ``time_steps``. An instance is used for one aggregation.
    """

    input_data: LoadedInputData
    prepared: PreparedInputData

    def __init__(
        self,
        model_schema: "ModelSchema",
        time_steps: "TimeStepsDicts",
        attribute_data_loader: "AttributeDataLoader",
    ):
        """Initializes the time series aggregation.

        :param model_schema: The global model schema
        :param time_steps: The time steps, which the aggregation sets
        :param attribute_data_loader: Loader for the energy_system folder
        """
        # initiate dictionary for saving year specific TSA results
        self.year_specific_tsa: dict[int, dict[tuple[str, str], Any]] = {}
        self.model_schema = model_schema
        self.time_steps = time_steps
        self.attribute_data_loader = attribute_data_loader

        self.header_set_time_steps = self.config.analysis.header_data_inputs.set_hours
        # if set_hours as input (because already aggregated), use this as
        # base time step, otherwise self.set_hours
        self.set_hours_unaggregated = self.model_schema.set_hours
        self.number_typical_periods = min(
            self.config.system.unaggregated_time_steps_per_year,
            self.config.system.aggregated_time_steps_per_year,
        )
        self.conducted_tsa = False
        # unstacked raw time series, reused when setting the aggregated time series
        self._unstacked_raw_ts: dict[tuple[str, str], pd.DataFrame] = {}

    def aggregate(self, loaded: LoadedInputData) -> PreparedInputData:
        """Aggregate the time series and set the time steps.

        The data is aggregated for a single year and then concatenated.

        :param loaded: The input data with the time series
        :return: The input data with aggregated time series
        """
        logger.info("\n--- Time series aggregation ---\n")
        self.input_data = loaded
        self.prepared = PreparedInputData.from_loaded(
            loaded, exclude=HORIZON_PARAMETERS
        )
        self.get_excluded_ts()
        # if number of time steps >= number of base time steps, skip aggregation
        if (
            self.number_typical_periods < np.size(self.set_hours_unaggregated)
            and self.config.system.conduct_time_series_aggregation
        ):
            # select time series
            self.select_ts_of_all_elements()
            # make copy of raw time series
            self.df_ts_raw_copy = self.df_ts_raw.copy()
            if not self.df_ts_raw.empty:
                # run time series aggregation to create typical periods
                self.run_tsa()
            # nothing to aggregate
            else:
                assert len(self.excluded_ts) == 0, (
                    "Do not exclude any time series from aggregation, if there "
                    "is then nothing else to aggregate!"
                )
                # aggregate to single time step
                self.single_ts_tsa()
        else:
            self.typical_periods = pd.DataFrame()
            set_hours = self.set_hours_unaggregated
            time_step_duration = self.time_steps.calculate_time_step_duration(
                set_hours, self.set_hours_unaggregated
            )
            sequence_time_steps = np.concatenate(
                [
                    [time_step] * time_step_duration[time_step]
                    for time_step in time_step_duration
                ]
            )
            self.set_time_attributes(time_step_duration, sequence_time_steps)
            # set aggregated time series
            self.set_aggregated_ts_all_elements()
        # set aggregated time steps to time step object
        self.time_steps.set_aggregated_time_steps(self)
        # repeat order of operational time steps and link with investment and
        # yearly time steps
        self.repeat_sequence_time_steps_for_all_years()
        logger.info("Calculate operational time steps for storage levels")
        self.calculate_time_steps_storage_level()
        self.time_steps.initialize_representative_hours(
            self.model_schema.set_years_entire_horizon,
            self.config.system,
        )
        self._convert_time_series_to_representative_hours()
        energy_system_values = self.prepared.values[ENERGY_SYSTEM_ELEMENT]
        energy_system_values["weight_representative_hours"] = (
            self.time_steps.weight_representative_hours
        )
        energy_system_values["duration_representative_hours_storage"] = (
            self.time_steps.duration_representative_hours_storage
        )
        return self.prepared

    @property
    def config(self):
        """Return the canonical configuration from the model schema."""
        return self.model_schema.config

    def select_ts_of_all_elements(self):
        """This method retrieves the raw time series for the aggregation of all
        input data sets.
        """
        dict_raw_ts = {}
        for element in self.input_data.elements:
            df_ts_raw = self.extract_raw_ts(element, self.header_set_time_steps)
            if not df_ts_raw.empty:
                dict_raw_ts[element.name] = df_ts_raw
        if dict_raw_ts:
            self.df_ts_raw = pd.concat(
                dict_raw_ts.values(), axis=1, keys=dict_raw_ts.keys()
            )
        else:
            self.df_ts_raw = pd.Series()

    def substitute_column_names(self, direction="flatten", year_specific=False):
        """This method substitutes the column names to have flat columns names
        (otherwise sklearn warning).

        :param direction: flatten or raise
        """
        if direction == "flatten":
            self.column_names_original = self.df_ts_raw.columns
            self.column_names_flat = [
                str(index) for index in self.column_names_original
            ]
            self.df_ts_raw.columns = self.column_names_flat
        elif direction == "raise":
            self.typical_periods = self.typical_periods[self.column_names_flat]
            self.typical_periods.columns = self.column_names_original

    def run_tsa(self, year_specific=None):
        """This method runs the time series aggregation."""
        # import lazily, since tsam (and sklearn) are slow to import
        import tsam
        from tsam import ClusterConfig, ExtremeConfig

        # substitute column names
        self.substitute_column_names(direction="flatten", year_specific=year_specific)
        cluster_config = ClusterConfig(
            method=self.config.analysis.time_series_aggregation.clusterMethod,
            solver=self.config.analysis.time_series_aggregation.solver,
            representation=self.config.analysis.time_series_aggregation.representationMethod,
        )
        if (
            self.config.analysis.time_series_aggregation.extremePeriodMethod.lower()
            == "none"
        ):
            extreme_config = None
        else:
            extreme_config = ExtremeConfig(
                method=self.config.analysis.time_series_aggregation.extremePeriodMethod
            )
        self.aggregation = tsam.aggregate(
            data=self.df_ts_raw,
            n_clusters=self.number_typical_periods,
            period_duration=self.config.analysis.time_series_aggregation.hoursPerPeriod,
            temporal_resolution=self.config.analysis.time_series_aggregation.resolution,
            cluster=cluster_config,
            extremes=extreme_config,
            preserve_column_means=(
                self.config.analysis.time_series_aggregation.rescaleClusterPeriods
            ),
        )
        # create typical periods
        self.typical_periods = self.aggregation.cluster_representatives.reset_index(
            drop=True
        )
        self.set_time_attributes(
            self.aggregation.cluster_counts,
            self.aggregation.cluster_assignments,
        )
        # resubstitute column names
        self.substitute_column_names(direction="raise")
        # set aggregated time series
        if year_specific is None:
            self.set_aggregated_ts_all_elements()
            self.conducted_tsa = True

    def set_aggregated_ts_all_elements(self):
        """This method sets the aggregated time series and sets the necessary
        attributes after the aggregation.
        """
        # sort typical periods to avoid indexing past lexsort depth
        self.typical_periods = self.typical_periods.sort_index(axis=1)
        # sets the aggregated time series of each element
        for element in self.input_data.elements:
            raw_ts = self.input_data.time_series[element]
            # iterate through raw time series
            for ts in raw_ts:
                if raw_ts[ts] is None:
                    continue
                index_names = list(raw_ts[ts].index.names)
                index_names.remove(self.header_set_time_steps)
                df_ts = self._unstacked_raw_ts.get((element.name, ts))
                if df_ts is None:
                    df_ts = raw_ts[ts].unstack(level=index_names)

                if (element.name, ts) not in self.excluded_ts:
                    df_aggregated_ts = self._build_aggregated_ts(
                        df_ts, element.name, ts, index_names
                    )
                    if df_aggregated_ts is not None:
                        self.prepared.values[element][ts] = df_aggregated_ts
                        continue

                df_aggregated_ts = pd.DataFrame(
                    index=self.set_hours, columns=df_ts.columns
                )
                # columns which are in aggregated time series and which are not
                if (
                    element.name in self.typical_periods
                    and ts in self.typical_periods[element.name]
                ):
                    df_typical_periods = self.typical_periods[element.name, ts]
                    aggregated_columns = df_ts.columns.intersection(
                        df_typical_periods.columns
                    )
                    not_aggregated_columns = df_ts.columns.difference(
                        df_typical_periods.columns
                    )
                    # aggregated columns
                    df_aggregated_ts[aggregated_columns] = self.typical_periods[
                        element.name, ts
                    ][aggregated_columns]
                else:
                    not_aggregated_columns = df_ts.columns
                # not aggregated columns because excluded
                if (element.name, ts) in self.excluded_ts:
                    df_aggregated_ts = self.manually_aggregate_ts(df_ts)
                # not aggregated columns because constant
                else:
                    df_aggregated_ts[not_aggregated_columns] = df_ts.loc[
                        df_aggregated_ts.index, not_aggregated_columns
                    ]
                # reorder
                df_aggregated_ts.index.names = [self.header_set_time_steps]
                df_aggregated_ts.columns.names = index_names
                df_aggregated_ts = df_aggregated_ts.stack(
                    index_names, future_stack=True
                )
                df_aggregated_ts.index = df_aggregated_ts.index.reorder_levels(
                    index_names + [self.header_set_time_steps]
                )
                self.prepared.values[element][ts] = df_aggregated_ts
        # free the memory of the cached unstacked time series
        self._unstacked_raw_ts = {}

    def _build_aggregated_ts(self, df_ts, element_name, ts, index_names):
        """Builds the aggregated time series of one parameter with numpy.

        Equivalent to filling a DataFrame indexed by the aggregated time steps
        with the typical periods (aggregated columns) and the raw values (constant
        columns) and stacking it, but much faster.

        :param df_ts: unstacked raw time series (time steps x columns)
        :param element_name: name of the element
        :param ts: name of the time series
        :param index_names: names of the non-time index levels
        :return: aggregated time series, or None if the layout is not supported
        """
        hours = pd.Index(self.set_hours, name=self.header_set_time_steps)
        columns = df_ts.columns
        if not columns.is_unique or df_ts.to_numpy().dtype.kind != "f":
            return None
        if columns.nlevels != len(index_names):
            return None
        aggregated_values = np.full((len(hours), len(columns)), np.nan)
        is_aggregated = np.zeros(len(columns), dtype=bool)
        if (
            element_name in self.typical_periods
            and ts in self.typical_periods[element_name]
        ):
            df_typical_periods = self.typical_periods[element_name, ts]
            aggregated_columns = columns.intersection(df_typical_periods.columns)
            if len(aggregated_columns) > 0:
                positions = columns.get_indexer(aggregated_columns)
                aggregated_values[:, positions] = (
                    df_typical_periods[aggregated_columns]
                    .reindex(hours)
                    .to_numpy(dtype=float)
                )
                is_aggregated[positions] = True
        # columns which are not aggregated because they are constant
        if not is_aggregated.all():
            row_positions = df_ts.index.get_indexer(hours)
            if (row_positions < 0).any():
                return None
            aggregated_values[:, ~is_aggregated] = df_ts.to_numpy()[row_positions][
                :, ~is_aggregated
            ]
        # time step by time step with the columns in their order (as stack does)
        n_hours, n_columns = aggregated_values.shape
        if isinstance(columns, pd.MultiIndex):
            column_levels = list(columns.levels)
            column_codes = [np.asarray(codes) for codes in columns.codes]
        else:
            column_codes_single, column_level = pd.factorize(columns, sort=True)
            if (column_codes_single < 0).any():
                return None
            column_levels = [column_level]
            column_codes = [column_codes_single]
        index = pd.MultiIndex(
            levels=[*column_levels, hours],
            codes=[
                *(np.tile(codes, n_hours) for codes in column_codes),
                np.repeat(np.arange(n_hours), n_columns),
            ],
            names=[*index_names, self.header_set_time_steps],
            verify_integrity=False,
        )
        return pd.Series(aggregated_values.ravel(), index=index)

    def get_excluded_ts(self):
        """Gets the names of all elements and parameter ts that shall be
        excluded from the time series aggregation.
        """
        self.excluded_ts = []
        if self.config.system.exclude_parameters_from_TSA:
            excluded_parameters = self.attribute_data_loader.read_yaml(
                "exclude_parameter_from_TSA"
            )
            # exclude file exists
            if excluded_parameters is not None:
                for element_name, parameters in excluded_parameters.items():
                    if isinstance(parameters, str):
                        parameters = [parameters]
                    element = self.input_data.find_element(element_name)
                    # specific element
                    if element is not None:
                        time_series = self.input_data.time_series[element]
                        if parameters is None:
                            logger.warning(
                                f"Excluding all parameters "
                                f"{', '.join(time_series)} "
                                f"of {element_name} from time series "
                                "aggregation"
                            )
                            for parameter_name in time_series:
                                self.excluded_ts.append((element_name, parameter_name))
                        else:
                            for parameter in parameters:
                                if parameter in time_series:
                                    self.excluded_ts.append((element_name, parameter))
                    # for an entire set of elements
                    else:
                        if parameters is None:
                            logger.warning(
                                "Please specify at least one parameter to "
                                "exclude from time series aggregation when not "
                                "providing a specific element"
                            )
                        else:
                            element_type = element_type_named(element_name)
                            if element_type is not None:
                                type_elements = self.input_data.elements_of(
                                    element_type
                                )
                                for parameter in parameters:
                                    logger.info(
                                        f"Parameter {parameter} is excluded from "
                                        "time series aggregation for all elements "
                                        f"in {element_name}"
                                    )
                                    self.excluded_ts.extend(
                                        (type_element.name, parameter)
                                        for type_element in type_elements
                                        if parameter
                                        in self.input_data.time_series[type_element]
                                    )
                            else:
                                logger.warning(
                                    f"Exclusion from time series aggregation: "
                                    f"{element_name} is neither a specific "
                                    f"element nor an element type."
                                )
            # remove duplicates
            self.excluded_ts = [*set(self.excluded_ts)]
            self.excluded_ts.sort()

    def manually_aggregate_ts(self, df):
        """Manually aggregates time series for excluded parameters.

        :param df: dataframe that is manually aggregated
        :return: agg_df: aggregated dataframe
        """
        agg_df = pd.DataFrame(index=self.set_hours, columns=df.columns)
        tsa_options = self.config.analysis.time_series_aggregation
        if tsa_options["representationMethod"] == "mean":
            representation_method = "mean"
        elif tsa_options["representationMethod"] == "mediod":
            representation_method = "median"
        elif tsa_options["representationMethod"] is None:
            if tsa_options["clusterMethod"] == "kmeans":
                representation_method = "mean"
            elif (
                tsa_options["clusterMethod"] == "kmedoids"
                or tsa_options["clusterMethod"] == "hierarchical"
            ):
                representation_method = "median"
            else:
                raise NotImplementedError(
                    f"Default representation method not yet implemented for "
                    f"cluster method {tsa_options['clusterMethod']} manually "
                    "aggregating excluded time series"
                )
        else:
            raise NotImplementedError(
                f"Representation method "
                f"{self.config.analysis.time_series_aggregation.representationMethod} "
                "not yet implemented for manually aggregating excluded time "
                "series"
            )

        for time_step in self.set_hours:
            df_slice = df.loc[self.sequence_time_steps == time_step]
            if representation_method == "mean":
                agg_df.loc[time_step] = df_slice.mean(axis=0)
            else:
                agg_df.loc[time_step] = df_slice.median(axis=0)
        return agg_df.astype(float)

    def extract_raw_ts(self, element: ElementId, header_set_time_steps):
        """Extract the time series from an element and concatenates the
        non-constant time series to a pd.DataFrame.

        :param element: element of the optimization
        :param header_set_time_steps: name of set_hours
        :return: df_ts_raw: pd.DataFrame with non-constant time series
        """
        dict_raw_ts = {}
        raw_ts = self.input_data.time_series[element]
        for ts in raw_ts:
            if raw_ts[ts] is None:
                continue
            raw_ts[ts].name = ts
            df_ts = _unstack_time(raw_ts[ts], header_set_time_steps)
            # cache the unstacked time series, unstacking is expensive
            self._unstacked_raw_ts[(element.name, ts)] = df_ts
            # select time series that are not constant (rows have more
            # than 1 unique entries)
            df_ts_non_constant = df_ts[df_ts.columns[~_is_constant(df_ts)]]
            if (element.name, ts) in self.excluded_ts:
                df_empty = pd.DataFrame(index=df_ts_non_constant.index)
                dict_raw_ts[ts] = df_empty
            else:
                if isinstance(df_ts_non_constant.columns, pd.MultiIndex):
                    df_ts_non_constant.columns = (
                        df_ts_non_constant.columns.to_flat_index()
                    )
                dict_raw_ts[ts] = df_ts_non_constant
        if not dict_raw_ts:
            return pd.DataFrame()
        return pd.concat(dict_raw_ts.values(), axis=1, keys=dict_raw_ts.keys())

    def run_tsa_for_year_specific_ts(self, new_sequence_time_steps):
        """This method runs the time series aggregation for year-specific time
        series.

        Args:
            new_sequence_time_steps: old sequence of time steps that is now
                overwritten with new sequence of year specific TSA for
                respective year
            new_sequence_time_steps: new sequence of time steps updated with
                year specific TSA sequence
        """
        header_set_time_steps = self.config.analysis.header_data_inputs.set_hours
        # only run specific TSA if TSA is activated and
        # set_hours_unaggregated > aggregated_time_steps
        if (
            self.number_typical_periods < np.size(self.set_hours_unaggregated)
            and self.config.system.conduct_time_series_aggregation
        ):
            for year in self.input_data.year_specific:
                # create empty dictionary for saving year specific TSA results
                self.year_specific_tsa[year] = {}
                # make copy of raw time series
                year_raw_ts = self.df_ts_raw_copy.copy()
                elements_time_series = year_raw_ts.columns.droplevel(
                    list(range(2, year_raw_ts.columns.nlevels))
                ).unique()
                year_specific = self.input_data.year_specific[year]
                for element, ts in elements_time_series:
                    unstacked = year_raw_ts.unstack(header_set_time_steps)
                    if (element, ts) in year_specific:
                        index = year_specific[(element, ts)].index
                        if index.size > unstacked[element, ts].size:
                            index = pd.MultiIndex.from_tuples(
                                [(element, ts, node, time) for node, time in index],
                                names=[None, None, "node", "time"],
                            )
                            unstacked = unstacked.reindex(unstacked.index.union(index))
                            unstacked[element, ts].update(year_specific[(element, ts)])
                        unstacked[element, ts] = year_specific[(element, ts)]
                    else:
                        ts_adjusted = self.multiply_yearly_variation(
                            self.input_data.find_element(element),
                            ts,
                            year_raw_ts.unstack(header_set_time_steps)[element, ts],
                            year,
                        )
                        unstacked[element, ts] = ts_adjusted
                    year_raw_ts = unstacked.unstack(level=header_set_time_steps).T
                self.df_ts_raw = year_raw_ts
                if not self.df_ts_raw.empty:
                    # run time series aggregation to create typical periods
                    self.run_tsa(year_specific=year)
                # nothing to aggregate
                else:  # ToDo can this be removed?
                    assert len(self.excluded_ts) == 0, (
                        "Do not exclude any time series from aggregation if "
                        "there is then nothing else to aggregate!"
                    )
                    # aggregate to single time step
                    self.single_ts_tsa()
                # overwrite time_step_sequence here
                base_time_steps = self.time_steps.decode_time_step(year, "yearly")
                new_sequence_time_steps[base_time_steps.squeeze()] = (
                    self.sequence_time_steps
                )
                # save year specific TSA results
                self.year_specific_tsa[year] = self.typical_periods
        return new_sequence_time_steps

    def link_time_steps(self):
        """Calculates the necessary overlapping time steps of the investment and
        operation of a technology for all years.

        It sets the union of the time steps for investment, operation and years.
        """
        list_sequence_time_steps = [
            self.time_steps.sequence_time_steps_yearly,
            self.time_steps.sequence_time_steps_operation,
        ]
        old_sequence_time_steps = copy.copy(
            self.time_steps.sequence_time_steps_operation
        )
        unique_time_steps_sequences = self.unique_time_steps_multiple_indices(
            list_sequence_time_steps
        )
        if unique_time_steps_sequences:
            set_hours, time_steps_duration, sequence_time_steps = (
                unique_time_steps_sequences
            )
            # set sequence time steps
            self.time_steps.time_steps_operation = set_hours
            self.time_steps.time_steps_operation_duration = time_steps_duration
            self.time_steps.sequence_time_steps_operation = sequence_time_steps
            # time series parameters
            for element in self.input_data.elements:
                self.overwrite_ts_with_expanded_timeindex(
                    element, old_sequence_time_steps
                )
        else:
            for element in self.input_data.elements:
                # check to multiply the time series with the yearly variation
                self.overwrite_ts_without_expanded_timeindex(element)

    def overwrite_ts_with_expanded_timeindex(self, element, old_sequence_time_steps):
        """This method expands the aggregated time series to match the extended
        operational time steps because of matching the investment and
        operational time sequences.

        :param element: element of the optimization
        :param old_sequence_time_steps: old order of operational time steps
        """
        header_set_time_steps = self.config.analysis.header_data_inputs.set_hours
        idx_old2new = np.array(
            [
                np.unique(
                    old_sequence_time_steps[
                        np.argwhere(
                            idx == self.time_steps.sequence_time_steps_operation
                        )
                    ]
                )
                for idx in self.time_steps.time_steps_operation
            ]
        ).squeeze()
        values = self.prepared.values[element]
        for ts, raw_ts in self.input_data.time_series[element].items():
            if raw_ts is not None:
                old_ts = values[ts].unstack(header_set_time_steps)
                new_ts = pd.DataFrame(
                    index=old_ts.index, columns=self.time_steps.time_steps_operation
                )
                new_ts = (
                    old_ts.loc[:, idx_old2new[new_ts.columns]]
                    .T.reset_index(drop=True)
                    .T
                )
                new_ts.columns.names = [header_set_time_steps]
                new_ts = new_ts.stack()
                # multiply with yearly variation
                new_ts = self.multiply_yearly_variation(element, ts, new_ts)
                # insert year specific TSA output
                new_ts = self.add_year_specific_ts(
                    element, ts, new_ts, header_set_time_steps
                )
                # overwrite time series
                values[ts] = new_ts

    def overwrite_ts_without_expanded_timeindex(self, element: ElementId):
        """Multiply the time series with the yearly variation if the element's
        time series are not aggregated.

        :param element: element of the optimization
        """
        header_set_time_steps = self.config.analysis.header_data_inputs.set_hours
        values = self.prepared.values[element]
        for ts, raw_ts in self.input_data.time_series[element].items():
            if raw_ts is not None:
                # multiply with yearly variation
                new_ts = self.multiply_yearly_variation(element, ts, values[ts])
                # insert year specific TSA output
                new_ts = self.add_year_specific_ts(
                    element, ts, new_ts, header_set_time_steps
                )
                # overwrite time series
                values[ts] = new_ts

    def multiply_yearly_variation(
        self, element: ElementId, ts_name, ts, year_specific=None
    ):
        """Multiplies time series with the yearly variation of the time series.

        The index of the variation is the same as the original time series,
        just time and year substituted.

        :param element: technology of the optimization
        :param ts_name: name of time series
        :param ts: time series
        :param year_specific: year of the time series, if it is the full-resolution
            time series of a single year
        :return: multipliedTimeSeries: ts multiplied with yearly variation
        """
        yearly_variation = self.input_data.yearly_variation[element].get(ts_name)
        if yearly_variation is not None:
            header_set_time_steps = self.config.analysis.header_data_inputs.set_hours
            header_set_years = self.config.analysis.header_data_inputs.set_years
            ts_df = ts.unstack(header_set_time_steps)
            yearly_variation = yearly_variation.unstack(header_set_years)
            # if only one unique value
            if len(np.unique(yearly_variation)) == 1:
                ts = ts_df.stack() * np.unique(yearly_variation)[0]
            elif year_specific is not None:
                # the time series is not aggregated yet and only covers this year
                ts = (
                    ts_df.multiply(yearly_variation[year_specific], axis=0)
                    .fillna(0)
                    .stack()
                )
            else:
                for year in self.model_schema.set_years:
                    if not all(yearly_variation[year] == 1):
                        base_time_steps = self.time_steps.decode_time_step(
                            year, "yearly"
                        )
                        element_time_steps = self.time_steps.encode_time_step(
                            base_time_steps, time_step_type="operation"
                        )
                        ts_df.loc[:, element_time_steps] = (
                            ts_df[element_time_steps]
                            .multiply(yearly_variation[year], axis=0)
                            .fillna(0)
                        )
                ts = ts_df.stack()
        # round down if lower than decimal points
        if self.config.solver.round_parameters:
            rounding_value = 10 ** (-self.config.solver.rounding_decimal_points_tsa)
            ts[ts.abs() < rounding_value] = 0
        return ts

    def add_year_specific_ts(
        self, element: ElementId, ts, new_ts, header_set_time_steps
    ):
        """This method adds a year specific time series for an element.

        :param element: element of the time series
        :param ts: time series to add
        :param new_ts: new time series to add year specific values to
        :param header_set_time_steps: name of set_hours
        """
        if self.conducted_tsa:
            for year in self.year_specific_tsa.keys():
                if (element.name, ts) in self.year_specific_tsa[year].keys():
                    base_time_steps = self.time_steps.decode_time_step(year, "yearly")
                    element_time_steps = self.time_steps.encode_time_step(
                        base_time_steps, time_step_type="operation"
                    )
                    year_ts = self.year_specific_tsa[year][element.name, ts]
                    # ToDO better assignment of values?
                    for column in year_ts.columns:
                        if isinstance(column, tuple):
                            new_ts.loc[*column, element_time_steps] = year_ts[
                                column
                            ].values
                        else:
                            new_ts.loc[column, element_time_steps] = year_ts[
                                column
                            ].values
        # insert year specific TS if not aggregated
        else:
            for year, year_specific in self.input_data.year_specific.items():
                if (element.name, ts) in year_specific:
                    base_time_steps = self.time_steps.decode_time_step(year, "yearly")
                    element_time_steps = self.time_steps.encode_time_step(
                        base_time_steps, time_step_type="operation"
                    )
                    year_ts = (
                        year_specific[(element.name, ts)]
                        .unstack(header_set_time_steps)
                        .T
                    )
                    # ToDO better assignment of values?
                    for column in year_ts.columns:
                        if isinstance(column, tuple):
                            new_ts.loc[*column, element_time_steps] = year_ts[
                                column
                            ].values
                        else:
                            new_ts.loc[column, element_time_steps] = year_ts[
                                column
                            ].values
        return new_ts

    def repeat_sequence_time_steps_for_all_years(self):
        """This method repeats the operational time series for all years."""
        logger.info("Repeat the time series sequences for all years")
        optimized_years = len(self.model_schema.set_years)
        # concatenate the order of time steps and link with investment and yearly
        # time steps
        old_sequence_time_steps = self.time_steps.sequence_time_steps_operation
        new_sequence_time_steps = np.hstack([old_sequence_time_steps] * optimized_years)
        # Run year specific TSA
        new_sequence_time_steps = self.run_tsa_for_year_specific_ts(
            new_sequence_time_steps
        )
        self.time_steps.sequence_time_steps_operation = new_sequence_time_steps
        # calculate the time steps in operation to link with investment and yearly
        # time steps
        self.link_time_steps()
        # set operation2year and year2operation time steps
        self.time_steps.set_time_steps_operation2year_both_dir()

    def calculate_time_steps_storage_level(self):
        """Calculates the number of time steps on the storage level,
        and the sequence in which the storage levels are connected.
        """
        sequence_time_steps = self.time_steps.sequence_time_steps_operation
        # if time series aggregation was conducted
        if self.conducted_tsa:
            # calculate connected storage levels, i.e., time steps that are constant for
            idx_last_connected_storage_level = np.append(
                np.flatnonzero(np.diff(sequence_time_steps)),
                len(sequence_time_steps) - 1,
            )
            time_steps_storage = []
            time_steps_storage_duration = {}
            time_steps_energy2power = {}
            sequence_time_steps_storage = np.zeros(np.size(sequence_time_steps)).astype(
                int
            )
            counter_time_step = 0
            for idx_time_step, idx_storage_level in enumerate(
                idx_last_connected_storage_level
            ):
                time_steps_storage.append(idx_time_step)
                time_steps_storage_duration[idx_time_step] = len(
                    range(counter_time_step, idx_storage_level + 1)
                )
                sequence_time_steps_storage[
                    counter_time_step : idx_storage_level + 1
                ] = idx_time_step
                time_steps_energy2power[idx_time_step] = sequence_time_steps[
                    idx_storage_level
                ]
                counter_time_step = idx_storage_level + 1
        else:
            time_steps_storage = self.time_steps.time_steps_operation
            time_steps_storage_duration = self.time_steps.time_steps_operation_duration
            sequence_time_steps_storage = sequence_time_steps
            time_steps_energy2power = {
                idx: idx for idx in self.time_steps.time_steps_operation
            }
        # overwrite in time steps object
        self.time_steps.time_steps_storage = time_steps_storage
        self.time_steps.time_steps_storage_duration = time_steps_storage_duration
        self.time_steps.sequence_time_steps_storage = sequence_time_steps_storage
        # set the storage2year
        self.time_steps.set_time_steps_storage2year_both_dir()
        # set the dict time_steps_energy2power
        self.time_steps.time_steps_energy2power = time_steps_energy2power
        # set the first and last time step of each year
        self.time_steps.set_time_steps_storage_startend(self.model_schema.config.system)

    def _convert_time_series_to_representative_hours(self) -> None:
        """Replace aggregated flat time indices with explicit year/hour levels."""
        mapping = self.time_steps.operation_step_to_pair
        assert mapping is not None
        input_time_name = self.config.analysis.header_data_inputs.set_hours
        for element in self.input_data.elements:
            time_series = self.input_data.time_series[element]
            for parameter_name, raw_data in time_series.items():
                if raw_data is None:
                    continue
                parameter = self.prepared.values[element][parameter_name]
                if not isinstance(parameter, pd.Series):
                    continue
                time_level = next(
                    (
                        name
                        for name in parameter.index.names
                        if name in {input_time_name, "set_hours"}
                    ),
                    None,
                )
                if time_level is None:
                    continue
                time_level = cast(str, time_level)
                index_frame = parameter.index.to_frame(index=False)
                time_position = list(parameter.index.names).index(time_level)
                pairs = index_frame[time_level].map(mapping)
                if pairs.isna().any():
                    missing = index_frame.loc[pairs.isna(), time_level].unique()
                    raise KeyError(
                        f"No year-aware representative-hour mapping for {missing}."
                    )
                index_frame.insert(
                    time_position,
                    "set_years",
                    [int(pair[0]) for pair in pairs],
                )
                index_frame.insert(
                    time_position + 1,
                    "set_representative_hours",
                    [int(pair[1]) for pair in pairs],
                )
                index_frame = index_frame.drop(columns=time_level)
                parameter.index = pd.MultiIndex.from_frame(index_frame)

    def unique_time_steps_multiple_indices(self, list_sequence_time_steps):
        """Returns the unique time steps of multiple time grids.

        Args:
            list_sequence_time_steps: list of operational and investment time steps

        Returns:
            tuple: (set_hours, time_steps_duration, sequence_time_steps)
                time steps, duration and sequence
        """
        sequence_time_steps = np.zeros(
            np.size(list_sequence_time_steps, axis=1)
        ).astype(int)
        combined_sequence_time_steps = np.vstack(list_sequence_time_steps)
        unique_combined_time_steps, unique_indices, count_combined_time_steps = (
            np.unique(
                combined_sequence_time_steps,
                axis=1,
                return_counts=True,
                return_index=True,
            )
        )
        # if unique yearly time steps (row 1) are the same as original, or if
        # the operational time series (row 0) only has one unique time step
        if (
            len(np.unique(combined_sequence_time_steps[1, :]))
            == len(combined_sequence_time_steps[1, :])
            or len(np.unique(combined_sequence_time_steps[0, :])) == 1
        ):
            return None
        set_hours = []
        time_steps_duration = {}
        for idx_unique_time_steps, count_unique_time_steps in enumerate(
            count_combined_time_steps
        ):
            set_hours.append(idx_unique_time_steps)
            time_steps_duration[idx_unique_time_steps] = count_unique_time_steps
            unique_time_step = unique_combined_time_steps[:, idx_unique_time_steps]
            idx_input = np.argwhere(
                np.all(combined_sequence_time_steps.T == unique_time_step, axis=1)
            )
            # fill new order time steps
            sequence_time_steps[idx_input] = idx_unique_time_steps
        return (set_hours, time_steps_duration, sequence_time_steps)

    def single_ts_tsa(self):
        """Manually aggregates the constant time series to single ts."""
        if self.number_typical_periods > 1:
            logger.warning(
                "You are trying to aggregate constant time series to more than "
                "one representative time step. This setting is overwritten to "
                "one representative time step."
            )
            self.number_typical_periods = 1
        unaggregated_time_steps = self.config.system.unaggregated_time_steps_per_year
        set_hours = [0]
        time_steps_duration = {0: unaggregated_time_steps}
        sequence_time_steps = np.hstack(set_hours * unaggregated_time_steps)
        self.set_time_attributes(time_steps_duration, sequence_time_steps)
        # create empty typical_period df
        self.typical_periods = pd.DataFrame(index=set_hours)
        # set aggregated time series
        self.set_aggregated_ts_all_elements()
        self.conducted_tsa = True

    def set_time_attributes(self, time_steps_duration, sequence_time_steps):
        """This method sets the operational time attributes of an element.

        :param time_steps_duration: time_steps_duration of operation
        :param sequence_time_steps: sequence of operation
        """
        self.set_hours = list(time_steps_duration.keys())
        # ensure that time step durations are integers
        for key in time_steps_duration.keys():
            time_steps_duration[key] = int(time_steps_duration[key])
        self.time_steps_duration = time_steps_duration
        self.sequence_time_steps = sequence_time_steps
