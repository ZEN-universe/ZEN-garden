from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from zen_garden.postprocess.results.results import CostEmissionMode, Results

import math
import os
import pickle
from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence
from pathlib import Path
from typing import Any, Literal, Optional, cast

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix, identity
from scipy.sparse.linalg import splu

REQUIRED_COMPONENTS: dict[Literal["parameter", "variable"], list[str]] = {
    "parameter": ["demand", "carbon_intensity_technology"],
    "variable": [
        "cost_capex_yearly",
        "cost_opex_yearly",
        "flow_conversion_input",
        "flow_conversion_output",
        "shed_demand",
        "flow_import",
        "flow_export",
        "cost_carrier",
        "cost_shed_demand",
        "carbon_emissions_technology",
        "carbon_emissions_carrier",
    ],
}
REQUIRED_TRANSPORT_COMPONENTS = ["flow_transport", "flow_transport_loss"]
REQUIRED_STORAGE_COMPONENTS = ["flow_storage_charge", "flow_storage_discharge"]


class _SparseFrameBuilder:
    """Collects the nonzero entries of a frame with a multi-level row index as
    integer label codes, and builds the frame once with a sorted row index.

    This avoids building, stacking, sorting and aligning large intermediate
    pandas objects for every column (year) of the frame.
    """

    def __init__(self, levels: list[str], columns: Sequence[Hashable]):
        """
        Args:
            levels: The row index levels of the frame.
            columns: The columns of the frame.
        """
        self.levels = levels
        self.columns = columns
        self._label_codes: dict[str, dict[Hashable, int]] = defaultdict(dict)
        self._codes: dict[str, list[np.ndarray]] = {level: [] for level in levels}
        self._col_pos: list[np.ndarray] = []
        self._values: list[np.ndarray] = []

    def encode(self, level: str, labels: Iterable[Hashable]) -> np.ndarray:
        """Returns the integer codes of `labels` in `level`, registering new ones.

        Args:
            level: The index level of the labels.
            labels: The labels to encode.

        Returns:
            An integer array of the codes of the labels.
        """
        codes = self._label_codes[level]
        return np.array(
            [codes.setdefault(label, len(codes)) for label in labels], dtype=np.int64
        )

    def add(self, codes: dict[str, np.ndarray], col_pos: int, values: np.ndarray):
        """Adds entries to one column; each row must occur at most once per column.

        Args:
            codes: The codes (from `encode`) of the entries in each level.
            col_pos: The position of the column of the entries.
            values: The values of the entries.
        """
        for level in self.levels:
            self._codes[level].append(codes[level])
        self._col_pos.append(np.full(len(values), col_pos, dtype=np.int64))
        self._values.append(values)

    def build(self, names: list[str]) -> pd.DataFrame:
        """Builds the frame; missing and NaN entries are zero.

        Args:
            names: The names of the row index levels.

        Returns:
            The frame, with the row index sorted by its labels.
        """
        sorted_levels, codes = [], []
        for level in self.levels:
            labels: list[Any] = list(self._label_codes[level])
            order = sorted(range(len(labels)), key=lambda i: labels[i])
            remap = np.empty(len(labels), dtype=np.int64)
            remap[order] = np.arange(len(labels))
            sorted_levels.append([labels[i] for i in order])
            level_codes = self._codes[level]
            codes.append(
                remap[np.concatenate(level_codes)]
                if level_codes
                else np.empty(0, dtype=np.int64)
            )
        # rows are unique combinations of codes; since the levels are sorted,
        # sorting the codes lexicographically sorts the rows by their labels
        dims = [max(len(level), 1) for level in sorted_levels]
        if math.prod(dims) < 2**62:
            # hash-based factorization only sorts the unique keys, which is much
            # faster than np.unique when rows occur in many columns
            inverse, unique_keys = pd.factorize(
                np.ravel_multi_index(codes, dims), sort=True
            )
            row_codes = list(np.unravel_index(unique_keys, dims))
        else:
            unique_rows, inverse = np.unique(
                np.stack(codes, axis=1), axis=0, return_inverse=True
            )
            row_codes = list(unique_rows.T)
        data = np.zeros((len(row_codes[0]), len(self.columns)))
        if self._values:
            data[inverse.ravel(), np.concatenate(self._col_pos)] = np.concatenate(
                self._values
            )
        data[np.isnan(data)] = 0.0
        index = pd.MultiIndex(
            levels=sorted_levels,
            codes=cast("list[Sequence[int]]", row_codes),
            names=names,
        ).remove_unused_levels()
        return pd.DataFrame(data, index=index, columns=pd.Index(list(self.columns)))


class CostEmissionCalculation:
    def __init__(self, r: Results):
        self.r = r
        self.path = Path(r.path)
        self._leontief_cache: dict[str, dict[str, Any]] = {"cost": {}, "emissions": {}}
        self._leontief_inputs_cache: dict[str, tuple[Any, ...]] = {}
        conversion_technologies = self.r.get_system().set_conversion_technologies
        transport_technologies = self.r.get_system().set_transport_technologies
        storage_technologies = self.r.get_system().set_storage_technologies
        self.conversion_technologies = sorted(list(set(conversion_technologies)))
        self.transport_technologies = sorted(list(set(transport_technologies)))
        self.storage_technologies = sorted(list(set(storage_technologies)))

    def _get_leontief_raw_totals(self, scenario_name: str) -> dict[str, pd.DataFrame]:
        """fetch all raw totals needed to build the Leontief cost system.

        Args:
            scenario_name: The name of the scenario

        Returns:
            A dictionary containing the raw totals needed to
            build the Leontief cost system.

        """
        for component_type in REQUIRED_COMPONENTS:
            all_components = self.r.get_component_names(component_type=component_type)
            for required_component in REQUIRED_COMPONENTS[component_type]:
                if required_component not in all_components:
                    raise ValueError(
                        f"Required component '{required_component}' "
                        f"not found in scenario '{scenario_name}'."
                        " This component is required for cost/emission calculations."
                    )

        capex = (
            self.r.get_total("cost_capex_yearly", scenario_name=scenario_name)
            .groupby(["technology", "location"])
            .sum()
        )
        opex = (
            self.r.get_total("cost_opex_yearly", scenario_name=scenario_name)
            .groupby(["technology", "location"])
            .sum()
        )
        flow_in_conversion = (
            self.r.get_total("flow_conversion_input", scenario_name=scenario_name)
            .groupby(["technology", "carrier", "node"])
            .sum()
        )
        flow_out_conversion = (
            self.r.get_total("flow_conversion_output", scenario_name=scenario_name)
            .groupby(["technology", "carrier", "node"])
            .sum()
        )
        demand = (
            self.r.get_total("demand", scenario_name=scenario_name)
            .groupby(["carrier", "node"])
            .sum()
        )
        shed_demand = (
            self.r.get_total("shed_demand", scenario_name=scenario_name)
            .groupby(["carrier", "node"])
            .sum()
        )
        flow_import = (
            self.r.get_total("flow_import", scenario_name=scenario_name)
            .groupby(["carrier", "node"])
            .sum()
        )
        flow_export = (
            self.r.get_total("flow_export", scenario_name=scenario_name)
            .groupby(["carrier", "node"])
            .sum()
        )
        cost_carrier = (
            self.r.get_total("cost_carrier", scenario_name=scenario_name)
            .groupby(["carrier", "node"])
            .sum()
        )
        cost_shed_demand = (
            self.r.get_total("cost_shed_demand", scenario_name=scenario_name)
            .groupby(["carrier", "node"])
            .sum()
        )
        carbon_emissions_technology = (
            self.r.get_total("carbon_emissions_technology", scenario_name=scenario_name)
            .groupby(["technology", "location"])
            .sum()
        )
        carbon_intensity_technology = (
            self.r.get_total("carbon_intensity_technology", scenario_name=scenario_name)
            .groupby(["technology", "location"])
            .sum()
        )
        carbon_emissions_carrier = (
            self.r.get_total("carbon_emissions_carrier", scenario_name=scenario_name)
            .groupby(["carrier", "node"])
            .sum()
        )
        if self.transport_technologies:
            for component in REQUIRED_TRANSPORT_COMPONENTS:
                if component not in self.r.get_component_names(
                    component_type="variable"
                ):
                    raise ValueError(
                        f"Required transport variable '{component}' "
                        f"not found in scenario '{scenario_name}'."
                        " This component is required for cost/emission calculations."
                    )
            flow_transport = (
                self.r.get_total("flow_transport", scenario_name=scenario_name)
                .groupby(["technology", "edge"])
                .sum()
            )
            flow_transport_loss = (
                self.r.get_total("flow_transport_loss", scenario_name=scenario_name)
                .groupby(["technology", "edge"])
                .sum()
            )
        else:
            empty_index = pd.MultiIndex.from_arrays(
                [[], []], names=["technology", "edge"]
            )
            flow_transport = pd.DataFrame(
                index=empty_index, columns=self.r.get_years(scenario_name=scenario_name)
            )
            flow_transport_loss = pd.DataFrame(
                index=empty_index, columns=self.r.get_years(scenario_name=scenario_name)
            )
        if self.storage_technologies:
            for component in REQUIRED_STORAGE_COMPONENTS:
                if component not in self.r.get_component_names(
                    component_type="variable"
                ):
                    raise ValueError(
                        f"Required storage variable '{component}' "
                        f"not found in scenario '{scenario_name}'."
                        " This component is required for cost/emission calculations."
                    )
            flow_storage_charge = (
                self.r.get_total("flow_storage_charge", scenario_name=scenario_name)
                .groupby(["technology", "node"])
                .sum()
            )
            flow_storage_discharge = (
                self.r.get_total("flow_storage_discharge", scenario_name=scenario_name)
                .groupby(["technology", "node"])
                .sum()
            )
        else:
            empty_index = pd.MultiIndex.from_arrays(
                [[], []], names=["technology", "node"]
            )
            flow_storage_charge = pd.DataFrame(
                index=empty_index, columns=self.r.get_years(scenario_name=scenario_name)
            )
            flow_storage_discharge = pd.DataFrame(
                index=empty_index, columns=self.r.get_years(scenario_name=scenario_name)
            )
        # ``get_total`` is typed ``DataFrame | Series``; with no ``year`` argument
        # every total here is an all-years DataFrame.
        return cast(
            "dict[str, pd.DataFrame]",
            {
                "capex": capex,
                "opex": opex,
                "flow_in_conversion": flow_in_conversion,
                "flow_out_conversion": flow_out_conversion,
                "demand": demand,
                "shed_demand": shed_demand,
                "flow_import": flow_import,
                "flow_export": flow_export,
                "cost_carrier": cost_carrier,
                "cost_shed_demand": cost_shed_demand,
                "carbon_emissions_technology": carbon_emissions_technology,
                "carbon_intensity_technology": carbon_intensity_technology,
                "carbon_emissions_carrier": carbon_emissions_carrier,
                "flow_transport": flow_transport,
                "flow_transport_loss": flow_transport_loss,
                "flow_storage_charge": flow_storage_charge,
                "flow_storage_discharge": flow_storage_discharge,
            },
        )

    def _build_leontief_X(
        self,
        raw: dict[str, pd.DataFrame],
        sector_index: pd.MultiIndex,
        nodes_on_edges: pd.DataFrame,
        ref_carrier: pd.Series,
        sink_throughput: pd.DataFrame,
        rtol: float = 1e-4,
        atol: float = 1e-3,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """total gross throughput per (carrier, node) sector, per year, from the
        use side (served demand + local intermediate use + gross transport-out +
        storage charge + export).

        Args:
            raw: A dictionary containing the raw totals needed to
                build the Leontief cost system.
            sector_index: A MultiIndex of (carrier, node) representing
                all sectors with recorded flows.
            nodes_on_edges: A list of nodes on edges.
            ref_carrier: A Series mapping each technology to its reference carrier.
            sink_throughput: The throughput of the virtual sink sectors (see
                `_get_leontief_sink_throughput`). Their throughput is entirely
                final demand.
            rtol: Relative tolerance for self-test.
            atol: Absolute tolerance for self-test.

        Returns:
            A tuple of two DataFrames:
                - X_use: A DataFrame with a MultiIndex of (carrier, node) representing
                    the total gross throughput per sector from the use side.
                - demand_served: A DataFrame with a MultiIndex of (carrier, node)
                    representing the total demand served per sector.
        """
        idx = sector_index
        demand_served = (
            (
                raw["demand"]
                - raw["shed_demand"].reindex(raw["demand"].index)
                + raw["flow_export"].reindex(raw["demand"].index)
            )
            .fillna(0)
            .reindex(idx)
            .fillna(0)
        )
        # the flow consumed by a technology without outputs leaves the system, so
        # it is the final demand of the technology's virtual sink sector
        sink_served = sink_throughput.reindex(idx).fillna(0)
        demand_served = demand_served + sink_served
        flow_in_conversion_local = (
            raw["flow_in_conversion"]
            .groupby(level=["carrier", "node"])
            .sum()
            .reindex(idx)
            .fillna(0)
        )
        flow_out_conversion_local = (
            raw["flow_out_conversion"]
            .groupby(level=["carrier", "node"])
            .sum()
            .reindex(idx)
            .fillna(0)
        )
        # export = raw["flow_export"].reindex(idx).fillna(0)
        imp = raw["flow_import"].reindex(idx).fillna(0)
        storage_charge = (
            self._leontief_storage_by_carrier_node(
                raw["flow_storage_charge"], ref_carrier
            )
            .reindex(idx)
            .fillna(0)
        )
        storage_discharge = (
            self._leontief_storage_by_carrier_node(
                raw["flow_storage_discharge"], ref_carrier
            )
            .reindex(idx)
            .fillna(0)
        )
        transport_out_gross, transport_in_net = (
            self._leontief_transport_by_carrier_node(
                raw["flow_transport"],
                raw["flow_transport_loss"],
                nodes_on_edges,
                ref_carrier,
            )
        )
        transport_out_gross = transport_out_gross.reindex(idx).fillna(0)
        transport_in_net = transport_in_net.reindex(idx).fillna(0)

        X_use = (
            demand_served
            + flow_in_conversion_local
            + transport_out_gross
            + storage_charge
        )
        X_supply = (
            flow_out_conversion_local + transport_in_net + imp + storage_discharge
        )
        # sink sectors are not supplied through the balance of a carrier, their
        # throughput is by definition the consumed flow
        X_supply = X_supply + sink_served

        emissions_tech_pos = (
            raw["carbon_emissions_technology"]
            .clip(lower=0)
            .sum()
            .to_frame(name="emissions")
            .T
        )
        emissions_carrier_pos = (
            raw["carbon_emissions_carrier"]
            .clip(lower=0)
            .sum()
            .to_frame(name="emissions")
            .T
        )

        emissions_tech_pos.index = pd.MultiIndex.from_tuples(
            [("emissions", "global")], names=["carrier", "node"]
        )
        emissions_carrier_pos.index = pd.MultiIndex.from_tuples(
            [("emissions", "global")], names=["carrier", "node"]
        )
        emissions_pos = emissions_tech_pos.add(emissions_carrier_pos, fill_value=0)
        emissions_indexer = (("emissions", "global"), slice(None))
        emissions_row = emissions_pos.loc[emissions_indexer]
        X_use.loc[emissions_indexer] = emissions_row
        X_supply.loc[emissions_indexer] = emissions_row

        abs_diff = (X_use - X_supply).abs()
        tolerance = atol + rtol * X_use.abs()
        bad = abs_diff[(abs_diff > tolerance).any(axis=1)]
        if len(bad) > 0:
            print(
                f"WARNING: Leontief X use-side/supply-side self-test mismatch for "
                f"{len(bad)} sector(s) (max abs diff {abs_diff.to_numpy().max():.3g}, "
                f"tol=atol+rtol*|X|). This indicates a bug in this aggregation, since "
                f"the nodal energy balance constraint guarantees these match. First "
                f"offenders: {list(bad.index[:10])}"
            )
        return X_use.astype(float), demand_served.astype(float)

    def _get_leontief_inputs(self, scenario_name: str) -> tuple[Any, ...]:
        """loads the raw totals and derived quantities that the cost and the
        emissions Leontief systems share, caching them per scenario so that
        building both systems reads the results only once.

        Args:
            scenario_name: The name of the scenario

        Returns:
            A tuple of (raw totals, reference carriers, nodes on edges, sector
            index, gross throughput X, served demand, input carriers, output
            carriers).
        """
        if scenario_name in self._leontief_inputs_cache:
            return self._leontief_inputs_cache[scenario_name]
        ref_carrier = cast(
            pd.Series,
            self.r.get_unprocessed_result(
                "set_reference_carriers", scenario_name=scenario_name
            ).squeeze(),
        )
        nodes_on_edges = self.r.get_unprocessed_result(
            "set_nodes_on_edges", scenario_name=scenario_name
        ).str.split(",", expand=True)
        raw = self._get_leontief_raw_totals(scenario_name)
        input_carriers = self.r.get_unprocessed_result(
            "set_input_carriers", scenario_name=scenario_name
        )
        output_carriers = self.r.get_unprocessed_result(
            "set_output_carriers", scenario_name=scenario_name
        )
        sink_throughput = self._get_leontief_sink_throughput(
            raw, ref_carrier, output_carriers
        )
        sector_index = self._build_leontief_sector_index(raw, sink_throughput)
        X, demand_served = self._build_leontief_X(
            raw, sector_index, nodes_on_edges, ref_carrier, sink_throughput
        )
        inputs = (
            raw,
            ref_carrier,
            nodes_on_edges,
            sector_index,
            X,
            demand_served,
            input_carriers,
            output_carriers,
        )
        self._leontief_inputs_cache[scenario_name] = inputs
        return inputs

    def _get_or_build_leontief_systems(
        self, scenario_name: str, overwrite: bool = False, is_cost: bool = True
    ) -> dict[int, dict[str, Any]]:
        """builds or loads the Leontief system for every year of a scenario.

        Args:
            scenario_name: The name of the scenario
            overwrite: If True, the Leontief system will be rebuilt even if
                it exists in the cache.
            is_cost: If True, the cost Leontief system will be built.
                If False, the emissions Leontief system will be built.

        Returns:
            A dictionary mapping each year to its corresponding Leontief system.
        """
        cache_key = scenario_name
        if is_cost:
            str_type = "cost"
            if cache_key in self._leontief_cache["cost"]:
                return self._leontief_cache["cost"][cache_key]
        else:
            str_type = "emissions"
            if cache_key in self._leontief_cache["emissions"]:
                return self._leontief_cache["emissions"][cache_key]

        cache_file = None
        if self.path is not None:
            cache_file = (
                self.path
                / f"{self.r.name}_{scenario_name}_{str_type}_leontief_system.pickle"
            )
        if cache_file is not None and os.path.exists(cache_file) and not overwrite:
            with open(cache_file, "rb") as f:
                cached_state = pickle.load(f)
            cached_systems: dict[int, dict[str, Any]] = {}
            for step, state in cached_state.items():
                lu = splu(identity(state["A"].shape[0], format="csc") - state["A"])
                cached_systems[step] = {**state, "lu": lu}
            if is_cost:
                self._leontief_cache["cost"][cache_key] = cached_systems
            else:
                self._leontief_cache["emissions"][cache_key] = cached_systems
            return cached_systems

        (
            raw,
            ref_carrier,
            nodes_on_edges,
            sector_index,
            X,
            demand_served,
            input_carriers,
            output_carriers,
        ) = self._get_leontief_inputs(scenario_name)
        set_nodes = self.r.get_system(scenario_name=scenario_name).set_nodes
        # the scalar lookups when assembling A are done on plain dicts, since
        # pandas MultiIndex ``.loc`` lookups are orders of magnitude slower
        year_lookup_names = [
            "capex",
            "opex",
            "carbon_emissions_technology",
            "carbon_emissions_carrier",
            "flow_in_conversion",
            "flow_storage_charge",
            "flow_transport",
            "cost_carrier",
            "cost_shed_demand",
        ]
        raw_keys = {name: raw[name].index.tolist() for name in year_lookup_names}
        edge_nodes = dict(
            zip(
                nodes_on_edges.index,
                zip(
                    nodes_on_edges[0].tolist(), nodes_on_edges[1].tolist(), strict=True
                ),
                strict=True,
            )
        )
        systems: dict[int, dict[str, Any]] = {}
        picklable_state: dict[int, dict[str, Any]] = {}
        for year in self.r.get_years(scenario_name=scenario_name):
            raw_year = {
                name: dict(zip(keys, raw[name][year].tolist(), strict=True))
                for name, keys in raw_keys.items()
            }
            sys_step = self._build_leontief_year_system(
                year,
                raw,
                raw_year,
                ref_carrier,
                input_carriers,
                output_carriers,
                set_nodes,
                edge_nodes,
                sector_index,
                X[year],
                demand_served[year],
                is_cost=is_cost,
            )
            systems[year] = sys_step
            picklable_state[year] = {k: v for k, v in sys_step.items() if k != "lu"}

        if cache_file is not None:
            with open(cache_file, "wb") as f:
                pickle.dump(picklable_state, f)
        if is_cost:
            self._leontief_cache["cost"][cache_key] = systems
        else:
            self._leontief_cache["emissions"][cache_key] = systems
        return systems

    def _leontief_solve_targets(
        self, sys_step: dict, target_sectors: list, is_cost: bool = True
    ) -> np.ndarray:
        """solves (I-A) x = e_j for each requested target sector j (batched into a
        single sparse solve), returning the component-by-target contribution matrix
        (rows=(component,cost_type), columns=target_sectors) as a dense numpy array.

        Args:
            sys_step: The Leontief system for a specific year.
            target_sectors: A list of target sectors to solve for.
            is_cost: If True, the cost Leontief system will be used ('v_matrix');
                otherwise, the emissions system will be used ('e_matrix').

        Returns:
            A dense numpy array representing the component-by-target contribution
            matrix, where rows correspond to (component, cost_type) and columns
            correspond to target_sectors.

        """
        if is_cost:
            value_key = "v_matrix"
        else:
            value_key = "e_matrix"
        S = len(sys_step["pos_to_sector"])
        positions = [sys_step["sector_to_pos"][s] for s in target_sectors]
        E = np.zeros((S, len(positions)))
        for col, pos in enumerate(positions):
            E[pos, col] = 1.0
        Xsol = sys_step["lu"].solve(E)
        return sys_step[value_key].dot(Xsol)

    @staticmethod
    def _leontief_add_year_entries(
        builder: _SparseFrameBuilder,
        year_pos: int,
        values: np.ndarray,
        comp_keys: list[tuple[str, str, str]],
        target_sectors: list[tuple[str, str]],
        spatially_resolved: bool,
    ) -> None:
        """Adds the nonzero entries of one year's (component, target) value array
        to `builder`, whose index levels are (carrier, node, component, value type,
        origin node) if `spatially_resolved` and else (carrier, component, value
        type), i.e., summed over target nodes and origin nodes.

        Args:
            builder: The frame builder collecting the entries of all years.
            year_pos: The column position of the year in the output frame.
            values: A (component, target) array of contributions from components to
                target sectors.
            comp_keys: The (component, value type, origin node) of each row of
                `values`.
            target_sectors: The (carrier, node) of each column of `values`.
            spatially_resolved: Whether the entries are spatially resolved or
                aggregated over nodes.
        """
        if not comp_keys or not target_sectors:
            return
        components = builder.encode("component", (k[0] for k in comp_keys))
        value_types = builder.encode("value_type", (k[1] for k in comp_keys))
        origin_nodes = builder.encode("origin_node", (k[2] for k in comp_keys))
        carriers = builder.encode("carrier", (s[0] for s in target_sectors))
        nodes = builder.encode("node", (s[1] for s in target_sectors))
        if spatially_resolved:
            rows, cols = np.nonzero(values)
            builder.add(
                {
                    "carrier": carriers[cols],
                    "node": nodes[cols],
                    "component": components[rows],
                    "value_type": value_types[rows],
                    "origin_node": origin_nodes[rows],
                },
                year_pos,
                values[rows, cols],
            )
            return
        # sum over target nodes (columns of the same carrier) and over origin
        # nodes (rows of the same component and value type); NaN counts as zero
        # like in a pandas groupby sum
        values = np.where(np.isnan(values), 0.0, values)
        row_groups, row_inverse = np.unique(
            np.stack([components, value_types], axis=1), axis=0, return_inverse=True
        )
        col_groups, col_inverse = np.unique(carriers, return_inverse=True)
        row_inverse, col_inverse = row_inverse.ravel(), col_inverse.ravel()
        n_rows, n_cols = len(row_inverse), len(col_inverse)
        row_agg = csr_matrix(
            (np.ones(n_rows), (row_inverse, np.arange(n_rows))),
            shape=(len(row_groups), n_rows),
        )
        col_agg = csr_matrix(
            (np.ones(n_cols), (np.arange(n_cols), col_inverse)),
            shape=(n_cols, len(col_groups)),
        )
        aggregated = np.asarray(col_agg.T @ (row_agg @ values).T).T
        rows, cols = np.nonzero(aggregated)
        builder.add(
            {
                "carrier": col_groups[cols],
                "component": row_groups[rows, 0],
                "value_type": row_groups[rows, 1],
            },
            year_pos,
            aggregated[rows, cols],
        )

    def _build_leontief_year_system(
        self,
        step: int,
        raw: dict[str, pd.DataFrame],
        raw_year: dict[str, dict[tuple, float]],
        ref_carrier: pd.Series,
        input_carriers: pd.Series,
        output_carriers: pd.Series,
        set_nodes: list[str],
        edge_nodes: dict[str, tuple[str, str]],
        sector_index: pd.MultiIndex,
        X_year: pd.Series,
        demand_served_year: pd.Series,
        is_cost: bool,
        eps: float = 1e-6,
    ) -> dict[str, Any]:
        """builds the sparse technical-coefficient matrix A, the component-by-sector
        direct-value matrix, and the LU factorization of (I - A), for a single
        optimization year (a single column `step` of the totals in `raw`). Shared
        by the cost and embodied-emissions Leontief systems, which use identical
        physical-flow technical coefficients but attach different direct values
        (capex/opex/fuel/shed_demand cost vs. process/storage/transport/fuel
        emissions) to them; `is_cost` selects which.

        Args:
            step: The optimization year for which the Leontief system is being built.
            raw: A dictionary containing the raw totals needed to
                build the Leontief system.
            raw_year: The column `step` of each raw total in `raw`, as a dict
                mapping each index entry to its value (fast scalar lookups).
            ref_carrier: A Series mapping each technology to its reference carrier.
            input_carriers: A list of input carriers for conversion technologies.
            output_carriers: A list of output carriers for conversion technologies.
            set_nodes: A list of nodes in the system.
            edge_nodes: A dict mapping each edge to its (from, to) nodes.
            sector_index: A MultiIndex of (carrier, node) representing
                all sectors with recorded flows.
            X_year: A Series representing the total gross throughput per sector
                from the use side for the given year.
            demand_served_year: A Series representing the total demand served per sector
                for the given year.
            is_cost: If True, builds the cost system ("V_comp"/"v_matrix"). If
                False, builds the emissions system ("E_comp"/"e_matrix").
            eps: A small threshold value to determine active sectors.

        Returns:
            A dictionary containing (among others) the following keys:
                - "A": The sparse technical-coefficient matrix A.
                - "v_matrix"/"e_matrix": The component-by-sector direct-value matrix.
                - "lu": The LU factorization of (I - A).
        """
        x_year = dict(zip(X_year.index, X_year.tolist(), strict=True))
        active_sectors = [s for s in sector_index if x_year[s] > eps]
        sector_to_pos = {s: i for i, s in enumerate(active_sectors)}
        S = len(active_sectors)
        X_active = X_year.loc[active_sectors]
        # every active sector has X > eps > 0, so dividing by it is safe
        x_active = {s: x_year[s] for s in active_sectors}
        capex = raw_year["capex"]
        opex = raw_year["opex"]
        emissions_technology = raw_year["carbon_emissions_technology"]
        emissions_carrier = raw_year["carbon_emissions_carrier"]
        flow_in_conversion = raw_year["flow_in_conversion"]
        flow_storage_charge = raw_year["flow_storage_charge"]
        flow_transport = raw_year["flow_transport"]
        cost_carrier = raw_year["cost_carrier"]
        cost_shed_demand = raw_year["cost_shed_demand"]

        A_rows, A_cols, A_vals = [], [], []
        M_rows, M_cols, M_vals = [], [], []
        comp_to_pos: dict[tuple[Any, ...], int] = {}
        tech_flow_in_conversion = {}

        def add_direct(component, value_type, sector, value):
            if value == 0 or sector not in sector_to_pos:
                return
            key = (component, value_type, sector[1])
            pos = comp_to_pos.setdefault(key, len(comp_to_pos))
            M_rows.append(pos)
            M_cols.append(sector_to_pos[sector])
            M_vals.append(value)

        def add_a(sector_in, sector_out, value):
            if (
                value == 0
                or sector_in not in sector_to_pos
                or sector_out not in sector_to_pos
            ):
                return
            A_rows.append(sector_to_pos[sector_in])
            A_cols.append(sector_to_pos[sector_out])
            A_vals.append(value)

        # --- conversion technologies (node-local only) ---
        for tech in self.conversion_technologies:
            if tech not in ref_carrier.index:
                continue
            out_carriers = self._get_carriers_of_tech(output_carriers, tech)
            c_ref = cast(str, ref_carrier.loc[tech])
            sector_out_preset: tuple[str, str] | None = None
            sink_carrier: str | None = None
            c_out: str = ""
            if len(out_carriers) == 1:
                c_out = out_carriers[0]
            elif c_ref in out_carriers:
                c_out = c_ref
            elif len(out_carriers) == 0:
                if self._is_carbon_sink(raw, tech):
                    sector_out_preset = ("emissions", "global")
                else:
                    # no output at all: the consumed flow is final demand of the
                    # technology's virtual sink sector
                    sink_carrier = self._sink_carrier_name(tech)
            else:
                kind = "cost" if is_cost else "emissions"
                raise NotImplementedError(
                    f"Leontief {kind} calculation not implemented for technology "
                    f"{tech} with multiple output carriers {out_carriers} that does "
                    f"not include its reference carrier {c_ref}. The allocation of "
                    f"its inputs and costs to the output carriers is ambiguous."
                )
            in_cs = self._get_carriers_of_tech(input_carriers, tech)
            for node in set_nodes:
                key = (tech, node)
                if key not in capex:
                    continue
                if sink_carrier is not None:
                    sector_out = (sink_carrier, node)
                elif sector_out_preset is None:
                    sector_out = (c_out, node)
                else:
                    sector_out = sector_out_preset
                if sector_out not in sector_to_pos:
                    continue
                if is_cost:
                    add_direct(tech, "capex", sector_out, capex[key])
                    add_direct(tech, "opex", sector_out, opex[key])
                elif key in emissions_technology:
                    add_direct(tech, "process", sector_out, emissions_technology[key])
                x_out = x_active[sector_out]
                for c_in in in_cs:
                    fi_key = (tech, c_in, node)
                    if fi_key not in flow_in_conversion:
                        continue
                    flow_val = flow_in_conversion[fi_key]
                    if flow_val == 0:
                        continue
                    tech_flow_in_conversion[(tech, c_in, node)] = flow_val
                    sector_in = (c_in, node)

                    if sector_in not in sector_to_pos or x_out <= eps:
                        continue
                    add_a(sector_in, sector_out, flow_val / x_out)
                # emissions (priced pass-through edge, shared by both systems)
                if key in emissions_technology:
                    tech_emissions = emissions_technology[key]
                    if tech_emissions < 0:
                        continue
                    add_a(("emissions", "global"), sector_out, tech_emissions / x_out)
        # --- storage technologies: direct capex/opex (cost) or process emissions
        # --- (emissions); add A entries for charge flow, which is the only flow
        # --- that creates a cross-node dependency ---
        for tech in self.storage_technologies:
            if tech not in ref_carrier.index:
                continue
            c_ref = ref_carrier.loc[tech]
            for node in set_nodes:
                key = (tech, node)
                sector = (c_ref, node)
                if key in flow_storage_charge and sector in sector_to_pos:
                    add_a(sector, sector, flow_storage_charge[key] / x_active[sector])
                if is_cost:
                    if key not in capex or sector not in sector_to_pos:
                        continue
                    add_direct(tech, "capex", sector, capex[key])
                    add_direct(tech, "opex", sector, opex[key])
                else:
                    if key not in emissions_technology or sector not in sector_to_pos:
                        continue
                    add_direct(tech, "storage", sector, emissions_technology[key])

        # --- transport technologies: capex/opex (cost) or process emissions
        # --- (emissions) split 50/50 across endpoints; gross flow creates the
        # --- cross-node A entry that resolves cycles. ---
        required_values = capex if is_cost else emissions_technology
        for tech in self.transport_technologies:
            if tech not in ref_carrier.index:
                continue
            c_ref = ref_carrier.loc[tech]
            for edge, (n_from, n_to) in edge_nodes.items():
                key = (tech, edge)
                if key not in required_values:
                    continue
                sector_from, sector_to = (c_ref, n_from), (c_ref, n_to)
                if is_cost:
                    capex_val, opex_val = capex[key], opex[key]
                    add_direct(tech, "capex", sector_from, capex_val / 2)
                    add_direct(tech, "opex", sector_from, opex_val / 2)
                    add_direct(tech, "capex", sector_to, capex_val / 2)
                    add_direct(tech, "opex", sector_to, opex_val / 2)
                else:
                    emission_val = emissions_technology[key]
                    add_direct(tech, "transport", sector_from, emission_val / 2)
                    add_direct(tech, "transport", sector_to, emission_val / 2)
                if key not in flow_transport or sector_to not in sector_to_pos:
                    continue
                flow_val = flow_transport[key]
                x_to = x_active[sector_to]
                if flow_val == 0 or x_to <= eps:
                    continue
                add_a(sector_from, sector_to, flow_val / x_to)

        # --- carrier import/export cost (or fuel emissions) and (cost-only,
        # --- optionally) shed demand penalty; emissions price pass-through A
        # --- edge is shared by both systems ---
        for sector in active_sectors:
            c = sector[0]
            if is_cost:
                if sector in cost_carrier:
                    add_direct(c, "fuel", sector, cost_carrier[sector])
                if sector in cost_shed_demand:
                    add_direct(c, "shed_demand", sector, cost_shed_demand[sector])
            elif sector in emissions_carrier:
                add_direct(c, "fuel", sector, emissions_carrier[sector])
            # add emissions; negative carrier emissions (e.g., carbon credits
            # for exporting a carrier) are not part of the emissions sector's
            # throughput X (which only counts positive emissions), so like
            # negative technology emissions they get no pass-through A edge.
            # In the emissions system, the credit stays a negative direct
            # "fuel" emission of the sector itself.
            if sector in emissions_carrier and emissions_carrier[sector] > 0:
                add_a(
                    ("emissions", "global"),
                    sector,
                    emissions_carrier[sector] / x_active[sector],
                )

        A = coo_matrix((A_vals, (A_rows, A_cols)), shape=(S, S)).tocsc()
        n_comp = len(comp_to_pos)
        M_comp = coo_matrix((M_vals, (M_rows, M_cols)), shape=(n_comp, S)).tocsr()
        inv_X = 1.0 / X_active.to_numpy()
        m_matrix = M_comp.multiply(inv_X[np.newaxis, :]).tocsr()

        I_minus_A = identity(S, format="csc") - A
        lu = splu(I_minus_A)
        min_pivot = np.abs(lu.U.diagonal()).min() if S > 0 else np.inf
        if min_pivot < 1e-8:
            kind = "" if is_cost else " emissions"
            print(
                f"WARNING: Leontief{kind} system for year step {step} is "
                f"near-singular (smallest pivot {min_pivot:.3g}) -- results may be "
                f"unreliable."
            )

        demand_from_AX = X_active - A.dot(X_active)
        if is_cost:
            diff_demand = (
                demand_served_year.reindex_like(demand_from_AX) - demand_from_AX
            ).abs()
            eps_diff = 1e-3
            assert (diff_demand <= eps_diff).all(), (
                f"Leontief demand self-test failed for year step {step}: max abs "
                f"diff {diff_demand.max():.3g} > {eps_diff}. This indicates a bug "
                f"in the A-matrix assembly."
            )
        else:
            diff_demand = (
                demand_served_year.loc[active_sectors] - demand_from_AX
            ).abs()
            eps_diff = 1e-4
            assert (diff_demand <= eps_diff).all(), (
                f"Leontief emissions demand self-test failed for year step {step}: "
                f"max abs diff {diff_demand.max():.3g} > {eps_diff}. This indicates "
                f"a bug in the physical-only A-matrix assembly."
            )

        result = {
            "sector_to_pos": sector_to_pos,
            "pos_to_sector": active_sectors,
            "comp_to_pos": comp_to_pos,
            "X": X_active,
            "A": A,
            "lu": lu,
            "tech_flow_in_conversion": tech_flow_in_conversion,
            "demand_served": demand_served_year,
        }
        if is_cost:
            result["V_comp"] = M_comp
            result["v_matrix"] = m_matrix
        else:
            result["E_comp"] = M_comp
            result["e_matrix"] = m_matrix
        return result

    @staticmethod
    def _leontief_storage_by_carrier_node(
        flow_df: pd.DataFrame, ref_carrier: pd.Series
    ) -> pd.DataFrame:
        """remaps a (technology, node) indexed storage flow to (carrier, node), using
        each storage technology's own reference carrier, summing technologies that
        share a (carrier, node) (e.g. two different storage techs for electricity
        at the same node).

        Args:
            flow_df: A DataFrame with a MultiIndex of (technology, node)
                representing the storage flows.
            ref_carrier: A Series mapping each technology to its reference carrier.

        Returns:
            A DataFrame with a MultiIndex of (carrier, node) representing the
                summed storage flows.
        """
        if len(flow_df) == 0:
            return flow_df.rename_axis(["carrier", "node"])
        techs = flow_df.index.get_level_values("technology")
        nodes = flow_df.index.get_level_values("node")
        carriers = ref_carrier.loc[techs].values
        out = flow_df.set_axis(
            pd.MultiIndex.from_arrays([carriers, nodes], names=["carrier", "node"])
        )
        return out.groupby(level=["carrier", "node"]).sum()

    @staticmethod
    def _leontief_transport_by_carrier_node(
        flow_transport: pd.DataFrame,
        flow_transport_loss: pd.DataFrame,
        nodes_on_edges: pd.DataFrame,
        ref_carrier: pd.Series,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """remaps (technology, edge) indexed transport flows to (carrier, node),
        returning (gross_out, net_in): gross_out(c,n) = total flow leaving n via
        transport of carrier c (before losses); net_in(c,n) = total flow arriving
        at n via transport of carrier c (net of losses).

        Args:
            flow_transport: A DataFrame with a MultiIndex of (technology, edge)
                representing the transport flows.
            flow_transport_loss: A DataFrame with a MultiIndex of (technology, edge)
                representing the transport losses.
            nodes_on_edges: A DataFrame mapping each edge to its corresponding nodes.
            ref_carrier: A Series mapping each technology to its reference carrier.

        Returns:
            A tuple of two DataFrames:
                - gross_out: A DataFrame with a MultiIndex of (carrier, node)
                    representing the total flow leaving each node via transport.
                - net_in: A DataFrame with a MultiIndex of (carrier, node)
                    representing the total flow arriving at each node via transport.

        """
        if len(flow_transport) == 0:
            empty = flow_transport.rename_axis(["carrier", "node"])
            return empty, empty
        techs = flow_transport.index.get_level_values("technology")
        edges = flow_transport.index.get_level_values("edge")
        carriers = ref_carrier.loc[techs].values
        n_from = nodes_on_edges.loc[edges, 0].values
        n_to = nodes_on_edges.loc[edges, 1].values
        flow_transport_in_net = flow_transport - flow_transport_loss.reindex(
            flow_transport.index
        ).fillna(0)
        gross_out = flow_transport.set_axis(
            pd.MultiIndex.from_arrays([carriers, n_from], names=["carrier", "node"])
        )
        net_in = flow_transport_in_net.set_axis(
            pd.MultiIndex.from_arrays([carriers, n_to], names=["carrier", "node"])
        )
        return (
            gross_out.groupby(level=["carrier", "node"]).sum(),
            net_in.groupby(level=["carrier", "node"]).sum(),
        )

    @staticmethod
    def _sink_carrier_name(tech: str) -> str:
        """name of the virtual carrier of the sink sector of a technology without
        outputs.

        Args:
            tech: The technology without outputs.

        Returns:
            The name of the virtual sink carrier.
        """
        return f"sink_{tech}"

    @staticmethod
    def _is_carbon_sink(raw: dict[str, pd.DataFrame], tech: str) -> bool:
        """whether a technology without outputs has a negative carbon intensity,
        i.e., removes carbon.

        Args:
            raw: A dictionary containing the raw totals needed to
                build the Leontief system.
            tech: The technology without outputs.

        Returns:
            True if the technology is a carbon sink.
        """
        return float(np.sum(raw["carbon_intensity_technology"].loc[tech])) < 0

    def _get_leontief_sink_throughput(
        self,
        raw: dict[str, pd.DataFrame],
        ref_carrier: pd.Series,
        output_carriers: pd.Series,
    ) -> pd.DataFrame:
        """throughput of the virtual sink sectors. Conversion technologies that
        consume carriers but have no output carrier and are no carbon sinks
        (e.g., disposal) would otherwise have no sector to which their inputs and
        costs can be assigned. Each such technology gets a virtual sink sector
        (`sink_<technology>`, node) whose throughput is the consumed flow of the
        technology's reference carrier, which is entirely final demand.

        Args:
            raw: A dictionary containing the raw totals needed to
                build the Leontief system.
            ref_carrier: A Series mapping each technology to its reference carrier.
            output_carriers: A Series mapping each technology to its output carriers.

        Returns:
            A DataFrame with a MultiIndex of (carrier, node) of the sink sectors
                and the years as columns, empty if there are no sink technologies.
        """
        sink_techs = [
            tech
            for tech in self.conversion_technologies
            if tech in ref_carrier.index
            and not self._get_carriers_of_tech(output_carriers, tech)
            and not self._is_carbon_sink(raw, tech)
        ]
        flow_in = raw["flow_in_conversion"]
        techs = flow_in.index.get_level_values("technology")
        carriers = flow_in.index.get_level_values("carrier")
        nodes = flow_in.index.get_level_values("node")
        mask = np.isin(techs, sink_techs) & (
            carriers == ref_carrier.reindex(techs).to_numpy()
        )
        sink_flow = flow_in[mask]
        sink_index = pd.MultiIndex.from_arrays(
            [
                [self._sink_carrier_name(t) for t in techs[mask]],
                nodes[mask],
            ],
            names=["carrier", "node"],
        )
        return sink_flow.set_axis(sink_index).groupby(level=["carrier", "node"]).sum()

    @staticmethod
    def _build_leontief_sector_index(
        raw: dict[str, pd.DataFrame], sink_throughput: pd.DataFrame
    ) -> pd.MultiIndex:
        """union of every (carrier, node) pair with any recorded flow
        Args:
            raw: A dictionary containing the raw totals needed to
                build the Leontief cost system.
            sink_throughput: The throughput of the virtual sink sectors.

        Returns:
            A MultiIndex of (carrier, node) representing
                all sectors with recorded flows.
        """
        idx = raw["demand"].index
        for key in ("flow_import", "flow_export", "cost_carrier"):
            idx = idx.union(raw[key].index)
        idx = idx.union(
            raw["flow_in_conversion"].groupby(level=["carrier", "node"]).sum().index
        )
        idx = idx.union(
            raw["flow_out_conversion"].groupby(level=["carrier", "node"]).sum().index
        )
        idx = idx.union(sink_throughput.index)
        emissions_idx = pd.MultiIndex.from_tuples(
            [("emissions", "global")], names=["carrier", "node"]
        )
        idx = idx.union(emissions_idx)
        return cast(pd.MultiIndex, idx.set_names(["carrier", "node"]).sort_values())

    @staticmethod
    def _get_carriers_of_tech(carrier_mapping: pd.Series, tech: str) -> list[str]:
        """Return the list of carriers associated with a given technology.

        Args:
            carrier_mapping: A Series mapping each technology to its associated
                carriers (comma-separated string).
            tech: The technology for which to retrieve the associated carriers.

        Returns:
            A list of carriers associated with the given technology. If the
            technology has no associated carriers, an empty list is returned.
        """
        c = carrier_mapping.loc[tech]
        if c == "":
            return []
        return c.split(",")

    ### user-facing functions
    def calculate_leontief_data(
        self,
        scenario_name: str,
        carrier: Optional[str] = None,
        spatially_resolved: bool = False,
        mode: CostEmissionMode = "final_demand",
        overwrite: bool = False,
        is_cost: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Calculates the sectoral data of a scenario through
        Leontief Input-Output tables. The capital and operational expenditures of each
        technology and the fuel cost of each carrier are allocated to the sectors
        that use them.

        When specifying a carrier, only the cost of producing that carrier is returned.
        Note that the tables are formulated for all sectors, so returning the data for
        all sectors does not add any overhead.
        The sectoral data are either returned aggregated over all locations or
        spatially resolved for each location (`spatially_resolved = True`).
        The data of transport technologies are 50/50 allocated to the connecting nodes.
        By default, the data to produce the final demand of each sector are returned
        (`mode = "final_demand"`), but the data of the total production of each carrier
        can also be returned (`mode = "total_production"`). Finally, the relative
        production data of each sector can be returned (`mode = "relative"`).

        Args:
            scenario_name: The scenario for which the sectoral data should be
                calculated
            carrier: The carrier for which the sectoral data should be calculated. If
                None, the data of all carriers are returned.
            spatially_resolved: Whether the sectoral data should be returned
                spatially resolved for each node or aggregated over all nodes.
            mode: The mode of calculation for the sectoral data
                ("final_demand", "total_production", or "relative").
            overwrite: Whether to rebuild the leontief input-output tables even if
                they have already been built and saved.
            is_cost: Whether to calculate data (True) or emissions (False).

        Returns:
            Tuple of two DataFrames:
                - The first DataFrame contains the total upstream/downstream data
                  (cost or emissions) of each sector.
                - The second DataFrame contains the direct data of each sector.
                  These are the costs or emissions that are directly associated with
                  the sector itself, without considering the upstream/downstream
                  effects.
        """
        if mode == "relative" and not spatially_resolved:
            raise ValueError(
                "Relative production data can only be returned "
                "spatially resolved. Please set `spatially_resolved = True`."
            )
        if scenario_name is None:
            scenario_name = next(iter(self.r.scenarios))
        if mode not in ["final_demand", "total_production", "relative"]:
            raise ValueError(
                f"Invalid mode {mode}. "
                "Must be one of 'final_demand', 'total_production', "
                "or 'relative'."
            )
        systems = self._get_or_build_leontief_systems(
            scenario_name, overwrite=overwrite, is_cost=is_cost
        )

        value_type_name = "cost_type" if is_cost else "emission_type"
        matrix_key = "v_matrix" if is_cost else "e_matrix"
        qty_key = "demand_served" if mode == "final_demand" else "X"
        if spatially_resolved:
            levels = ["carrier", "node", "component", "value_type", "origin_node"]
            names = ["carrier", "node", "component", value_type_name, "origin_node"]
        else:
            levels = ["carrier", "component", "value_type"]
            names = ["carrier", "component", value_type_name]
        years = list(self.r.get_years(scenario_name=scenario_name))
        set_nodes = self.r.get_system(scenario_name=scenario_name).set_nodes
        tot_builder = _SparseFrameBuilder(levels, years)
        direct_builder = _SparseFrameBuilder(levels, years)
        for year_pos, year in enumerate(years):
            sys_step = systems[year]
            if carrier is None:
                target_qty = sys_step[qty_key].groupby(level=0).sum()
                target_carriers = target_qty.index[target_qty > 0]
            else:
                target_carriers = [carrier]
            target_sectors = [
                (c, n)
                for c in target_carriers
                for n in set_nodes
                if (c, n) in sys_step["sector_to_pos"]
            ]
            if not target_sectors:
                continue
            target_positions = [sys_step["sector_to_pos"][s] for s in target_sectors]
            contrib = self._leontief_solve_targets(
                sys_step, target_sectors, is_cost=is_cost
            )
            direct = sys_step[matrix_key][:, target_positions].toarray()
            if mode != "relative":
                qty = (
                    sys_step[qty_key]
                    .reindex(pd.MultiIndex.from_tuples(target_sectors))
                    .to_numpy(dtype=float)
                )
                contrib = contrib * qty[np.newaxis, :]
                direct = direct * qty[np.newaxis, :]

            comp_to_pos = sys_step["comp_to_pos"]
            comp_keys = sorted(comp_to_pos, key=comp_to_pos.__getitem__)
            for builder, values in ((tot_builder, contrib), (direct_builder, direct)):
                self._leontief_add_year_entries(
                    builder,
                    year_pos,
                    values,
                    comp_keys,
                    target_sectors,
                    spatially_resolved,
                )

        tot_data = tot_builder.build(names)
        direct_data = direct_builder.build(names)
        return tot_data, direct_data
