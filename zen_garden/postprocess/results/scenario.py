"""Contains the implementation of a SolutionLoader that reads the solution."""

import itertools
import json
import logging
import math
import os
import re
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, TypeVar, cast

import h5py
import numpy as np
import pandas as pd
import xarray as xr
from pint import UnitRegistry
from xarray.backends.netCDF4_ import NetCDF4DataStore

from zen_garden.config import Analysis, Solver, System
from zen_garden.postprocess.results.component_map import ComponentMap
from zen_garden.postprocess.results.component_type import ComponentType
from zen_garden.postprocess.results.timestep_map import TimestepMap
from zen_garden.postprocess.results.timestep_type import TimestepType

logger = logging.getLogger(__name__)

VERSION_MAP = {1: "2.0.14", 2: "2.2.15", 3: "2.9.2", 4: "3.0.0"}

OBJECTIVE_FUNCTION_MAP = {
    "total_cost": "net_present_cost",
    "total_carbon_emissions": "carbon_emissions_annual",
}

DOCS_FILENAME_MAP = {
    ComponentType.sets: "sets_docs.json",
    ComponentType.parameter: "parameters_docs.json",
    ComponentType.variable: "variables_docs.json",
    ComponentType.dual: "duals_docs.json",
}

T = TypeVar("T")
FrameOrSeries = TypeVar("FrameOrSeries", pd.DataFrame, pd.Series)

IndexValue = str | int | float
IndexElement = IndexValue | list[IndexValue] | None
Index = IndexElement | tuple[IndexElement, ...] | dict[str, IndexElement]


def _format_query_expr(raw_dim: str, values: IndexElement) -> str | None:
    """Builds the boolean expression that selects ``values`` along
    ``raw_dim`` for ``DataArray.query``. Returns ``None`` if there is
    nothing to filter (``values`` is ``None`` or an empty list).
    """
    if values is None:
        return None
    if isinstance(values, list):
        if not values:
            return None
        return " | ".join(f"({raw_dim} == {v!r})" for v in values)
    return f"{raw_dim} == {values!r}"


def _build_query(
    raw_dims: tuple[str, ...],
    header_map: dict[str, str],
    index: Index | None,
) -> dict[str, str]:
    """Converts a user-facing ``index`` filter into the raw dimension-name
    -> boolean-expression dict expected by ``DataArray.query``.

    ``index`` can be:

    - a single value (str/int/float): filters the first dimension.
    - a list of values: filters the first dimension to any of these values.
    - a tuple, positional across the component's dimensions (in the order
      returned by ``get_index_names``): each entry is a single value, a
      list of values, or ``None`` to leave that dimension unfiltered.
    - a dict, keyed by either the friendly name (e.g. ``"technology"``,
      ``"node"``, from :class:`HeaderDataInputs`) or the internal
      dimension name (e.g. ``"set_technologies"``): values as above.
      Order does not matter.

    :param raw_dims: The component's dimensions, in their internal order
        (as returned by ``DataArray.dims``/``get_index_names``).
    :param header_map: Maps internal dimension names to friendly names,
        i.e. ``self.analysis.header_data_inputs`` as a dict.
    :param index: The user-facing index filter, or ``None``.
    :return: A dict mapping raw dimension names to boolean expressions,
        suitable for ``DataArray.query``.
    """
    if index is None:
        return {}

    if isinstance(index, dict):
        friendly_to_raw: dict[str, list[str]] = {}
        for raw_dim in raw_dims:
            friendly_to_raw.setdefault(header_map.get(raw_dim, raw_dim), []).append(
                raw_dim
            )

        query: dict[str, str] = {}
        for key, values in index.items():
            if key in raw_dims:
                raw_dim = key
            elif key in friendly_to_raw and len(friendly_to_raw[key]) == 1:
                raw_dim = friendly_to_raw[key][0]
            elif key in friendly_to_raw:
                raise ValueError(
                    f"'{key}' matches multiple dimensions of this component "
                    f"({friendly_to_raw[key]}). Use the internal dimension "
                    f"name directly, e.g. "
                    f"index={{'{friendly_to_raw[key][0]}': ...}}."
                )
            else:
                raise ValueError(
                    f"'{key}' is not a dimension of this component. "
                    f"Available: {[header_map.get(d, d) for d in raw_dims]} "
                    f"(internal names: {list(raw_dims)})."
                )
            expr = _format_query_expr(raw_dim, values)
            if expr is not None:
                query[raw_dim] = expr
        return query

    if isinstance(index, tuple):
        if len(index) > len(raw_dims):
            raise ValueError(
                f"Index tuple has {len(index)} entries, but this component "
                f"only has {len(raw_dims)} dimensions: {list(raw_dims)}."
            )
        query = {}
        for raw_dim, values in zip(raw_dims, index, strict=False):
            expr = _format_query_expr(raw_dim, values)
            if expr is not None:
                query[raw_dim] = expr
        return query

    if not isinstance(index, (str, int, float, list)):
        raise TypeError(
            f"index must be a string, number, list, tuple, dict, or None. "
            f"Got {type(index)}: {index!r}."
        )

    # a bare value or list of values filters the first dimension
    expr = _format_query_expr(raw_dims[0], index)
    return {raw_dims[0]: expr} if expr is not None else {}


_UUID_DIM_SUFFIX = re.compile(
    r"_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)


def _strip_dim_suffix(dim: str) -> str:
    """Removes the ``_<uuid>`` suffix of a dimension name.

    Empty index sets that clash with an existing model coordinate of a
    different size (e.g. ``set_time_steps_operation`` of ``flow_transport``
    in a dataset without transport technologies) are stored under
    ``<set_name>_<uuid>``, because all components share one netCDF file.
    Each component is read as its own DataArray, so the original set name
    can be restored safely.
    """
    return _UUID_DIM_SUFFIX.sub("", dim)


def _open_component_variable(file_path: Path, component_name: str) -> xr.DataArray:
    """Opens a single netCDF variable and its dimension coordinates.

    A ``variables.nc``/``parameters.nc``/``duals.nc`` file bundles every
    component of a scenario. ``xr.open_dataset`` builds a metadata wrapper
    (chunking, compression filters, attrs) for every variable in the file,
    which costs ~15-25ms per variable regardless of that variable's size.
    With dozens of components in one file, that dominates read time
    independent of how much data is actually being read. Opening only the
    requested variable and its dimension coordinates via the lower-level
    netCDF4 store avoids that per-file cost.

    :param file_path: Path to the netCDF file.
    :param component_name: The name of the component/variable to open.
    :return: A lazy DataArray for the requested component.
    """
    store = NetCDF4DataStore.open(str(file_path), mode="r")
    try:
        raw_var = store.ds.variables[component_name]
        var = store.open_store_variable(component_name, raw_var)

        coord_vars = {}
        for dim in var.dims:
            if dim != component_name and dim in store.ds.variables:
                coord_vars[dim] = store.open_store_variable(
                    dim, store.ds.variables[dim]
                )

        ds = xr.Dataset({component_name: var, **coord_vars})
        da = ds[component_name]
        renamed = {
            dim: _strip_dim_suffix(str(dim))
            for dim in da.dims
            if _strip_dim_suffix(str(dim)) != dim
        }
        return da.rename(renamed) if renamed else da
    finally:
        store.close()


_MAX_CELLS_PER_SLAB = 2_000_000

# HDF5 filter ids of the filters that netCDF4 uses for compression
_H5Z_FILTER_DEFLATE = 1
_H5Z_FILTER_SHUFFLE = 2
_SUPPORTED_FILTER_PIPELINES = {
    (),
    (_H5Z_FILTER_DEFLATE,),
    (_H5Z_FILTER_SHUFFLE,),
    (_H5Z_FILTER_SHUFFLE, _H5Z_FILTER_DEFLATE),
}


def _available_cpus() -> int:
    """Returns the number of CPUs this process may use (e.g., in a Slurm job)."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


# every thread holds up to two decompressed chunks, so the number of threads
# is capped to limit the memory
_MAX_THREADS = max(1, min(16, _available_cpus()))
_thread_pool: ThreadPoolExecutor | None = None


def _get_thread_pool() -> ThreadPoolExecutor:
    """Returns the thread pool used to read the results, creating it on first use.

    The pool runs numpy and zlib operations, which release the GIL.
    """
    global _thread_pool
    if _thread_pool is None:
        _thread_pool = ThreadPoolExecutor(
            max_workers=_MAX_THREADS, thread_name_prefix="zen_garden_results"
        )
    return _thread_pool


class _UnsupportedChunkLayout(Exception):
    """Raised if a variable cannot be read by :class:`_ParallelChunkReader`."""


class _ParallelChunkReader:
    """Reads slabs of a compressed netCDF4 variable by decompressing its chunks in
    parallel.

    The netCDF4/HDF5 library decompresses the chunks of a variable one after the
    other, which makes reading large, mostly-NaN variables (e.g.
    ``flow_conversion_input``) slow. Here, the compressed chunks are read as raw
    bytes and then decompressed in a thread pool (``zlib`` releases the GIL).
    Only the filters that netCDF4 uses for compression (shuffle and deflate) are
    supported; any other layout raises :class:`_UnsupportedChunkLayout`, so the
    caller can fall back to the regular reader.
    """

    def __init__(self, dataset: h5py.Dataset):
        """
        :param dataset: The HDF5 dataset of the netCDF4 variable.
        """
        if dataset.chunks is None or dataset.dtype.kind != "f":
            raise _UnsupportedChunkLayout("variable is not chunked or not float")
        create_plist = dataset.id.get_create_plist()
        filters = tuple(
            create_plist.get_filter(i)[0] for i in range(create_plist.get_nfilters())
        )
        if filters not in _SUPPORTED_FILTER_PIPELINES:
            raise _UnsupportedChunkLayout(f"unsupported filters {filters}")
        n_chunks = math.prod(
            -(-size // chunk)
            for size, chunk in zip(dataset.shape, dataset.chunks, strict=True)
        )
        # chunks that were never written hold the fill value, which is not
        # handled here
        if dataset.id.get_num_chunks() != n_chunks:
            raise _UnsupportedChunkLayout("not all chunks are allocated")
        self.dataset = dataset
        self.shape: tuple[int, ...] = dataset.shape
        self.chunks: tuple[int, ...] = dataset.chunks
        self.dtype: np.dtype = dataset.dtype
        self.deflate = _H5Z_FILTER_DEFLATE in filters
        self.shuffle = _H5Z_FILTER_SHUFFLE in filters

    def read(self, start: int, stop: int) -> np.ndarray:
        """Reads the slab ``[start:stop]`` along the first dimension.

        :param start: The first index of the slab, a multiple of the chunk size.
        :param stop: The index after the last index of the slab, a multiple of
            the chunk size or the size of the first dimension.
        :return: The slab as a native-endian array.
        """
        if start % self.chunks[0] != 0:
            raise _UnsupportedChunkLayout("slab is not aligned with the chunks")
        out = np.empty(
            (stop - start, *self.shape[1:]), dtype=self.dtype.newbyteorder("=")
        )
        offsets = itertools.product(
            range(start, stop, self.chunks[0]),
            *(
                range(0, size, chunk)
                for size, chunk in zip(self.shape[1:], self.chunks[1:], strict=True)
            ),
        )
        # reading the compressed bytes is cheap and not thread-safe
        raw_chunks = [
            (offset, *self.dataset.id.read_direct_chunk(offset)) for offset in offsets
        ]
        for _ in _get_thread_pool().map(
            lambda raw_chunk: self._decode_chunk(out, start, *raw_chunk), raw_chunks
        ):
            pass
        return out

    def _decode_chunk(
        self,
        out: np.ndarray,
        start: int,
        offset: tuple[int, ...],
        filter_mask: int,
        data: bytes,
    ) -> None:
        """Decompresses one chunk and writes it to its part of ``out``.

        :param out: The slab that is being read.
        :param start: The first index of the slab along the first dimension.
        :param offset: The position of the first element of the chunk.
        :param filter_mask: The HDF5 mask of the filters skipped for this chunk.
        :param data: The compressed bytes of the chunk.
        """
        if filter_mask != 0:
            raise _UnsupportedChunkLayout("a filter was skipped for a chunk")
        if self.deflate:
            data = zlib.decompress(data)
        n_cells = math.prod(self.chunks)
        item_size = self.dtype.itemsize
        raw = np.frombuffer(data, dtype=np.uint8)
        if raw.size != n_cells * item_size:
            raise _UnsupportedChunkLayout("unexpected chunk size")
        if self.shuffle and item_size > 1:
            # the shuffle filter stores the i-th byte of every value contiguously
            raw = np.ascontiguousarray(raw.reshape(item_size, n_cells).T)
        chunk = raw.view(self.dtype).reshape(self.chunks)
        target = tuple(
            slice(
                o - (start if i == 0 else 0), min(o + c, s) - (start if i == 0 else 0)
            )
            for i, (o, c, s) in enumerate(
                zip(offset, self.chunks, self.shape, strict=True)
            )
        )
        out[target] = chunk[tuple(slice(0, t.stop - t.start) for t in target)]


def _open_parallel_chunk_reader(
    file_path: Path, component_name: str, da: xr.DataArray
) -> tuple[h5py.File, _ParallelChunkReader] | None:
    """Opens a :class:`_ParallelChunkReader` for a component, if it can read it
    exactly like xarray does.

    :param file_path: Path to the netCDF file.
    :param component_name: The name of the component/variable.
    :param da: The (lazy, unfiltered) DataArray of the component.
    :return: The opened file and the reader, or None if the reader cannot be
        used for this component. The caller must close the file.
    """
    encoding = da.encoding
    fill_value = encoding.get("_FillValue")
    # xarray masks and scales the values with these attributes; the reader
    # only supports the case where the stored values are returned unchanged
    if (
        da.dtype.kind != "f"
        or any(
            key in encoding for key in ("scale_factor", "add_offset", "missing_value")
        )
        or (fill_value is not None and not np.isnan(fill_value))
    ):
        return None
    try:
        h5_file = h5py.File(file_path, "r")
    except OSError:
        return None
    try:
        dataset = h5_file[component_name]
        if not isinstance(dataset, h5py.Dataset) or dataset.shape != da.shape:
            raise _UnsupportedChunkLayout("shape does not match")
        if dataset.dtype.newbyteorder("=") != da.dtype:
            raise _UnsupportedChunkLayout("dtype does not match")
        return h5_file, _ParallelChunkReader(dataset)
    except (_UnsupportedChunkLayout, KeyError):
        h5_file.close()
        return None


_MIN_CELLS_PER_PARALLEL_PART = 1_000_000


def _find_non_nan(
    slab: np.ndarray, start: int
) -> list[tuple[tuple[np.ndarray, ...], np.ndarray]]:
    """Finds the non-NaN cells of a slab, in C order.

    Large slabs are split into parts along their first dimension, which are
    processed in parallel (``isnan`` and ``nonzero`` release the GIL).

    :param slab: The slab of an array.
    :param start: The position of the slab along the first dimension of the array.
    :return: For each part, the positions of the non-NaN cells (along the first
        dimension relative to the array, and along the other dimensions) and their
        values.
    """
    n_parts = min(
        slab.shape[0],
        slab.size // _MIN_CELLS_PER_PARALLEL_PART,
        _MAX_THREADS,
    )
    bounds = np.linspace(0, slab.shape[0], max(n_parts, 1) + 1).astype(int)

    def find_in_part(
        lower: int, upper: int
    ) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
        part = slab[lower:upper]
        if part.dtype.kind in "fc":
            mask = ~np.isnan(part)
        else:
            mask = ~pd.isna(part)
        nonzero = np.nonzero(mask)
        return (nonzero[0] + (start + lower), *nonzero[1:]), part[nonzero]

    if n_parts <= 1:
        return [find_in_part(0, slab.shape[0])]
    return list(_get_thread_pool().map(find_in_part, bounds[:-1], bounds[1:]))


def _to_series_dropna(
    da: xr.DataArray, chunk_reader: _ParallelChunkReader | None = None
) -> pd.Series:
    """Equivalent to ``da.to_series().dropna()`` with a small memory footprint.

    Many components (e.g. ``flow_conversion_input``) are stored as dense
    arrays over the cartesian product of their index sets, but are almost
    entirely NaN. ``to_series`` first builds a MultiIndex over every cell,
    which needs several GB for large models. Here, the array is read in slabs
    along its first dimension (aligned with the netCDF chunks) and only the
    non-NaN cells are kept, so the peak memory scales with one slab plus the
    number of non-NaN values.

    :param da: The (lazy) DataArray to convert.
    :param chunk_reader: Optional reader that reads the slabs of ``da`` by
        decompressing its chunks in parallel; ``da`` must then be the whole
        variable read by the reader.
    :return: The series of non-NaN values, indexed by the array's dimensions.
    """
    if da.ndim < 2 or da.size == 0:
        return da.to_series().dropna()

    dims = [str(dim) for dim in da.dims]
    # factorize like xarray's Coordinates.to_index (used by to_series), so
    # the levels keep the order of the coordinates
    level_codes: list[np.ndarray] = []
    levels: list[pd.Index] = []
    for dim in dims:
        dim_codes, uniques = da.get_index(dim).factorize()
        level_codes.append(dim_codes)
        levels.append(pd.Index(uniques))

    first_dim = dims[0]
    cells_per_entry = max(1, int(np.prod(da.shape[1:])))
    slab_size = max(1, _MAX_CELLS_PER_SLAB // cells_per_entry)
    # align the slabs with the compression chunks of the netCDF variable,
    # otherwise every chunk is decompressed once per slab it overlaps
    chunk_sizes = (
        chunk_reader.chunks
        if chunk_reader is not None
        else da.encoding.get("chunksizes")
    )
    if chunk_sizes:
        chunk = int(chunk_sizes[0])
        slab_size = max(chunk, slab_size // chunk * chunk)

    positions: list[list[np.ndarray]] = [[] for _ in dims]
    values: list[np.ndarray] = []
    for start in range(0, da.shape[0], slab_size):
        if chunk_reader is not None:
            slab = chunk_reader.read(start, min(start + slab_size, da.shape[0]))
        else:
            slab = np.asarray(
                da.isel({first_dim: slice(start, start + slab_size)}).values
            )
        for slab_positions, slab_values in _find_non_nan(slab, start):
            values.append(slab_values)
            for i in range(len(dims)):
                positions[i].append(slab_positions[i])

    codes = [level_codes[i][np.concatenate(positions[i])] for i in range(len(dims))]
    # the pandas stubs accept neither Index levels nor numpy codes, although
    # both are supported and avoid copying the codes into python lists
    index = pd.MultiIndex(
        levels=cast(Any, levels),
        codes=cast(Any, codes),
        names=dims,
        verify_integrity=False,
    )
    return pd.Series(np.concatenate(values), index=index, name=da.name)


class Scenario:
    def __init__(self, path: Path, name: str, base_scenario: str) -> None:
        """Implementation of the scenario. In this solution version, the analysis and
        system configs are stored as JSONs for each of the scenario in the
        corresponding folder.

        :param path: The path to the scenario folder.
        :param name: The name of the scenario.
        :param base_scenario: The name of the base scenario.
        """
        self.name: str = name
        self.base_name: str = base_scenario
        self._path: Path = path

        self._analysis: Analysis | None = None
        self._system: System | None = None
        self._solver: Solver | None = None
        self._benchmarking: dict[str, Any] | None = None
        self._ureg: UnitRegistry | None = (  # pyright:ignore[reportMissingTypeArgument]
            None
        )
        self._component_map: ComponentMap | None = None
        self._time_steps: TimestepMap | None = None

    @property
    def analysis(self) -> Analysis:
        """Returns the analysis config information of the scenario."""
        if self._analysis is None:
            self._analysis = self._read_json_file(
                self.path / "analysis.json", Analysis, Analysis.model_construct
            )
        return self._analysis

    @property
    def solver(self) -> Solver:
        """Returns the solver config information of the scenario."""
        if self._solver is None:
            self._solver = self._read_json_file(
                self.path / "solver.json", Solver, Solver.model_construct
            )
        return self._solver

    @property
    def system(self) -> System:
        """Returns the system config information of the scenario."""
        if self._system is None:
            self._system = self._read_json_file(
                self.path / "system.json", System, System.model_construct
            )
        return self._system

    @property
    def benchmarking(self) -> dict[str, Any]:
        """Returns the benchmarking information of the scenario."""
        if self._benchmarking is None:
            self._benchmarking = self._read_json_file(
                self.path / "benchmarking.json", dict
            )
        return self._benchmarking

    @property
    def component_map(self) -> ComponentMap:
        """Returns the component map of the scenario."""
        if self._component_map is None:
            self._component_map = self._read_json_file(
                self.component_path / "component_map.json", ComponentMap
            )
        return self._component_map

    @property
    def time_steps(self) -> TimestepMap:
        """Returns the time steps of the scenario."""
        if self._time_steps is None:
            time_steps_file_name = list(
                self.path.glob("dict_all_sequence_time_steps*.json")
            )
            assert len(time_steps_file_name) == 1, (
                f"Expected exactly one time steps "
                f"file, found {len(time_steps_file_name)}"
            )
            self._time_steps = self._read_json_file(
                time_steps_file_name[0], TimestepMap
            )
        return self._time_steps

    @property
    def path(self) -> Path:
        """Path to the folder containing the scenario files."""
        return self._path

    @property
    def component_path(self) -> Path:
        """Path to the folder containing the component files.
        If the solution has rolling horizon enabled,
        the component files are stored in a subfolder named "MF_<number>".
        """
        if self.has_rh:
            mf_folder = next(
                s
                for s in sorted(self.path.iterdir())
                if s.is_dir() and s.name.startswith("MF_")
            )
            return self._path / mf_folder
        return self._path

    @property
    def has_rh(self) -> bool:
        """Returns True if the solution has rolling horizon enabled."""
        return self.system.use_rolling_horizon

    @property
    def components(self) -> list[str]:
        """Returns a list of all components in the scenario."""
        return self.component_map.all_components

    @property
    def ureg(self) -> UnitRegistry:
        """Returns the unit registry for the scenario."""
        if self._ureg is None:
            self._ureg = self._read_ureg()
        return self._ureg

    @property
    def output_version(self) -> int:
        """Returns the output version of the scenario."""
        if (
            "output_version" not in self.analysis.__pydantic_fields_set__
            or self.analysis.output_version is None
        ):
            # fallback for older solutions written before this field existed
            # (``model_construct`` still fills the schema default, so an absent
            # field cannot be detected from its value alone).
            return self._solution_version()
        return self.analysis.output_version

    def get_values(
        self,
        component_name: str,
        index: Index | None = None,
        keep_raw: bool = False,
        rename_index: bool = True,
    ):
        """Get the values for a given component filtered by the index.

        :param component_name: The name of the component.
        :param index: The index used to slice the series unless the component is a set.
        :param rename_index: Whether to rename the index of the series.
        :return: The pandas series object.
        """
        if self.has_rh:
            return self.get_values_of_rolling_horizon(
                component_name, index, keep_raw, rename_index
            )
        else:
            return self.get_raw_values(component_name, index, rename_index)

    def get_raw_values(
        self,
        component_name: str,
        index: Index | None = None,
        rename_index: bool = True,
        mf_folder: str | None = None,
    ) -> pd.Series:
        """Get the values for a given component filtered by the index.

        :param component_name: The name of the component.
        :param index: The index used to slice the series unless the component is a set.
        :param subfolder: Optional subfolder name.
        :param rename_index: Whether to rename the index of the series.
        :return: The pandas series object.
        """
        component_type = self.component_map.find_type(component_name)
        sub_folder: Path = (
            Path(".")
            if mf_folder is None or not self.has_rh
            else Path("..") / mf_folder
        )
        file_path = self.component_path / sub_folder / component_type.get_file_name()

        if component_type is ComponentType.sets:
            series = pd.read_hdf(file_path, component_name)
            assert isinstance(series, pd.Series), (
                f"Component {component_name} is not a series, but a {type(series)}. "
                f"Please check the component_map.json file."
            )
            return series

        # da = xr.open_dataset(file_path)[component_name]
        da = _open_component_variable(file_path, component_name)
        header_data_inputs = self.analysis.header_data_inputs
        header_map = (
            header_data_inputs
            if isinstance(header_data_inputs, dict)
            else header_data_inputs.model_dump()
        )
        raw_dims = tuple(str(dim) for dim in da.dims)
        query = _build_query(raw_dims, header_map, index)
        ans = None
        if not query and da.ndim >= 2:
            opened = _open_parallel_chunk_reader(file_path, component_name, da)
            if opened is not None:
                h5_file, chunk_reader = opened
                try:
                    ans = _to_series_dropna(da, chunk_reader)
                except (_UnsupportedChunkLayout, zlib.error):
                    ans = None
                finally:
                    h5_file.close()
        if ans is None:
            ans = _to_series_dropna(da.query(query))
        if rename_index:
            ans = self._rename_index(ans)
        return ans

    def get_values_of_rolling_horizon(
        self,
        component_name: str,
        index: Index | None,
        keep_raw: bool = False,
        rename_index: bool = True,
    ) -> pd.Series:
        """Get values for a system that uses rolling horizon.

        :param component_name: The name of the component.
        :param index: The index used to slice the series unless the component is a set.
        :param rename_index: Whether to rename the index of the series.
        """
        if not self.has_rh:
            raise ValueError(
                f"Scenario {self.name} does not have rolling horizon enabled."
            )

        # If solution has rolling horizon, load the values
        # for all the foresight steps and combine them.
        subfolder_names = [
            p.name
            for p in self.path.iterdir()
            if p.is_dir() and p.name.startswith("MF_")
        ]

        series_dict: dict[int, pd.Series] = {}
        for subfolder_name in subfolder_names:
            sf_stripped = subfolder_name.replace("MF_", "")
            mf_idx: int | str
            if not sf_stripped.isnumeric():
                raise ValueError(
                    (
                        f"Subfolder name {subfolder_name} is not in the expected "
                        f"format 'MF_<number>' or 'MF_<number>_<description>'."
                    )
                )
            mf_idx = int(subfolder_name.replace("MF_", ""))
            series = self.get_raw_values(
                component_name,
                index,
                mf_folder=subfolder_name,
                rename_index=rename_index,
            )
            assert isinstance(mf_idx, int)
            series_dict[mf_idx] = series

        timestep_column, timestep_type = TimestepType.from_index_names(
            [str(name) for name in next(iter(series_dict.values())).index.names]
        )
        if keep_raw:
            return self._concatenate_raw_series(series_dict)
        return self._combine_dataseries(series_dict, timestep_column, timestep_type)

    def get_full_ts(
        self,
        component_name: str,
        year: int | None = None,
        discount_to_first_step: bool = True,
        keep_raw: bool = False,
        index: Index | None = None,
    ) -> pd.DataFrame:
        """Calculates the full timeseries per scenario.

        Args:
            scenario: The scenario for with the component should be extracted
                (only if needed)
            component: Component for the Series
            discount_to_first_step: apply annuity to first year of interval or
                entire interval
            year: year of which full time series is selected
            keep_raw: Keep the raw values of the rolling horizon optimization
            index: slicing index of the resulting dataframe

        Returns:
            Full timeseries
        """
        component_type = self.component_map.find_type(component_name)
        values = self.get_values(
            component_name, index, keep_raw=keep_raw, rename_index=False
        )

        if values.empty:
            return pd.DataFrame()

        timestep_column, timestep_type = TimestepType.from_index_names(
            [str(name) for name in values.index.names]
        )

        if timestep_type is None:
            raise ValueError(f"Component {component_name} has no timestep type.")

        sequence_timesteps = self._get_sequence_time_steps(timestep_type)
        if year is None:
            years = [i for i in range(0, self.system.optimized_years)]
        else:
            year = self._convert_year2ts(year)
            years = [year]

        # slice index with time steps of year, unless the caller already
        # filtered the timestep dimension explicitly via `index`
        select_year_time_steps = False
        time_steps: set[int] = set()
        index_has_timestep_filter = isinstance(index, dict) and any(
            str(timestep_type.value) in str(key) for key in index
        )
        if timestep_type in [TimestepType.operational, TimestepType.storage] and (
            index is None or not index_has_timestep_filter
        ):
            assert timestep_column is not None
            time_steps = self._get_timesteps_of_years(timestep_type, tuple(years))
            select_year_time_steps = True

        if isinstance(values.index, pd.MultiIndex):
            values = values.unstack(timestep_column)

        if timestep_type is TimestepType.yearly:
            if component_type is ComponentType.dual:
                annuity = self._annuity(discount_to_first_step)
                ans = values / annuity
            else:
                ans = values

            years_list = (
                [y for y in years if y in ans.columns]
                if isinstance(ans, pd.DataFrame)
                else [y for y in years if y in ans.index]
            )
            if years_list and isinstance(ans, pd.DataFrame):
                ans = ans.loc[:, years]
            elif years_list:
                ans = ans.loc[years]
            ans = ans.sort_index()
            ans = self._convert_ts2year(ans)
            ans = self._rename_index(ans)
            return ans

        if component_type is ComponentType.dual:
            timestep_duration = self._get_timestep_duration(timestep_type)
            annuity = self._annuity()
            values = values.div(timestep_duration, axis=1)

            for year_temp in annuity.index:
                time_steps_year = list(
                    self._get_timesteps_of_years(timestep_type, (year_temp,))
                )
                values[time_steps_year] = values[time_steps_year] / annuity[year_temp]

        if timestep_type is TimestepType.operational:
            if select_year_time_steps:
                sequence_timesteps = sequence_timesteps[
                    sequence_timesteps.isin(time_steps)
                ]
            try:
                output_df = values[sequence_timesteps]
            except KeyError:
                output_df = values
        elif timestep_type is TimestepType.storage:
            # for storage components, the last timestep is the final state,
            # linear interpolation is used
            if isinstance(values, pd.Series):
                values = values.to_frame()
            last_occurrences = sequence_timesteps.drop_duplicates(keep="last")
            first_occurrences = sequence_timesteps.drop_duplicates(keep="first")
            last_occurrences = pd.Series(
                last_occurrences.index, index=last_occurrences.values
            )
            first_occurrences = pd.Series(
                first_occurrences.index, index=first_occurrences.values
            )
            last_occurrences = last_occurrences[
                last_occurrences.index.intersection(values.columns)
            ]
            output_df = values[last_occurrences.index]
            # vectorized equivalent of .rename(last_occurrences, axis=1)
            output_df = output_df.set_axis(
                pd.Index(last_occurrences.to_numpy(), name=output_df.columns.name),
                axis=1,
            )

            # fill missing ts with nan
            time_steps_start_end = self._get_time_steps_storage_level_startend_year()
            time_steps_start_end = {
                k: v
                for k, v in time_steps_start_end.items()
                if k in first_occurrences and v in last_occurrences
            }
            for tstart, tend in time_steps_start_end.items():
                tstart_reconstructed = first_occurrences[tstart]
                _output_df_recon = output_df.iloc[0][tstart:]
                first_valid_timestep = _output_df_recon.index[
                    np.isnan(_output_df_recon).argmin()
                ]
                df_temp = pd.DataFrame(
                    index=values.index,
                    columns=range(tstart_reconstructed - 1, first_valid_timestep + 1),
                    dtype=float,
                )
                df_temp.loc[:, tstart_reconstructed - 1] = values.loc[:, tend]
                df_temp.loc[:, first_valid_timestep] = values.loc[
                    :, sequence_timesteps[first_valid_timestep]
                ]
                df_temp = df_temp.interpolate(method="linear", axis=1)
                output_df = pd.concat(
                    [
                        output_df,
                        df_temp.loc[:, tstart_reconstructed : first_valid_timestep - 1],
                    ],
                    axis=1,
                ).sort_index(axis=1)

            # interpolate every row on the numpy array, which is much faster
            # than DataFrame.apply over the rows
            x_sequence = sequence_timesteps.index.to_numpy()
            x_known = output_df.columns.to_numpy()
            known_values = output_df.to_numpy(dtype=float)
            interpolated = np.empty((len(output_df), len(x_sequence)))
            for row, row_values in enumerate(known_values):
                interpolated[row] = np.interp(
                    x_sequence, x_known, row_values, left=np.nan, right=np.nan
                )
            output_df = pd.DataFrame(
                interpolated,
                index=output_df.index,
                columns=pd.RangeIndex(len(x_sequence)),
            )
            if select_year_time_steps:
                sequence_timesteps = sequence_timesteps[
                    sequence_timesteps.isin(time_steps)
                ]

            if not output_df.empty:
                output_df = output_df[sequence_timesteps.index]
            else:
                output_df = values

        if isinstance(output_df, pd.DataFrame):
            # number the time steps consecutively (without transposing twice,
            # which copies the values)
            output_df = output_df.set_axis(pd.RangeIndex(output_df.shape[1]), axis=1)
        else:
            output_df = output_df.T.reset_index(drop=True).T
        return self._rename_index(output_df.sort_index())

    def get_total(
        self,
        component_name: str,
        year: int | None = None,
        keep_raw: bool = False,
        index: Index | None = None,
    ) -> pd.DataFrame | pd.Series:
        """Calculates the total values of a component for a specific scenario.

        :param component_name: Name of the component
        :param year: Filter the results by a given year
        :param keep_raw: Keep the raw values of the rolling horizon optimization
        :param index: slicing index of the resulting dataframe
        :return: Total values of the component
        """
        series = self.get_values(
            component_name, index, keep_raw=keep_raw, rename_index=False
        )
        timestep_column, timestep_type = TimestepType.from_index_names(
            [str(name) for name in series.index.names]
        )

        if year is None:
            years = list(range(0, self.system.optimized_years))
        else:
            years = [self._convert_year2ts(year)]

        if timestep_type is None or type(series.index) is not pd.MultiIndex:
            if timestep_type is TimestepType.yearly:
                series = self._convert_ts2year(series)
            series = self._rename_index(series)
            return series

        if timestep_type is TimestepType.yearly:
            ans = series.unstack(timestep_column).sort_index()
            ans = ans.loc[:, years]
            ans = self._convert_ts2year(ans)
            ans = self._rename_index(ans)
            return ans

        assert timestep_column is not None
        ans = self._sum_time_steps_per_year(
            series, timestep_column, timestep_type, years
        )
        if ans is None:
            timestep_duration = self._get_timestep_duration(timestep_type)
            unstacked_series = series.unstack(timestep_column).sort_index()
            total_value = unstacked_series.multiply(timestep_duration, axis=1)
            ans = pd.DataFrame(index=unstacked_series.index)

            for y in years:
                timesteps = self._get_time_steps(timestep_type, int(y))
                ans.insert(
                    len(ans.columns),
                    y,
                    total_value[timesteps].sum(axis=1, skipna=False),
                )

        if "mf" in ans.index.names:
            ordered_levels = [str(i) for i in ans.index.names if i != "mf"] + ["mf"]
            ans = ans.reorder_levels(ordered_levels)
            ans = ans.sort_index(axis=0)

        ans = self._convert_ts2year(ans)
        ans = self._rename_index(ans)
        return ans

    def _sum_time_steps_per_year(
        self,
        series: pd.Series,
        timestep_column: str,
        timestep_type: TimestepType,
        years: list[int],
    ) -> pd.DataFrame | None:
        """Sums the values of each row (the index without the time steps) over
        the time steps of each year, weighted by the time step duration.

        Equivalent to unstacking the time steps and summing the time step columns
        of each year with ``skipna=False``, i.e., a row that has no value for a
        time step of a year is NaN in that year. Works directly on the index
        codes, without building the (rows x time steps) frame.

        :param series: The values, with a MultiIndex that contains the time steps.
        :param timestep_column: The name of the time step level.
        :param timestep_type: The type of the time steps (operational or storage).
        :param years: The year time steps to sum over.
        :return: The (rows x years) totals, sorted by the rows, or None if the
            time steps of the years overlap or repeat, in which case the caller
            must unstack the time steps instead.
        """
        index = cast(pd.MultiIndex, series.index)
        ts_pos = list(index.names).index(timestep_column)
        row_positions = [i for i in range(index.nlevels) if i != ts_pos]
        codes = [np.asarray(level_codes) for level_codes in index.codes]
        row_dims = [len(index.levels[i]) for i in row_positions]
        if (
            not row_positions
            or any((level_codes < 0).any() for level_codes in codes)
            or math.prod(row_dims) >= 2**62
        ):
            return None

        ts_level = index.levels[ts_pos]
        year_of_ts = np.full(len(ts_level), -1, dtype=np.int64)
        n_ts_per_year = np.empty(len(years), dtype=np.int64)
        for year_pos, year in enumerate(years):
            time_steps = self._get_time_steps(timestep_type, int(year))
            if time_steps.duplicated().any():
                return None
            ts_positions = ts_level.get_indexer(pd.Index(time_steps))
            # time steps without any value make the year NaN for every row
            ts_positions = ts_positions[ts_positions >= 0]
            if (year_of_ts[ts_positions] >= 0).any():
                return None
            year_of_ts[ts_positions] = year_pos
            n_ts_per_year[year_pos] = len(time_steps)
        duration_of_ts = (
            self._get_timestep_duration(timestep_type)
            .reindex(ts_level)
            .to_numpy(dtype=float)
        )

        row_keys = np.ravel_multi_index([codes[i] for i in row_positions], row_dims)
        row_ids, unique_row_keys = pd.factorize(row_keys, sort=True)
        ts_codes = codes[ts_pos]
        year_of_value = year_of_ts[ts_codes]
        in_years = year_of_value >= 0
        bins = row_ids[in_years] * len(years) + year_of_value[in_years]
        n_bins = len(unique_row_keys) * len(years)
        weighted_values = (
            series.to_numpy(dtype=float)[in_years] * duration_of_ts[ts_codes[in_years]]
        )
        sums = np.bincount(bins, weights=weighted_values, minlength=n_bins)
        counts = np.bincount(bins, minlength=n_bins)
        totals = np.where(
            counts == np.tile(n_ts_per_year, len(unique_row_keys)), sums, np.nan
        )

        row_codes = np.unravel_index(unique_row_keys, row_dims)
        row_names = [index.names[i] for i in row_positions]
        if len(row_positions) == 1:
            row_index: pd.Index = index.levels[row_positions[0]].take(row_codes[0])
            row_index.name = row_names[0]
        else:
            row_index = pd.MultiIndex(
                # the pandas stubs do not accept Index levels or numpy codes
                levels=cast(Any, [index.levels[i] for i in row_positions]),
                codes=cast(Any, row_codes),
                names=row_names,
            ).remove_unused_levels()
        return pd.DataFrame(
            totals.reshape(len(unique_row_keys), len(years)),
            index=row_index,
            columns=pd.Index(years),
        ).sort_index()

    def get_dual(
        self,
        component_name: str,
        year: int | None = None,
        discount_to_first_step: bool = True,
        keep_raw: bool = False,
        index: Index | None = None,
    ) -> pd.DataFrame | pd.Series | None:
        """Calculates the dual values of a component for a specific scenario.

        :param component_name: Name of the component.
        :param year: Filter the results by a given year.
        :param discount_to_first_step: Whether to discount the dual values
            to the first step.
        :param keep_raw: Keep the raw values of the rolling horizon optimization.
        :param index: Slicing index of the resulting dataframe.
        :return: Dual values of the component.
            Returns None if the duals were not saved for this scenario.
        """
        if not self.solver.save_duals:
            logger.warning("Duals were not saved for this scenario.")
            return None

        return self.get_full_ts(
            component_name,
            year=year,
            discount_to_first_step=discount_to_first_step,
            keep_raw=keep_raw,
            index=index,
        )

    def get_unit(
        self,
        component_name: str,
        convert_to_yearly_unit: bool,
    ) -> pd.Series | str | None:
        """Method that returns the unit of a component given its name and index.

        :param component_name: The name of the component.
        :param convert_to_yearly_unit: Whether to convert to yearly unit.
        :return: The unit of the component.
            Returns None if the component does not have a unit.
        """
        if component_name == "objective":
            if self.analysis.objective not in OBJECTIVE_FUNCTION_MAP:
                raise ValueError(
                    f"Invalid objective function {self.analysis.objective}"
                )
            component_name = OBJECTIVE_FUNCTION_MAP[self.analysis.objective]

        component_type = self.component_map.find_type(component_name)
        with pd.HDFStore(
            self.component_path / component_type.get_units_file_name(), mode="r"
        ) as store:
            if f"/{component_name}" not in store.keys():
                return None
            series = pd.read_hdf(store, component_name)
        assert isinstance(
            series, pd.Series
        ), f"Component {component_name} is not a series, but a {type(series)}."

        _, timestep_type = TimestepType.from_index_names(
            self.get_index_names(component_name)
        )
        unit_map = {
            unit: self._convert_to_pint_unit(
                unit, timestep_type, convert_to_yearly_unit
            )
            for unit in cast("pd.Series[str]", series.unique())
        }
        series = series.map(unit_map)
        series = series.sort_index()
        if series.size == 1 and series.index.name is None:
            return series.iloc[0]
        else:
            return self._rename_index(series)

    def get_doc(self, component_name: str) -> str | None:
        """Method that returns the docstring of a component given its name.

        :param component_name: The name of the component.
        :return: The docstring of the component.
        """
        component_type = self.component_map.find_type(component_name)
        doc_file = self.component_path / DOCS_FILENAME_MAP[component_type]
        with open(doc_file, "r") as f:
            docs = cast(dict[str, str], json.load(f))

        if component_name not in docs:
            return None

        doc = docs[component_name]
        if ";" in doc and ":" in doc:
            doc = "\n".join(v.replace(":", ": ") for v in doc.split(";"))
        return doc

    def get_index_names(self, component_name: str) -> list[str]:
        """Method that returns the index names of a component given its name."""
        component_type = self.component_map.find_type(component_name)
        file_path = self.component_path / component_type.get_file_name()
        store = NetCDF4DataStore.open(str(file_path), mode="r")
        try:
            return [
                _strip_dim_suffix(str(dim))
                for dim in store.ds.variables[component_name].dimensions
            ]
        finally:
            store.close()

    def _read_json_file(
        self,
        file_name: Path,
        obj_constr: type[T],
        model_constr: Callable[..., T] | None = None,
    ) -> T:
        """Reads a JSON file and returns an object of the specified type.

        :param file_name: The path to the JSON file.
        :param obj_constr: The constructor of the object to be created.
        :param model_constr: Optional constructor for the pydantic model.
            If provided, it will be used to create the object from the JSON data.
        :return: An object of the specified type.
        """
        if not file_name.exists():
            logger.warning(f"{file_name.name} does not exist for scenario {self.name}.")
            return obj_constr()

        with open(file_name, "r") as f:
            if model_constr is not None:
                return model_constr(**json.load(f))
            return obj_constr(**json.load(f))

    def _read_ureg(self) -> UnitRegistry:  # pyright:ignore[reportMissingTypeArgument]
        """Reads the unit definitions from the unit_definitions.txt file
        and returns a UnitRegistry from the pint library.

        :return: A pint.UnitRegistry object.
        """
        ureg: UnitRegistry = UnitRegistry(on_redefinition="ignore")
        unit_path = self.path / "unit_definitions.txt"
        if unit_path.exists():
            ureg.load_definitions(unit_path)  # pyright:ignore[reportUnusedCallResult]
        return ureg

    def _solution_version(self) -> int:
        """Load the version of the solution.
        The order in versions is important as the highest version should be checked
        last {v1,v2,...}.

        :param scenario: The scenario for which the version should be checked.

        :return: The version of the solution.
        """
        version_string = self.analysis.zen_garden_version
        if version_string is None:
            return 0
        for k, v in reversed(VERSION_MAP.items()):
            if self._compare_versions(v, version_string) <= 0:
                return k
        return 0

    def _compare_versions(self, version1: str, version2: str) -> int:
        """Compare two version strings.

        The comparison is done by checking version1 and version2.
        Each version is a string of *.*.* format, where the number of positions is
        arbitrary.

        :param version1: The first version.
        :param version2: The second version.

        :return: An integer that can be used in a comparison like this:
            if compare_versions(version1, version2) < 0:
                # version1 is less than version2
            elif compare_versions(version1, version2) > 0:
                # version1 is greater than version2
            else:
                # version1 is equal to version2
        """
        v1 = version1.replace("v", "").split(".")
        v2 = version2.replace("v", "").split(".")
        for i, j in zip(v1, v2, strict=False):
            if int(i) > int(j):
                return 1
            elif int(i) < int(j):
                return -1
        return 0

    def _convert_ts2year(self, df: FrameOrSeries) -> FrameOrSeries:
        """Converts the yearly ts column to the corresponding year."""
        if isinstance(df, pd.Series):
            year_index = df.index
        else:
            year_index = df.columns
        assert pd.api.types.is_any_real_numeric_dtype(year_index), (
            f"DataFrame columns must be numeric to convert to year, not "
            f"{year_index.to_list()}."
        )
        ry = self.system.reference_year
        del_y = self.system.interval_between_years
        years = pd.Index(
            [ry + int(i) * del_y for i in year_index], name=year_index.name
        )
        # with copy-on-write, set_axis does not copy the values
        return df.set_axis(years, axis=0 if isinstance(df, pd.Series) else 1)

    def _convert_year2ts(self, year: int) -> int:
        """Converts the year to the corresponding time step."""
        assert isinstance(year, int), f"Year must be an integer, not {type(year)}."
        ry = self.system.reference_year
        del_y = self.system.interval_between_years
        all_years = [ry + i * del_y for i in range(self.system.optimized_years)]
        if year in all_years:
            ts = (year - ry) // del_y
        elif year <= self.analysis.earliest_year_of_data and year in range(
            self.system.optimized_years
        ):
            warnings.warn(
                (
                    f"Selecting the yearly time steps ({year}) instead of the "
                    f"actual year ({ry + del_y * year}) is deprecated. Please use "
                    "the actual year."
                ),
                DeprecationWarning,
                stacklevel=2,
            )
            ts = year
        else:
            raise KeyError(f"Year {year} not in optimized years {all_years}.")
        return ts

    def _rename_index(self, df: FrameOrSeries) -> FrameOrSeries:
        """Renames the index of the dataframe."""
        if isinstance(df, pd.Series) and df.index.name == "scalar":
            return df.reset_index(drop=True)
        map = self.analysis.header_data_inputs
        renamed_index = [
            map[str(idx)] if idx in map.keys() else idx for idx in df.index.names
        ]
        # with copy-on-write, set_axis does not copy the (possibly huge) values
        return df.set_axis(df.index.set_names(renamed_index), axis=0)

    def _combine_dataseries(
        self,
        series_dict: dict[int, pd.Series],
        timestep_column: str | None,
        timestep_type: TimestepType | None,
    ) -> pd.Series:
        """Method that combines the values when a solution is created without
        perfect foresight given a component, a scenario and a dictionary
        containing the name of the MF-data (Format: "MF_{year}").
        """
        series_to_concat: list[pd.Series] = []
        optimized_years = sorted(series_dict.keys())

        for i, year in enumerate(optimized_years):
            decision_horizon = tuple(
                range(year, optimized_years[i + 1])
                if i < len(optimized_years) - 1
                else [year]
            )

            current_mf = series_dict[year]
            if current_mf.empty:
                continue

            if timestep_type is None:
                series_to_concat.append(current_mf)
                break
            elif timestep_type is TimestepType.yearly:
                year_series = current_mf[
                    current_mf.index.get_level_values("set_years").isin(
                        decision_horizon
                    )
                ]
                series_to_concat.append(year_series)
            else:
                assert timestep_column is not None
                time_steps = self._get_timesteps_of_years(
                    timestep_type, decision_horizon
                )
                year_series = current_mf[
                    current_mf.index.get_level_values(timestep_column).isin(time_steps)
                ]
                series_to_concat.append(year_series)

        if len(series_to_concat) == 0:
            return pd.Series(dtype=float)
        return pd.concat(series_to_concat)

    def _concatenate_raw_series(self, series_dict: dict[int, pd.Series]) -> pd.Series:
        """Concatenate the raw values when a solution is created
        without perfect foresight given a component, a scenario and a
        dictionary containing the name of the MF-data (Format: "MF_{year}").
        The raw values are not combined, i.e., the data is kept for all the
        foresight steps.
        """
        if not series_dict:
            raise ValueError("series_dict must not be empty")

        index_names = next(iter(series_dict.values())).index.names
        series = pd.concat(series_dict, names=["mf", *index_names])
        return series.sort_index(level="mf")

    def _convert_to_pint_unit(
        self,
        u: str,
        timestep_type: TimestepType | None,
        convert_to_yearly_unit: bool,
    ) -> str:
        """Converts a string to a pint unit.

        :param u: The unit string.
        :param component_name: The name of the component.
        :param convert_to_yearly_unit: Whether to convert to yearly unit.
        :return: The pint unit string.
        """
        try:
            quantity = self.ureg.parse_expression(u)
            if convert_to_yearly_unit and timestep_type is TimestepType.operational:
                quantity = quantity * self.ureg.h
            return f"{quantity.units:~D}"

        # if the unit is not in the pint registry, change the string manually
        # (normally when the unit_definition.txt is not saved)
        # TODO: fix cases like conversion_factor,
        #       which returns an object and not a string
        except Exception:
            if convert_to_yearly_unit and timestep_type is TimestepType.operational:
                if u.endswith(" / hour"):
                    return u.replace(" / hour", "")
                return f"{u} * hour"
            return u

    def _annuity(self, discount_to_first_step: bool = True) -> pd.Series:
        """Discounts the duals.

        Args:
            discount_to_first_step: apply annuity to first year of interval or
                entire interval

        Returns:
            annuity of the duals
        """
        system = self.system
        discount_rate = cast(float, self.get_values("discount_rate").squeeze())

        years = list(range(0, self.system.optimized_years))
        annuity = pd.Series(index=years, dtype=float)
        optimized_years = self._get_optimized_years()

        for year in years:
            # closest year in optimized years that is smaller than year
            start_year = [y for y in optimized_years if y <= year][-1]
            interval_between_years = system.interval_between_years
            interval_between_years_this_year = (
                self.system.interval_between_years if year != years[-1] else 1
            )

            if discount_to_first_step:
                annuity[year] = interval_between_years_this_year * (
                    (1 / (1 + discount_rate))
                    ** (interval_between_years * (year - start_year))
                )
            else:
                annuity[year] = sum(
                    (
                        (1 / (1 + discount_rate))
                        ** (
                            interval_between_years * (year - start_year)
                            + _intermediate_time_step
                        )
                    )
                    for _intermediate_time_step in range(
                        0, interval_between_years_this_year
                    )
                )
        return annuity

    def _get_timesteps_of_years(
        self, timestep_type: TimestepType, years: tuple[int, ...]
    ) -> set[int]:
        """Method that returns the timesteps of the scenario for a given year.

        :param timestep_type: The type of the timestep.
        :param years: The years for which the timesteps should be returned.
        :return: A list of timesteps.
        """
        assert timestep_type is not TimestepType.yearly

        if timestep_type is TimestepType.storage:
            time_step_yearly = self.time_steps.time_steps_year2storage
        elif timestep_type is TimestepType.operational:
            time_step_yearly = self.time_steps.time_steps_year2operation
        return set(
            itertools.chain.from_iterable(time_step_yearly[str(year)] for year in years)
        )

    def _get_sequence_time_steps(self, timestep_type: TimestepType) -> pd.Series:
        """Method that returns the sequence time steps of a scenario.

        Args:
            scenario
            timestep_type
        """
        if timestep_type is TimestepType.operational:
            ans = self.time_steps.operation
        elif timestep_type is TimestepType.storage:
            ans = self.time_steps.storage
        elif timestep_type is TimestepType.yearly:
            ans = self.time_steps.yearly
        return pd.Series(ans)

    def _get_optimized_years(self) -> list[int]:
        """Method that returns the years for which the solution was optimized.
        Raises an exception if it's the solution is in an old format.
        """
        return self.time_steps.optimized_time_steps

    def _get_timestep_duration(self, timestep_type: TimestepType) -> pd.Series:
        """The timestep duration is stored as any other component, the only thing
        is to define the correct name depending on the component timestep type.
        """
        if timestep_type is TimestepType.operational:
            raw_data = self.time_steps.time_steps_operation_duration
        else:
            raw_data = self.time_steps.time_steps_storage_duration
        ans = pd.Series(raw_data)
        ans.index = ans.index.astype(int)
        return ans.astype(int)

    def _get_time_steps_storage_level_startend_year(self) -> dict[int, int]:
        """Return time steps that define the start and end of the storage level.

        :param scenario: scenario name.
        """
        ans = self.time_steps.time_steps_storage_level_startend_year
        return {int(k): int(v) for k, v in ans.items()}

    def _get_time_steps(self, timestep_type: TimestepType, year: int) -> pd.Series:
        """THe timesteps are stored in a file HDF-File called
        dict_all_sequence_time_steps saved for each scenario. The name of the
        dataframe depends on the timestep type.
        """
        if timestep_type is TimestepType.operational:
            ans = self.time_steps.time_steps_year2operation
        else:
            ans = self.time_steps.time_steps_year2storage
        return pd.Series(ans[str(year)])
