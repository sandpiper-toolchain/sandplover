# Design: datasets with multiple time axes

Status: draft for discussion. Nothing here is implemented. Baseline: upstream `develop` at `8b7c191`.
Related: sandplover issue #219 (warn on variables with different shapes in the same dimension), the *sandsuet* v1.0.0 specification.

## 1. Problem

Experimental and field datasets mix variables acquired at different cadences, for example overhead imagery every 60 s and lidar topography every 60 min. The *sandsuet* spec explicitly allows this: "Any number of coordinates can locate variables along the same data dimension" (spec 6a). Its footnote 6 says each sensor gets its own temporal dimension name and matching coordinate variable, all referencing the same absolute time.

sandplover assumes one time axis per cube. Loading such data currently fails or, worse, succeeds silently and wrongly.

### Observed behavior (upstream `develop`, 8b7c191)

| Input | Result today |
|---|---|
| Flat file: `eta(time_topo,x,y)`, `rgb(time_img,x,y)`; coords `time_topo, time_img, x, y` | `NotImplementedError: does not currently support 4D data` (`io.py`, `len(_coords_list) == 4`) |
| DataTree, sibling groups `/topo`, `/img`, each with own `time` | `NotImplementedError: ...without any specified coordinates...` (misleading; root has no coords) |
| Same, with `x`,`y` at root and `time` per group | Same misleading error |
| Dict of DataArrays: `eta` with 3 times, `rgb` with 7 | **No error.** Cube shape `(3,5,4)` from the first array; `cube["rgb"]` has 7 times, `cube.t` has 3 |

Root causes:
- `NetCDFIO.connect()` infers dimensionality by counting coordinates, not variable dimensions.
- `BaseCube._read_coords_dims_variables_from_dataio` takes the first three dims as `(dim0, dim1, dim2)` and builds one `_t`, one `_T`.
- `DictionaryIO.get_known_coords` takes dims from the first `xr.DataArray` and never checks the others.
- Consumers hard-code dim0: `Planform` (single nearest-index lookup on `cube.dim0_coords`, then `cube[var][idx, :, :]`), `Section` (`data[:, i, j]`), `strat.py` (`elev.ndim == 3`, `elev.shape == prop.shape`), and the special `cube["time"]`.

## 2. Goals and non-goals

Goals
- Load sandsuet-style datasets whose 3D variables use different temporal dimensions, from files, DataTrees and dicts.
- Keep every existing single-time-axis workflow unchanged.
- Select data at a requested time across variables with differing time axes, using nearest-time matching with an explicit tolerance.
- Support time-only auxiliary variables (e.g. sea level) on their own time axis.

Non-goals (this effort)
- True 4D variables (time, z, y, x). The 4-coordinate check is fixed to count variable dimensions, but 4D support stays out of scope.
- Different x/y grids per variable.
- Interpolation in time.
- Stratigraphy across mixed cadences (it stays tied to one elevation variable's axis).

## 3. Decisions from the maintainer discussion (17 Dec)

- **Same x/y, multiple time dimensions only.** Unaligned x/y and 4D variables raise `NotImplementedError`.
- **The cube still wraps the whole dataset and is always one cube.** Single-time behavior must not change.
- **`cube.t` is the union** (sorted, unique) of all time coordinates; `cube["time"]` and `T` follow it.
- **Use xarray for selection.** Users pass the time dimension name and value for each variable (`.sel`, `.isel`); sandplover does not track which unrecognized coordinate is "time".
- **No NaN scaffolding or reindexing** in the IO layer.
- **Unrecognized coordinates/auxiliary variables stay unrecognized.** Users slice them themselves.
- **Experimental is signaled by a `UserWarning` at load, docs, and a private `_time_axes_aligned` flag** on the cube.
- **Do not add the sandsuet checker to sandplover.** Link it from the docs instead.
- **Start with NetCDF files**; dicts of `DataArray`s with distinct time dimension names also work. Sibling groups with data only below the root get a clearer error.

## 4. Data model (Phase 0)

Canonical layout follows sandsuet: one dataset, top-level variables share `y`, `x`, each cadence has its own time dimension and coordinate (`time_topo`, `time_img`).

Dimension classification (`sandplover.io._classify_dims`) works on the *variables'* dimensions, not on the number of coordinates:

1. any variable with more than 3 dimensions: `NotImplementedError` (4D);
2. no 3D variable: `NotImplementedError`;
3. 3D variables with different spatial dimensions: `NotImplementedError`;
4. otherwise the distinct leading dimensions are the time dimensions. One means the standard case; more than one means the experimental case.

IO handlers (`NetCDFIO`, `DictionaryIO`) expose `time_dims`. `dims` keeps the first time dimension plus the two spatial dimensions. For dictionaries, two arrays that share a time dimension *name* but differ in coordinates raise (this used to be silent); unlabeled arrays with different shapes raise.

Cubes expose `time_dims`, keep `_time_axes_aligned`, and build `dim0_coords`/`t` as the union when not aligned. Variables are returned on their own time dimension, unchanged.

## 5. Phasing

| Phase | Content | Status |
|---|---|---|
| 0 | IO relaxation, validation, `NotImplementedError` for unsupported cases, union `t`, experimental warning and docs, guards on Planform/Section/stratigraphy | Implemented (PR 1 of the stack) |
| 1 | Coordinate-based selection (xarray `.sel`) in planforms and sections: `BaseCube.time_dim_of`, `BaseCube.sel_time`, `Planform(t=, method=, tolerance=)`, per-variable sections | Implemented (PR 2 of the stack) |
| 2 | Stratigraphy: `StratigraphyCube` aligns variables by time coordinate (xarray/pandas nearest indexer, `method`, `tolerance`); `DataCube` strat information only for variables on the strat time axis | Implemented (PR 3 of the stack) |

## 6. Open questions

1. Phase 1: which sandplover objects (`Planform`, `Section`, masks, mobility) get coordinate-based, per-variable time selection, and what is the default `method`/`tolerance` passed to xarray?
2. Whether `DataCube` should accept an `xr.DataTree` object directly (it takes a path, dict or cube today).
3. How `cube.shape` and `Planform(idx=...)` should be interpreted on the union axis once Phase 1 lands.
4. Whether the `StratigraphyCube`-from-`DataCube` path should align by coordinate (Phase 2) or require all participating variables on one time dimension.
5. A real multi-cadence sandsuet sample dataset for the docs and tests (current tests use small synthetic data).

## 7. Testing

Phase 0 tests live in `tests/multitime_test.py` and use synthetic data: single-axis backward compatibility (no warning, unchanged shapes, planforms and sections still work), flat multi-time files, dicts, and each unsupported layout (4D variable, unaligned x/y, data only in child groups, same-named time dimension with different coordinates, unlabeled arrays of different shape).
