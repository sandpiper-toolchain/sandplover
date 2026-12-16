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

## 3. Data model

### 3.1 Canonical layout (follows sandsuet)

One dataset, top-level variables share the spatial dims, and each temporal cadence has its own time dimension with a same-named coordinate variable:

```
dims:  time_topo (24), time_img (1440), y, x
coords: time_topo, time_img, y, x           # all in the same absolute units
vars:  eta(time_topo, y, x), rgb(time_img, y, x)
aux/   sea_level(time_topo)                  # optional, time-only
```

Sibling groups each carrying their own `time` are not the spec's model (spec 1a-c: the top level holds the essential variables; groups hold auxiliary data). They should produce a clear error, not "no coordinates".

### 3.2 Variable-to-time-axis map

At load, compute `cube.time_axes`: an ordered mapping of temporal dimension name to its coordinate (1-D, monotonically increasing), and `cube.variable_time_axis`: variable name to the temporal dimension it uses. A dimension is temporal if it is dim 0 of a variable, per spec 4 (time is the first dimension). Spatial dims (dim1, dim2) must be identical across all 3D top-level variables, and this is validated.

### 3.3 Primary time axis

The cube has one primary time axis. It drives `cube.t`, `cube.T`, `cube["time"]`, the `Planform`/`Section` defaults and stratigraphy, exactly as today.

- Constructor argument `time_axis=None`.
- Default resolution: the axis of the stratigraphy variable if `stratigraphy_from` is given; otherwise the first temporal dimension found in dataset order.
- With a single time axis, behavior is identical to today (the common case, so no user-visible change).

Setting `time_axis` to a dimension name selects another axis as primary.

## 4. Behavior changes

### 4.1 Instantiation (phase 1, satisfies #219)
Issue a `UserWarning` when variables sharing a dimension role have different shapes or coordinates, naming the variables and dimensions, stating that multiple time axes are experimental/partially supported. The warning applies to file, DataTree and dict inputs. The dict-input case (silently wrong today) becomes a warning in phase 1 and is handled properly in phase 2. Docs get an "Experimental: multiple time axes" note.

### 4.2 Loading (phase 2)
- `NetCDFIO.connect()` stops counting coordinates. It identifies dimensions from the 3D variables, finds the temporal dims, and records the map from 3.2.
- Sibling-group-with-own-time layouts raise a specific error that explains the sandsuet layout.
- `DictionaryIO` validates all DataArrays against the spatial reference and builds the same map instead of silently using the first array.
- `cube[var]` returns the variable on its own time axis (no reindexing).

### 4.3 Selecting by time (phase 3)
- `Planform(cube, t=...)`/`idx=...`: `t` is resolved per variable to the nearest sample on that variable's axis. The match is accepted only if `|t_found - t| <= tolerance`. Default tolerance: half the local sample spacing of that axis; override with `tolerance=`. Out of tolerance: raise by default, or `NaN`-fill/warn with an option (to decide).
- `idx=` refers to the primary axis. Selecting by index for another axis requires `variable_idx`/axis-qualified selection (API to decide).
- `Section` slices each variable on its own time axis. Multi-variable plotting aligns by absolute time, not by index.
- `cube["time"]` stays the primary axis. A new accessor, `cube.time_of(var)`, returns a variable's own time coordinate.
- Stratigraphy keeps using one elevation variable and requires `prop` variables on that variable's axis, with a clear error otherwise.

### 4.4 Auxiliary time-only variables
Aux variables may have their own time dimension. They are exposed through `cube.aux` unchanged, and `cube.time_of` / nearest-time lookup work on them too.

## 5. Phasing

| Phase | Content | Done when |
|---|---|---|
| 0 | This spec; align with maintainers | Agreed |
| 1 | #219: warning on mismatched shapes at instantiation, docs note, tests | Warning issued for file/DataTree/dict; docs updated; tests assert warning text and non-warning for the single-axis case |
| 2 | Loader/model: fix the coordinate-count check, build the map, `time_axis=`, `time_of`, dict validation | Flat multi-time file and dict load with correct shapes; single-axis tests unchanged |
| 3 | Time-aware selection in `Planform`/`Section`, tolerance | Mixed-cadence planform returns each variable at its nearest time |
| 4 | Optional: masks/mobility, plotting helpers, other time handling | As needed |

## 6. Risks and open questions

1. Out-of-tolerance handling in `Planform` (raise vs NaN vs warn).
2. API for index-based selection on a non-primary axis.
3. Time-only auxiliary variables with no matching top-level axis.
4. Overlap with in-flight work on `aux`/`auxdata`, which this design touches (`cube.aux`).
5. Consistency with `sandsuet-checker` so that the #219 warning and the checker agree on what is "compliant".
6. Test data: needs a small synthetic multi-cadence fixture and, ideally, a real sandsuet multi-cadence sample.

## 7. Testing plan

- Synthetic fixtures: flat multi-time file, dict, sibling-group file (error path), mismatched spatial dims (error), single-axis regression.
- Phase 1: warning text, no warning on single-axis data.
- Phase 3: nearest-time selection with and without tolerance violation.
