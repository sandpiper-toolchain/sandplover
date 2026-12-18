"""Tests for datasets with multiple (experimental) time dimensions.

These tests use small synthetic datasets so they do not depend on the sample
data downloads.
"""

import warnings

import netCDF4
import numpy as np
import pytest
import xarray as xr

from sandplover.cube import DataCube
from sandplover.cube import StratigraphyCube
from sandplover.io import DictionaryIO
from sandplover.io import NetCDFIO
from sandplover.plan import Planform
from sandplover.section import StrikeSection

NX, NY = 5, 4
X = np.arange(NX, dtype=float)
Y = np.arange(NY, dtype=float)
T_TOPO = np.array([0.0, 60.0, 120.0])
T_IMG = np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0])


def _da(times, tname, seed=0):
    rng = np.random.default_rng(seed)
    return xr.DataArray(
        rng.random((len(times), NY, NX)),
        dims=(tname, "y", "x"),
        coords={tname: times, "y": Y, "x": X},
    )


def _single_time_dataset():
    return xr.Dataset(
        {
            "eta": _da(T_TOPO, "time", 0),
            "velocity": _da(T_TOPO, "time", 1),
        }
    )


def _multi_time_dataset():
    return xr.Dataset(
        {
            "eta": _da(T_TOPO, "time_topo", 0),
            "rgb": _da(T_IMG, "time_img", 1),
        }
    )


@pytest.fixture
def single_time_file(tmp_path):
    p = tmp_path / "single.nc"
    _single_time_dataset().to_netcdf(p, engine="netcdf4")
    return str(p)


@pytest.fixture
def multi_time_file(tmp_path):
    p = tmp_path / "multi.nc"
    _multi_time_dataset().to_netcdf(p, engine="netcdf4")
    return str(p)


def _no_userwarning():
    warnings.simplefilter("error", UserWarning)


class TestSingleTimeBackwardCompatible:
    """The standard flat, single time axis case must be unchanged."""

    def test_netcdf_io_no_warning(self, single_time_file):
        with warnings.catch_warnings():
            _no_userwarning()
            nio = NetCDFIO(single_time_file)
        assert nio.dims == ["time", "y", "x"] or set(nio.dims) == {"time", "y", "x"}
        assert nio.time_dims == [nio.dims[0]]

    def test_cube_properties(self, single_time_file):
        with warnings.catch_warnings():
            _no_userwarning()
            cube = DataCube(single_time_file)
        assert cube.shape == (len(T_TOPO), NY, NX)
        np.testing.assert_array_equal(np.asarray(cube.t), T_TOPO)
        assert cube.time_dims == [cube.dataio.dims[0]]
        assert cube._time_axes_aligned is True
        assert cube["time"].shape == cube.shape

    def test_planform_and_section_still_work(self, single_time_file):
        cube = DataCube(single_time_file)
        cube.register_planform("p", Planform(idx=1))
        cube.register_section("s", StrikeSection(distance_idx=1))

    def test_dict_xarray_no_warning(self):
        with warnings.catch_warnings():
            _no_userwarning()
            cube = DataCube(
                {"eta": _da(T_TOPO, "time", 0), "velocity": _da(T_TOPO, "time", 1)}
            )
        assert cube.shape == (len(T_TOPO), NY, NX)
        assert cube._time_axes_aligned is True


class TestMultiTimeFile:
    def test_loads_with_experimental_warning(self, multi_time_file):
        with pytest.warns(UserWarning, match="EXPERIMENTAL"):
            cube = DataCube(multi_time_file)
        assert cube._time_axes_aligned is False
        assert cube.time_dims == ["time_topo", "time_img"]

    def test_union_time_axis(self, multi_time_file):
        with pytest.warns(UserWarning):
            cube = DataCube(multi_time_file)
        expected = np.union1d(T_TOPO, T_IMG)
        np.testing.assert_array_equal(np.asarray(cube.t), expected)
        assert cube.shape == (len(expected), NY, NX)
        assert cube["time"].shape == cube.shape
        assert cube.T.shape == cube.shape

    def test_variables_keep_their_own_time_axis(self, multi_time_file):
        with pytest.warns(UserWarning):
            cube = DataCube(multi_time_file)
        assert cube["eta"].shape == (len(T_TOPO), NY, NX)
        assert cube["rgb"].shape == (len(T_IMG), NY, NX)
        assert cube["eta"].dims[0] == "time_topo"
        assert cube["rgb"].dims[0] == "time_img"

    def test_xarray_selection_by_coordinate(self, multi_time_file):
        with pytest.warns(UserWarning):
            cube = DataCube(multi_time_file)
        img = cube["rgb"].sel(time_img=60.0)
        topo = cube["eta"].sel(time_topo=60.0)
        assert img.shape == topo.shape == (NY, NX)
        near = cube["rgb"].sel(time_img=65.0, method="nearest")
        np.testing.assert_array_equal(near.values, img.values)

    @pytest.mark.parametrize("n", [1, 2])
    def test_extra_noncoordinate_dims_ok(self, tmp_path, n):
        # an unrecognized auxiliary coordinate does not affect cube loading
        ds = _multi_time_dataset()
        ds["wl"] = xr.DataArray(
            np.arange(n * 4.0),
            dims=("time_wl",),
            coords={"time_wl": np.arange(n * 4.0)},
        )
        p = tmp_path / "wl.nc"
        ds.to_netcdf(p, engine="netcdf4")
        with pytest.warns(UserWarning, match="EXPERIMENTAL"):
            cube = DataCube(str(p))
        assert cube.time_dims == ["time_topo", "time_img"]
        assert cube["wl"].dims == ("time_wl",)


class TestMultiTimeSelection:
    """Coordinate-based selection on a cube with multiple time dimensions."""

    @pytest.fixture
    def cube(self, multi_time_file):
        with pytest.warns(UserWarning):
            return DataCube(multi_time_file)

    def test_time_dim_of(self, cube):
        assert cube.time_dim_of("eta") == "time_topo"
        assert cube.time_dim_of("rgb") == "time_img"
        assert cube.time_dim_of("time") == "time"
        assert cube.time_dim_of("nonexistent") is None

    def test_sel_time_uses_each_variables_axis(self, cube):
        eta = cube.sel_time("eta", 60.0)
        rgb = cube.sel_time("rgb", 60.0)
        assert eta.shape == rgb.shape == (NY, NX)
        assert eta["time_topo"].item() == 60.0
        assert rgb["time_img"].item() == 60.0

    def test_sel_time_nearest_and_tolerance(self, cube):
        assert cube.sel_time("eta", 70.0)["time_topo"].item() == 60.0
        with pytest.raises(KeyError):
            cube.sel_time("eta", 70.0, tolerance=5.0)
        with pytest.raises(KeyError):
            cube.sel_time("eta", 70.0, method=None)

    def test_sel_time_not_a_time_variable(self, tmp_path):
        ds = _multi_time_dataset()
        ds["mask"] = xr.DataArray(np.ones((NY, NX)), dims=("y", "x"))
        p = tmp_path / "with2d.nc"
        ds.to_netcdf(p, engine="netcdf4")
        with pytest.warns(UserWarning):
            cube = DataCube(str(p))
        with pytest.raises(ValueError, match="not defined along a time"):
            cube.sel_time("mask", 0.0)

    def test_planform_by_time_selects_per_variable(self, cube):
        plan = Planform(t=65.0)
        cube.register_planform("p", plan)
        eta = plan["eta"]
        rgb = plan["rgb"]
        # 65 -> nearest topo is 60; nearest image is 60 (80 is 15 away)
        assert eta["time_topo"].item() == 60.0
        assert rgb["time_img"].item() == 60.0
        assert eta.shape == rgb.shape == (NY, NX)

    def test_planform_time_zero(self, cube):
        # a time of exactly zero must not be mistaken for "not given"
        plan = Planform(t=0.0)
        cube.register_planform("p", plan)
        assert plan["eta"]["time_topo"].item() == 0.0
        assert plan["rgb"]["time_img"].item() == 0.0

    def test_planform_idx_is_position_on_union_axis(self, cube):
        union = np.asarray(cube.t)
        plan = Planform(idx=2)  # union[2] == 40: not a topography time
        cube.register_planform("p", plan)
        assert union[2] == 40.0
        assert plan["rgb"]["time_img"].item() == 40.0
        # nearest topography time to 40 is 60 (20 away) vs 0 (40 away)
        assert plan["eta"]["time_topo"].item() == 60.0

    def test_planform_tolerance(self, cube):
        plan = Planform(t=40.0, tolerance=10.0)
        cube.register_planform("p", plan)
        assert plan["rgb"]["time_img"].item() == 40.0
        with pytest.raises(KeyError):
            plan["eta"]

    def test_planform_values_match_direct_selection(self, cube):
        plan = Planform(t=120.0)
        cube.register_planform("p", plan)
        np.testing.assert_array_equal(
            plan["rgb"].values, cube["rgb"].sel(time_img=120.0).values
        )

    def test_section_each_variable_on_own_time_axis(self, cube):
        sec = StrikeSection(distance_idx=1)
        cube.register_section("s", sec)
        eta = sec["eta"]
        rgb = sec["rgb"]
        assert eta.dims == ("time_topo", "s")
        assert rgb.dims == ("time_img", "s")
        assert eta.shape == (len(T_TOPO), NX)
        assert rgb.shape == (len(T_IMG), NX)
        np.testing.assert_array_equal(eta["time_topo"].values, T_TOPO)
        np.testing.assert_array_equal(rgb["time_img"].values, T_IMG)

    def test_section_values_match_cube(self, cube):
        sec = StrikeSection(distance_idx=1)
        cube.register_section("s", sec)
        np.testing.assert_array_equal(sec["rgb"].values, cube["rgb"].values[:, 1, :])

    def test_planform_and_section_show(self, cube):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plan = Planform(t=60.0)
        cube.register_planform("p", plan)
        sec = StrikeSection(distance_idx=1)
        cube.register_section("s", sec)
        fig, ax = plt.subplots(1, 4)
        plan.show("eta", ax=ax[0])
        plan.show("rgb", ax=ax[1])
        sec.show("eta", ax=ax[2])
        sec.show("rgb", ax=ax[3])
        plt.close(fig)


class TestUnsupportedFileLayouts:
    def test_four_dimensional_variable(self, tmp_path):
        ds = xr.Dataset(
            {
                "v": xr.DataArray(
                    np.zeros((2, 3, NY, NX)),
                    dims=("time", "z", "y", "x"),
                    coords={
                        "time": [0.0, 1.0],
                        "z": [0.0, 1.0, 2.0],
                        "y": Y,
                        "x": X,
                    },
                )
            }
        )
        p = tmp_path / "four.nc"
        ds.to_netcdf(p, engine="netcdf4")
        with pytest.raises(NotImplementedError, match="4D"):
            NetCDFIO(str(p))

    def test_unaligned_spatial_dimensions(self, tmp_path):
        ds = xr.Dataset(
            {
                "eta": _da(T_TOPO, "time_topo"),
                "rgb": xr.DataArray(
                    np.zeros((len(T_IMG), 3, 3)),
                    dims=("time_img", "y2", "x2"),
                    coords={
                        "time_img": T_IMG,
                        "y2": np.arange(3.0),
                        "x2": np.arange(3.0),
                    },
                ),
            }
        )
        p = tmp_path / "unaligned.nc"
        ds.to_netcdf(p, engine="netcdf4")
        with pytest.raises(NotImplementedError, match="spatial dimensions"):
            NetCDFIO(str(p))

    def test_data_only_in_child_groups_gives_helpful_error(self, tmp_path):
        tree = xr.DataTree.from_dict(
            {
                "/topo": _single_time_dataset(),
                "/img": xr.Dataset({"rgb": _da(T_IMG, "time", 2)}),
            }
        )
        p = tmp_path / "groups.nc"
        tree.to_netcdf(p, engine="netcdf4")
        with pytest.raises(NotImplementedError, match="top level"):
            NetCDFIO(str(p))

    def test_empty_file_still_not_implemented(self, tmp_path):
        p = tmp_path / "empty.nc"
        f = netCDF4.Dataset(p, "w", format="NETCDF4")
        f.createVariable("test", "f4")
        f.close()
        with pytest.raises(NotImplementedError, match="without any specified"):
            NetCDFIO(str(p))


class TestMultiTimeDictionary:
    def test_distinct_dim_names_load_with_warning(self):
        data = {
            "eta": _da(T_TOPO, "time_topo", 0),
            "rgb": _da(T_IMG, "time_img", 1),
        }
        with pytest.warns(UserWarning, match="EXPERIMENTAL"):
            cube = DataCube(data)
        assert cube.time_dims == ["time_topo", "time_img"]
        np.testing.assert_array_equal(np.asarray(cube.t), np.union1d(T_TOPO, T_IMG))
        assert cube["eta"].shape[0] == len(T_TOPO)
        assert cube["rgb"].shape[0] == len(T_IMG)

    def test_same_dim_name_different_coords_raises(self):
        # this used to silently take the first array as the time axis
        data = {
            "eta": _da(T_TOPO, "time", 0),
            "rgb": _da(T_IMG, "time", 1),
        }
        with pytest.raises(NotImplementedError, match="distinct time axis"):
            DictionaryIO(data)

    def test_unaligned_spatial_coords_raises(self):
        a = _da(T_TOPO, "time_topo", 0)
        b = _da(T_IMG, "time_img", 1).assign_coords(x=X + 100.0)
        with pytest.raises(NotImplementedError, match="Unaligned spatial"):
            DictionaryIO({"eta": a, "rgb": b})

    def test_unlabeled_arrays_with_different_shapes_raise(self):
        data = {"a": np.zeros((3, NY, NX)), "b": np.zeros((7, NY, NX))}
        with pytest.raises(NotImplementedError, match="different shapes"):
            DictionaryIO(data)


T_STRAT_TOPO = np.arange(0.0, 361.0, 60.0)
T_STRAT_IMG = np.arange(0.0, 361.0, 20.0)


def _strat_multi_dataset(t_img=T_STRAT_IMG):
    """Aggrading topography, plus an image variable whose value is its time."""
    eta = (
        0.5 * np.arange(len(T_STRAT_TOPO))[:, None, None]
        + 0.01 * np.arange(NY)[None, :, None]
        + 0.01 * np.arange(NX)[None, None, :]
    )
    return xr.Dataset(
        {
            "eta": xr.DataArray(
                eta,
                dims=("time_topo", "y", "x"),
                coords={"time_topo": T_STRAT_TOPO, "y": Y, "x": X},
            ),
            "rgb": xr.DataArray(
                np.broadcast_to(t_img[:, None, None], (len(t_img), NY, NX)).copy(),
                dims=("time_img", "y", "x"),
                coords={"time_img": t_img, "y": Y, "x": X},
            ),
        }
    )


@pytest.fixture
def strat_file(tmp_path):
    p = tmp_path / "strat.nc"
    _strat_multi_dataset().to_netcdf(p, engine="netcdf4")
    return str(p)


@pytest.fixture
def strat_datacube(strat_file):
    with pytest.warns(UserWarning):
        return DataCube(strat_file)


class TestMultiTimeStratigraphy:
    def test_stratigraphy_from_records_time_axis(self, strat_datacube):
        strat_datacube.stratigraphy_from("eta", dz=0.25)
        assert strat_datacube._knows_stratigraphy
        assert strat_datacube._strat_time_dim == "time_topo"
        np.testing.assert_array_equal(strat_datacube._strat_time, T_STRAT_TOPO)

    def test_stratigraphy_from_non_time_variable_raises(self, tmp_path):
        ds = _strat_multi_dataset()
        ds["mask"] = xr.DataArray(np.ones((NY, NX)), dims=("y", "x"))
        p = tmp_path / "m.nc"
        ds.to_netcdf(p, engine="netcdf4")
        with pytest.warns(UserWarning):
            cube = DataCube(str(p))
        with pytest.raises(ValueError, match="not defined along a time"):
            cube.stratigraphy_from("mask")

    def test_strat_cube_aligns_other_variable_by_time(self, strat_datacube):
        sc = StratigraphyCube.from_DataCube(strat_datacube, "eta", dz=0.25)
        t_strat = sc["time"].values
        rgb = sc["rgb"].values
        assert sc._time_axes_aligned  # everything is on the shared z axis
        assert np.isfinite(t_strat).any()
        # same voxels are filled, and rgb (whose value is its own acquisition
        # time) carries the same time as the preserved elevation voxel
        np.testing.assert_array_equal(np.isnan(rgb), np.isnan(t_strat))
        np.testing.assert_array_equal(rgb[~np.isnan(rgb)], t_strat[~np.isnan(t_strat)])

    def test_strat_cube_nearest_when_times_do_not_coincide(self, tmp_path):
        t_img = T_STRAT_IMG + 7.0  # no image time equals a topography time
        p = tmp_path / "off.nc"
        _strat_multi_dataset(t_img).to_netcdf(p, engine="netcdf4")
        with pytest.warns(UserWarning):
            cube = DataCube(str(p))
        sc = StratigraphyCube.from_DataCube(cube, "eta", dz=0.25)
        t_strat = sc["time"].values
        ok = ~np.isnan(t_strat)
        nearest = t_img[np.abs(t_img[None, :] - t_strat[ok][:, None]).argmin(axis=1)]
        np.testing.assert_array_equal(sc["rgb"].values[ok], nearest)

    def test_strat_cube_tolerance(self, tmp_path):
        t_img = T_STRAT_IMG + 7.0
        p = tmp_path / "tol.nc"
        _strat_multi_dataset(t_img).to_netcdf(p, engine="netcdf4")
        with pytest.warns(UserWarning):
            cube = DataCube(str(p))
        sc = StratigraphyCube.from_DataCube(cube, "eta", dz=0.25, tolerance=3.0)
        assert np.isnan(sc["rgb"].values).all()
        assert np.isfinite(sc["eta"].values).any()

    def test_strat_cube_planform_and_section(self, strat_datacube):
        sc = StratigraphyCube.from_DataCube(strat_datacube, "eta", dz=0.25)
        sc.register_planform("p", Planform(idx=2))
        sc.register_section("s", StrikeSection(distance_idx=1))
        assert sc.planforms["p"]["rgb"].shape == (NY, NX)
        assert sc.sections["s"]["rgb"].shape == (sc.H, NX)

    def test_datacube_planform_knows_stratigraphy_only_on_strat_axis(
        self, strat_datacube
    ):
        strat_datacube.stratigraphy_from("eta", dz=0.25)
        plan = Planform(t=120.0)
        strat_datacube.register_planform("p", plan)
        assert plan["eta"].attrs["knows_stratigraphy"] is True
        assert plan["rgb"].attrs["knows_stratigraphy"] is False

    def test_datacube_section_strat_information(self, strat_datacube):
        strat_datacube.stratigraphy_from("eta", dz=0.25)
        sec = StrikeSection(distance_idx=1)
        strat_datacube.register_section("s", sec)
        assert sec["eta"].attrs["knows_stratigraphy"] is True
        assert sec["rgb"].attrs["knows_stratigraphy"] is False
        strata = sec.strata
        assert strata.dims == ("time_topo", "s")
        np.testing.assert_array_equal(strata["time_topo"].values, T_STRAT_TOPO)

    def test_datacube_section_show_with_stratigraphy(self, strat_datacube):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        strat_datacube.stratigraphy_from("eta", dz=0.25)
        sec = StrikeSection(distance_idx=1)
        strat_datacube.register_section("s", sec)
        fig, ax = plt.subplots(1, 2)
        sec.show("eta", data="preserved", ax=ax[0])
        sec.show("rgb", data="spacetime", ax=ax[1])
        plt.close(fig)


class TestStratigraphyWithNaNElevation:
    """Elevation data with NaN (masked/unmeasured cells) must not break the
    vertical coordinate determination."""

    def _cube(self, nan_col=True):
        t_topo = np.arange(0.0, 5.0)
        t_img = np.arange(0.5, 5.0, 1.0)
        y, x = np.arange(4.0), np.arange(6.0)
        rng = np.random.default_rng(0)
        eta = np.cumsum(rng.random((5, 4, 6)) * 0.01, axis=0)
        if nan_col:
            eta[:, 1, 0] = np.nan
        img = rng.random((5, 4, 6))
        return DataCube(
            {
                "eta": xr.DataArray(
                    eta,
                    dims=("time_topo", "y", "x"),
                    coords={"time_topo": t_topo, "y": y, "x": x},
                ),
                "img": xr.DataArray(
                    img,
                    dims=("time_img", "y", "x"),
                    coords={"time_img": t_img, "y": y, "x": x},
                ),
            }
        )

    def test_nan_elevation_multitime(self):
        with pytest.warns(UserWarning, match="EXPERIMENTAL"):
            cube = self._cube()
        sc = StratigraphyCube.from_DataCube(cube, "eta", dz=0.005)
        assert np.all(np.isfinite(sc.z))
        # the all-NaN column has no preserved voxels, other columns do
        assert not np.any(np.isfinite(sc["eta"].values[:, 1, 0]))
        assert np.any(np.isfinite(sc["eta"].values[:, 0, 1]))
        assert np.any(np.isfinite(sc["img"].values[:, 0, 1]))
