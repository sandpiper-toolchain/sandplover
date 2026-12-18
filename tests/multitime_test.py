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

    def test_unsupported_features_raise(self, multi_time_file):
        with pytest.warns(UserWarning):
            cube = DataCube(multi_time_file)
        with pytest.raises(NotImplementedError, match="Planform"):
            cube.register_planform("p", Planform(idx=0))
        with pytest.raises(NotImplementedError, match="Section"):
            cube.register_section("s", StrikeSection(distance_idx=1))
        with pytest.raises(NotImplementedError, match="Stratigraphy"):
            cube.stratigraphy_from("eta")
        with pytest.raises(NotImplementedError, match="StratigraphyCube"):
            StratigraphyCube.from_DataCube(cube, "eta", dz=0.1)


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
