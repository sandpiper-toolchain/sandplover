import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from sandplover.cube import DataCube
from sandplover.cube import StratigraphyCube
from sandplover.mask import ElevationMask
from sandplover.plan import Planform
from sandplover.sample_data.sample_data import _get_golf_path
from sandplover.sample_data.sample_data import golf_sandsuet
from sandplover.section import CircularSection
from sandplover.section import DipSection
from sandplover.section import PathSection
from sandplover.section import RadialSection
from sandplover.section import StrikeSection
from sandplover.utils import NoStratigraphyError

golf_path = _get_golf_path()


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def golf_cube():
    """Fresh DataCube from the golf_sandsuet dataset."""
    return golf_sandsuet()


@pytest.fixture(scope="class")
def nostrat_cube():
    """Class-scoped DataCube (no strat) with 'test' strike section registered."""
    cube = DataCube(golf_path)
    cube.register_section("test", StrikeSection(distance_idx=5))
    return cube


@pytest.fixture(scope="class")
def withstrat_cube():
    """Class-scoped DataCube with stratigraphy and 'test' strike section."""
    cube = golf_sandsuet()
    cube.stratigraphy_from("eta", dz=0.1)
    cube.register_section("test", StrikeSection(distance_idx=5))
    return cube


@pytest.fixture(scope="class")
def strat_cube_pair():
    """Class-scoped (DataCube, StratigraphyCube) pair with 'test' section on each."""
    golfcube = golf_sandsuet()
    sc8cube = StratigraphyCube.from_DataCube(golfcube, dz=0.1)
    golfcube.register_section("test", StrikeSection(distance_idx=5))
    sc8cube.register_section("test", StrikeSection(distance_idx=5))
    return golfcube, sc8cube


@pytest.fixture(scope="class")
def nostrat_dsv():
    """Class-scoped section variable (no strat) for TestSectionVariableNoStratigraphy."""
    cube = golf_sandsuet()
    cube.register_section("test", StrikeSection(distance_idx=5))
    return cube.sections["test"]["velocity"]


@pytest.fixture(scope="class")
def withstrat_dsv():
    """Class-scoped section variable (with strat) for TestSectionVariableWithStratigraphy."""
    cube = golf_sandsuet()
    cube.stratigraphy_from("eta", dz=0.1)
    cube.register_section("test", StrikeSection(distance_idx=5))
    return cube.sections["test"]["velocity"]


@pytest.fixture(scope="class")
def golf_elevation_mask():
    """Class-scoped ElevationMask from the golf dataset last timestep."""
    cube = golf_sandsuet()
    return ElevationMask(cube["eta"][-1], elevation_threshold=0)


@pytest.fixture(scope="class")
def golf_planform():
    """Class-scoped Planform (idx=-1) from the golf dataset."""
    cube = golf_sandsuet()
    return Planform(cube, idx=-1)


# Test the basics of each different section type


class TestStrikeSection:
    """Test the basic of the StrikeSection."""

    def test_StrikeSection_without_cube(self):
        ss = StrikeSection(distance_idx=5)
        assert ss.name is None
        assert ss._distance_idx is None
        assert ss._input_distance_idx == 5
        assert ss.shape is None
        assert ss._underlying is None
        assert ss._underlying_type is None
        assert ss.s is None
        assert np.all(ss.trace == np.array([[None, None]]))
        assert ss._dim1_idx is None
        assert ss._dim2_idx is None
        assert ss.variables is None
        with pytest.raises(AttributeError, match=r"No underlying data.*."):
            ss["velocity"]

    def test_StrikeSection_bad_cube(self):
        badcube = ["some", "list"]
        with pytest.raises(TypeError, match=r"Expected type is *."):
            _ = StrikeSection(badcube, distance_idx=12)
        with pytest.raises(TypeError, match=r"Expected type is *."):
            _ = StrikeSection(badcube, distance=1000)  # noqa: E501

    def test_StrikeSection_standalone_instantiation(self, golf_cube):
        sass = StrikeSection(golf_cube, distance_idx=12)
        assert sass.name == "strike"
        assert sass.distance_idx == 12
        assert sass._underlying == golf_cube
        assert sass.trace.shape == (golf_cube.shape[2], 2)
        assert len(sass.variables) > 0

    def test_StrikeSection_register_section_distance_idx(self, golf_cube):
        golf_cube.register_section("test", StrikeSection(distance_idx=5))
        assert golf_cube.sections["test"].name == "test"
        assert golf_cube.sections["test"]._input_distance is None
        assert golf_cube.sections["test"]._input_distance_idx == 5
        assert golf_cube.sections["test"]._input_length is None
        assert golf_cube.sections["test"]._distance_idx == 5
        assert golf_cube.sections["test"]._start_end == (0, golf_cube.shape[2] - 1)
        assert (
            golf_cube.sections["test"].length
            == golf_cube.dim2_coords[-1] + golf_cube.dim2_coords[1]
        )
        assert golf_cube.sections["test"].distance == golf_cube.dim1_coords[5]
        assert len(golf_cube.sections["test"].variables) > 0
        assert golf_cube.sections["test"]._underlying is golf_cube
        with pytest.warns(UserWarning, match=r"`.x` is a deprecated .*"):
            assert golf_cube.sections["test"].x == golf_cube.W
        with pytest.warns(UserWarning, match=r"`.y` is a deprecated .*"):
            assert golf_cube.sections["test"].y == 5
        # test that the name warning is raised
        with pytest.warns(UserWarning, match=r"`name` argument supplied .*"):
            golf_cube.register_section(
                "testname", StrikeSection(distance_idx=5, name="TESTING")
            )
        assert golf_cube.sections["testname"].name == "TESTING"
        _sect = golf_cube.register_section(
            "test", StrikeSection(distance_idx=5), return_section=True
        )
        assert isinstance(_sect, StrikeSection)

    def test_StrikeSection_register_section_distance(self, golf_cube):
        golf_cube.register_section("test", StrikeSection(distance=2000))
        assert golf_cube.sections["test"].name == "test"
        assert golf_cube.sections["test"]._input_distance == 2000
        assert golf_cube.sections["test"]._input_distance_idx is None
        assert golf_cube.sections["test"]._input_length is None
        assert golf_cube.sections["test"]._distance_idx > 0
        assert golf_cube.sections["test"].length == golf_cube.dim2_coords[-1]
        assert golf_cube.sections["test"].distance == 2000
        assert len(golf_cube.sections["test"].variables) > 0
        assert golf_cube.sections["test"]._underlying is golf_cube
        golf_cube.register_section(
            "lengthtest", StrikeSection(distance=2000, length=(2000, 5000))
        )
        assert golf_cube.sections["lengthtest"].name == "lengthtest"
        assert golf_cube.sections["lengthtest"]._input_distance == 2000
        assert golf_cube.sections["lengthtest"]._input_distance_idx is None
        assert golf_cube.sections["lengthtest"]._input_length == (2000, 5000)
        assert golf_cube.sections["lengthtest"]._distance_idx > 0
        assert golf_cube.sections["lengthtest"]._start_end == (2000, 5000)
        assert golf_cube.sections["lengthtest"].length == 3000
        assert golf_cube.sections["lengthtest"].distance == 2000

    def test_StrikeSection_register_section_either_distance_distance_idx(
        self, golf_cube
    ):
        with pytest.raises(ValueError, match=r"Must specify `distance` or .*"):
            golf_cube.register_section("test", StrikeSection())

    def test_StrikeSection_register_section_notboth_distance_distance_idx(
        self, golf_cube
    ):
        with pytest.raises(
            ValueError, match=r"Cannot specify both `distance` .*"
        ):  # noqa: E501
            golf_cube.register_section(
                "test", StrikeSection(distance=2000, distance_idx=2)
            )

    def test_StrikeSection_register_section_deprecated(self, golf_cube):
        with pytest.warns(UserWarning, match=r"Arguments `y` and `x` are .*"):
            golf_cube.register_section("warn", StrikeSection(y=5))
        # the section should still work though, so check on the attrs
        assert golf_cube.sections["warn"].name == "warn"
        assert golf_cube.sections["warn"]._input_distance is None
        assert golf_cube.sections["warn"]._input_distance_idx == 5
        assert golf_cube.sections["warn"]._input_length is None
        assert golf_cube.sections["warn"]._distance_idx == 5
        assert golf_cube.sections["warn"]._start_end == (0, golf_cube.shape[2] - 1)
        assert golf_cube.sections["warn"].distance == golf_cube.dim1_coords[5]
        assert len(golf_cube.sections["warn"].variables) > 0
        assert golf_cube.sections["warn"]._underlying is golf_cube
        # test for the error with spec deprecated and new
        with pytest.raises(
            ValueError, match=r"Cannot specify `distance`, .*"
        ):  # noqa: E501
            golf_cube.register_section(
                "fail", StrikeSection(y=2, distance=2000, distance_idx=2)
            )

    def test_StrikeSection_register_section_x_limits(self, golf_cube):
        golf_cube.register_section(
            "tuple", StrikeSection(distance_idx=5, length=(10, 110))
        )
        golf_cube.register_section(
            "list", StrikeSection(distance_idx=5, length=[20, 110])
        )
        assert len(golf_cube.sections) == 2
        assert golf_cube.sections["tuple"]._dim2_idx.shape[0] == 101
        assert golf_cube.sections["list"]._dim2_idx.shape[0] == 91
        assert np.all(golf_cube.sections["list"]._dim1_idx == 5)
        assert np.all(golf_cube.sections["tuple"]._dim1_idx == 5)


class TestParametrizedSectionTypes:
    """Parametrized tests for all section types: without_cube and bad_cube."""

    @pytest.mark.parametrize(
        "section_class,section_kwargs",
        [
            (StrikeSection, {"distance_idx": 5}),
            (DipSection, {"distance_idx": 5}),
            (
                PathSection,
                {
                    "path_idx": np.column_stack(
                        (np.arange(5, 65, 20), np.arange(60, 120, 20))
                    )
                },
            ),
            (CircularSection, {"radius_idx": 30}),
            (RadialSection, {}),
        ],
    )
    def test_section_without_cube(self, section_class, section_kwargs):
        """All section types should work without a cube (but with no data)."""
        sec = section_class(**section_kwargs)
        assert sec.name is None
        assert sec.shape is None
        assert sec._underlying is None
        assert sec._underlying_type is None
        assert sec.s is None
        assert np.all(sec.trace == np.array([[None, None]]))
        assert sec._dim1_idx is None
        assert sec._dim2_idx is None
        assert sec.variables is None
        with pytest.raises(AttributeError, match=r"No underlying data"):
            sec["velocity"]

    @pytest.mark.parametrize(
        "section_class,section_kwargs",
        [
            (StrikeSection, {"distance_idx": 12}),
            (DipSection, {"distance_idx": 12}),
            (
                PathSection,
                {
                    "path_idx": np.column_stack(
                        (np.arange(5, 65, 20), np.arange(60, 120, 20))
                    )
                },
            ),
            (CircularSection, {"radius_idx": 30}),
            (RadialSection, {"azimuth": 30}),
        ],
    )
    def test_section_bad_cube(self, section_class, section_kwargs):
        """All section types should raise TypeError when given a bad cube."""
        badcube = ["some", "list"]
        with pytest.raises(TypeError, match=r"Expected type is"):
            _ = section_class(badcube, **section_kwargs)


class TestPathSection:
    """Test the basic of the PathSection."""

    test_path = np.column_stack(
        (np.arange(5, 65, 20), np.arange(60, 120, 20))  # dim1 column
    )  # dim2 column
    test_path2 = np.array([[1000, 3000], [2000, 6500], [1000, 5500], [3000, 8000]])

    def test_standalone_instantiation(self, golf_cube):
        saps = PathSection(golf_cube, path_idx=self.test_path)
        assert saps.name == "path"
        assert saps._underlying == golf_cube
        assert saps.trace.shape[0] > 20
        assert saps.trace.shape[1] == 2
        assert len(saps.variables) > 0
        saps2 = PathSection(golf_cube, path=self.test_path2)
        assert saps2.name == "path"
        assert saps2._underlying == golf_cube
        assert saps2.trace.shape[0] > 20
        assert saps2.trace.shape[1] == 2
        assert len(saps2.variables) > 0
        with pytest.raises(ValueError, match=r"Cannot specify .*"):
            _ = PathSection(  # both arguments
                golf_cube, path_idx=self.test_path, path=self.test_path
            )
        with pytest.raises(ValueError, match=r"Must specify .*"):
            _ = PathSection(golf_cube)  # no arguments

    def test_register_section(self, golf_cube):
        golf_cube.stratigraphy_from("eta")
        golf_cube.register_section("test", PathSection(path_idx=self.test_path))
        assert golf_cube.sections["test"].name == "test"
        assert len(golf_cube.sections["test"].variables) > 0
        assert isinstance(golf_cube.sections["test"], PathSection)
        assert golf_cube.sections["test"].shape[0] > 20
        # test that the name warning is raised
        with pytest.warns(UserWarning, match=r"`name` argument supplied .*"):
            golf_cube.register_section(
                "test2", PathSection(path_idx=self.test_path, name="trial")
            )
        assert golf_cube.sections["test2"].name == "trial"
        _section = golf_cube.register_section(
            "test", PathSection(path_idx=self.test_path), return_section=True
        )
        assert isinstance(_section, PathSection)

    def test_return_path(self, golf_cube):
        # test that returned path and trace are the same
        saps = PathSection(golf_cube, path_idx=self.test_path)
        _t = saps.trace
        _p = saps.path
        assert np.all(_t == _p)

    def test_path_reduced_unique(self, golf_cube):
        # test a first case with a straight line
        xy = np.column_stack(
            (
                np.linspace(10, 90, num=4000, dtype=int),
                np.linspace(50, 150, num=4000, dtype=int),
            )
        )
        saps1 = PathSection(golf_cube, path_idx=xy)
        assert saps1.path.shape != xy.shape
        assert np.all(saps1.trace_idx == np.unique(xy, axis=0))

        # test a second case with small line to ensure non-unique removed
        saps2 = PathSection(
            golf_cube, path_idx=np.array([[50, 25], [50, 26], [50, 26], [50, 27]])
        )
        assert saps2.path.shape == (3, 2)


class TestCircularSection:
    """Test the basic of the CircularSection."""

    def test_standalone_instantiation(self, golf_cube):
        sacs = CircularSection(golf_cube, radius_idx=30)
        assert sacs.name == "circular"
        assert sacs._underlying == golf_cube
        assert sacs.trace.shape[0] == 85
        assert sacs._input_radius_idx == 30
        assert len(sacs.variables) > 0
        assert sacs._origin_idx[0] == golf_cube.aux["L0"]
        assert sacs.radius == 1500

        sacs2 = CircularSection(golf_cube, radius_idx=30, origin_idx=(0, 10))
        assert sacs2.name == "circular"
        assert sacs2._underlying == golf_cube
        assert sacs2.trace.shape[0] == 53
        assert len(sacs2.variables) > 0
        assert sacs2._origin_idx == (0, 10)

        sacs3 = CircularSection(golf_cube, radius=2500)
        assert sacs3.name == "circular"
        assert sacs3._underlying == golf_cube
        assert sacs3.trace.shape[0] == 143
        assert len(sacs3.variables) > 0
        assert sacs3._origin_idx == (int(golf_cube.aux["L0"]), golf_cube.shape[2] // 2)
        assert sacs3._radius_idx == 50
        assert sacs3.radius == 2500
        assert sacs3.radius == sacs3._radius

        sacs4 = CircularSection(golf_cube, origin=(1200, 1500))
        assert sacs4.name == "circular"
        assert sacs4._underlying == golf_cube
        assert sacs4.trace.shape[0] == 102
        assert len(sacs4.variables) > 0
        assert sacs4._origin_idx == (1200 // 50, 1500 // 50)  # 50 is dx
        assert sacs4._radius_idx == 50
        assert sacs4.radius == 2500
        assert sacs4.radius == sacs4._radius

    def test_standalone_instantiation_legacy_nometa(self, golf_cube):
        # modify the cube to drop the connection to metadata, emulating a
        # cube without metadata
        golf_cube._dataio._aux = None
        # test that it guesses the origin
        with pytest.warns(UserWarning, match=r"Trying to guess.*"):
            sacs = CircularSection(golf_cube, radius_idx=30)
        assert sacs.name == "circular"
        assert sacs._underlying == golf_cube
        assert sacs.trace.shape[0] == 85
        assert len(sacs.variables) > 0
        # test that it uses the origin
        sacs2 = CircularSection(golf_cube, radius_idx=30, origin_idx=(0, 10))
        assert sacs2.name == "circular"
        assert sacs2._underlying == golf_cube
        assert sacs2.trace.shape[0] == 53
        assert len(sacs2.variables) > 0
        assert sacs2._origin_idx == (0, 10)

    def test_standalone_instantiation_both_coord_idx_inputs(self, golf_cube):
        with pytest.raises(ValueError, match=r".*`radius` and `radius_idx`"):
            _ = CircularSection(golf_cube, radius=2500, radius_idx=30)
        with pytest.raises(ValueError, match=r".*`origin` and `origin_idx`"):
            _ = CircularSection(golf_cube, origin=(2500, 1500), origin_idx=(3, 100))

    def test_register_section(self, golf_cube):
        golf_cube.stratigraphy_from("eta")
        golf_cube.register_section("test", CircularSection(radius_idx=30))
        assert len(golf_cube.sections["test"].variables) > 0
        # test that the name warning is raised
        assert isinstance(golf_cube.sections["test"], CircularSection)
        with pytest.warns(UserWarning):
            golf_cube.register_section(
                "test2", CircularSection(radius_idx=31, name="diff")
            )
        assert golf_cube.sections["test2"].name == "diff"
        golf_cube.register_section("test3", CircularSection())
        assert golf_cube.sections["test3"]._radius_idx == golf_cube.shape[1] // 2
        _section = golf_cube.register_section(
            "test3", CircularSection(), return_section=True
        )
        assert isinstance(_section, CircularSection)

    def test_all_idx_reduced_unique(self, golf_cube):
        # we try this for a bunch of different radii
        radii_idx = [40, 23, 17, 33]
        for radius_idx in radii_idx:
            sacs = CircularSection(golf_cube, radius_idx=radius_idx)
            assert len(sacs.trace_idx) == len(np.unique(sacs.trace_idx, axis=0))


class TestRadialSection:
    """Test the basic of the RadialSection."""

    def test_standalone_instantiation(self, golf_cube):
        sars = RadialSection(golf_cube)
        assert sars.name == "radial"
        assert sars._underlying == golf_cube
        assert (
            sars.trace.shape[0] == golf_cube.shape[1] - golf_cube.aux["L0"]
        )  # 120 - L0 = 120 - 3
        assert len(sars.variables) > 0
        assert sars.azimuth == 90
        sars1 = RadialSection(golf_cube, azimuth=30)
        assert sars1.name == "radial"
        assert sars1._underlying == golf_cube
        assert sars1.trace.shape[0] == golf_cube.shape[1]
        assert len(sars1.variables) > 0
        assert sars1.azimuth == 30
        sars2_starty = 2
        sars2 = RadialSection(golf_cube, azimuth=103, origin_idx=(sars2_starty, 90))
        assert sars2.name == "radial"
        assert sars2._underlying == golf_cube
        assert sars2.trace.shape[0] == golf_cube.shape[1] - sars2_starty
        assert len(sars2.variables) > 0
        assert sars2.azimuth == 103
        assert sars2._origin_idx == (2, 90)
        sars3 = RadialSection(
            golf_cube, azimuth=178, origin_idx=(18, 143), length=30, name="diff"
        )
        assert sars3.name == "diff"
        assert sars3._underlying == golf_cube
        assert sars3.trace.shape[0] == 31
        assert len(sars3.variables) > 0
        assert sars3.azimuth == 178
        assert sars3._origin_idx == (18, 143)
        sars4 = RadialSection(golf_cube, azimuth=90, origin=(200, 5000), length=2000)
        assert sars4._underlying == golf_cube
        assert sars4.trace.shape[0] == 41  # 2000 // 50 = L // dx == 40
        assert sars4.azimuth == 90
        assert sars4._origin_idx == (4, golf_cube.W // 2)  # 5000 is center domain
        with pytest.raises(ValueError, match=r"Cannot specify .*"):
            _ = RadialSection(  # both arguments
                golf_cube, origin=(200, 5000), origin_idx=(2, 90)
            )

    def test_standalone_instantiation_withmeta(self, golf_cube):
        sars = RadialSection(golf_cube)
        assert sars._origin_idx[0] == golf_cube.aux["L0"]
        sars1 = RadialSection(golf_cube, azimuth=30)
        assert sars1._origin_idx[0] == golf_cube.aux["L0"]
        sars2 = RadialSection(golf_cube, azimuth=103, origin_idx=(90, 2))
        assert sars2._origin_idx == (90, 2)
        sars3 = RadialSection(
            golf_cube, azimuth=178, origin_idx=(18, 143), length=30, name="diff"
        )
        assert sars3.name == "diff"
        assert sars3._origin_idx == (18, 143)

    def test_register_section(self, golf_cube):
        golf_cube.register_section("test", RadialSection(azimuth=30))
        assert len(golf_cube.sections["test"].variables) > 0
        assert isinstance(golf_cube.sections["test"], RadialSection)
        # test that the name warning is raised
        with pytest.warns(UserWarning, match=r"`name` argument supplied .*"):
            golf_cube.register_section(
                "test2", RadialSection(azimuth=30, name="notthesame")
            )
        assert golf_cube.sections["test2"].name == "notthesame"
        _section = golf_cube.register_section(
            "test", RadialSection(azimuth=30), return_section=True
        )
        assert isinstance(_section, RadialSection)
        # with pytest.raises(ValueError):
        _section2 = golf_cube.register_section("test", RadialSection(azimuth=30))
        assert _section2 is None

    def test_autodetect_origin_0_aziumth(self, golf_cube):
        golf_cube.register_section("test", RadialSection(azimuth=0))
        _cshp, L0 = golf_cube.shape, float(golf_cube.aux["L0"])
        assert isinstance(golf_cube.sections["test"], RadialSection)
        assert golf_cube.sections["test"].trace.shape[0] == _cshp[2] // 2
        assert golf_cube.sections["test"]._dim2_idx[-1] == _cshp[2] - 1
        assert golf_cube.sections["test"]._dim1_idx[-1] == L0
        assert golf_cube.sections["test"]["velocity"].shape == (_cshp[0], _cshp[1])

    def test_autodetect_origin_180_aziumth(self, golf_cube):
        golf_cube.register_section("test", RadialSection(azimuth=180))
        _cshp, L0 = (golf_cube.shape, float(golf_cube.aux["L0"]))
        assert isinstance(golf_cube.sections["test"], RadialSection)
        assert (
            golf_cube.sections["test"].trace.shape[0] == (_cshp[2] // 2) + 1
        )  # inclusive left
        assert golf_cube.sections["test"]._dim2_idx[-1] == 0
        assert golf_cube.sections["test"]._dim1_idx[-1] == L0
        assert golf_cube.sections["test"]["velocity"].shape == (_cshp[0], _cshp[1] + 1)

    def test_autodetect_origin_90_aziumth(self, golf_cube):
        golf_cube.register_section("test", RadialSection(azimuth=90))
        _cshp, L0 = golf_cube.shape, float(golf_cube.aux["L0"])
        assert isinstance(golf_cube.sections["test"], RadialSection)
        assert golf_cube.sections["test"].trace.shape[0] == _cshp[1] - L0
        assert golf_cube.sections["test"]._dim2_idx[-1] == _cshp[2] // 2
        assert golf_cube.sections["test"]._dim1_idx[-1] == _cshp[1] - 1
        assert golf_cube.sections["test"]["velocity"].shape == (_cshp[0], _cshp[1] - L0)

    @pytest.mark.xfail(
        raises=AssertionError,
        strict=False,
        reason=(
            "Length mismatch for Ubuntu with python 3.8 and 3.10, "
            "but passing on other OS."
        ),
    )
    def test_autodetect_origin_45_aziumth(self, golf_cube):
        golf_cube.register_section("test2", RadialSection(azimuth=45))
        _cshp, L0 = golf_cube.shape, float(golf_cube.aux["L0"])

        assert isinstance(golf_cube.sections["test2"], RadialSection)
        assert golf_cube.sections["test2"].trace.shape[0] == _cshp[1] - L0
        assert golf_cube.sections["test2"]._dim2_idx[-1] == _cshp[2] - 1 - L0
        assert golf_cube.sections["test2"]._dim1_idx[-1] == _cshp[1] - 1
        assert golf_cube.sections["test2"]["velocity"].shape == (
            _cshp[0],
            _cshp[1] - L0,
        )

    def test_autodetect_origin_85_aziumth(self, golf_cube):
        golf_cube.register_section("test3", RadialSection(azimuth=85))
        _cshp, _ = golf_cube.shape, float(golf_cube.aux["L0"])
        assert isinstance(golf_cube.sections["test3"], RadialSection)
        assert golf_cube.sections["test3"].trace.shape[0] < _cshp[1]  # slight oblique
        assert (
            golf_cube.sections["test3"]._dim2_idx[-1] > _cshp[2] // 2
        )  # slight oblique
        assert (
            golf_cube.sections["test3"]._dim1_idx[-1] == _cshp[1] - 1
        )  # slight oblique
        assert golf_cube.sections["test3"]["velocity"].shape[0] == _cshp[0]

    def test_autodetect_origin_115_aziumth(self, golf_cube):
        golf_cube.register_section("test4", RadialSection(azimuth=115))
        _cshp, _ = golf_cube.shape, float(golf_cube.aux["L0"])
        assert isinstance(golf_cube.sections["test4"], RadialSection)
        assert golf_cube.sections["test4"].trace.shape[0] < _cshp[1]  # slight oblique
        assert (
            golf_cube.sections["test4"]._dim2_idx[-1] < _cshp[2] // 2
        )  # slight oblique
        assert (
            golf_cube.sections["test4"]._dim1_idx[-1] == _cshp[1] - 1
        )  # slight oblique
        assert golf_cube.sections["test4"]["velocity"].shape[0] == _cshp[0]

    def test_autodetect_origin_165_aziumth(self, golf_cube):
        golf_cube.register_section("test5", RadialSection(azimuth=165))
        _cshp, _ = golf_cube.shape, float(golf_cube.aux["L0"])
        assert isinstance(golf_cube.sections["test5"], RadialSection)
        assert golf_cube.sections["test5"].trace.shape[0] > _cshp[1]  # obtuse
        assert golf_cube.sections["test5"]._dim2_idx[-1] == 0
        assert golf_cube.sections["test5"]._dim2_idx[0] == _cshp[2] // 2
        assert golf_cube.sections["test5"]._dim1_idx[-1] < _cshp[1] // 2  # acute
        assert golf_cube.sections["test5"]["velocity"].shape[0] == _cshp[0]

    def test_autodetect_origin_OOB_aziumth(self, golf_cube):
        with pytest.raises(ValueError, match=r"Azimuth must be *."):
            golf_cube.register_section("testfail", RadialSection(azimuth=-10))
        with pytest.raises(ValueError, match=r"Azimuth must be *."):
            golf_cube.register_section("testfail", RadialSection(azimuth=190))

    def test_specify_origin_and_azimuth(self, golf_cube):
        golf_cube.register_section(
            "test", RadialSection(azimuth=145, origin_idx=(3, 20))
        )
        assert isinstance(golf_cube.sections["test"], RadialSection)
        assert golf_cube.sections["test"].trace.shape[0] == 21
        assert golf_cube.sections["test"]._dim2_idx[-1] == 0
        assert golf_cube.sections["test"]._dim2_idx[0] == 20
        assert golf_cube.sections["test"]._dim1_idx[0] == 3
        assert golf_cube.sections["test"]._dim1_idx[-1] > 3


class TestCubesWithManySections:
    # Class-level immutable data only; cube objects come from class-scoped fixture.
    test_path = np.array([[60, 120], [30, 40]])

    @pytest.fixture(scope="class", autouse=True)
    def setup_cubes(self, request):
        """Create the shared golfcube and sc8cube for all tests in this class."""
        golfcube = golf_sandsuet()
        sc8cube = StratigraphyCube.from_DataCube(golfcube, dz=0.1)
        request.cls.golfcube = golfcube
        request.cls.sc8cube = sc8cube

    def test_data_equivalence(self):
        assert self.golfcube.dataio is self.sc8cube.dataio
        assert np.all(self.golfcube.dataio["seconds"] == self.sc8cube.dataio["seconds"])
        assert np.all(
            self.golfcube.dataio["velocity"] == self.sc8cube.dataio["velocity"]
        )

    def test_register_multiple_strikes(self):
        self.golfcube.register_section("test1", StrikeSection(distance_idx=5))
        self.golfcube.register_section("test2", StrikeSection(distance_idx=5))
        self.golfcube.register_section("test3", StrikeSection(distance_idx=8))
        self.golfcube.register_section("test4", StrikeSection(distance_idx=10))
        assert not self.golfcube.sections["test1"] is self.golfcube.sections["test2"]
        assert np.all(
            self.golfcube.sections["test1"]["velocity"]
            == self.golfcube.sections["test2"]["velocity"]
        )
        assert not self.golfcube.sections["test1"] is self.golfcube.sections["test3"]
        assert not self.golfcube.sections["test1"] is self.golfcube.sections["test4"]
        assert not np.all(
            self.golfcube.sections["test1"]["velocity"]
            == self.golfcube.sections["test3"]["velocity"]
        )

    def test_register_strike_and_path(self):
        self.golfcube.register_section("test1", StrikeSection(distance_idx=5))
        self.golfcube.register_section("test1a", StrikeSection(distance_idx=5))
        self.golfcube.register_section("test2", PathSection(path=self.test_path))
        assert not self.golfcube.sections["test1"] is self.golfcube.sections["test2"]
        assert (
            self.golfcube.sections["test1"].trace.shape
            == self.golfcube.sections["test1a"].trace.shape
        )
        # create alias and verify differences
        t1, t2 = self.golfcube.sections["test1"], self.golfcube.sections["test2"]
        assert not (t1 is t2)

    @pytest.mark.skipif(sys.platform == "win32", reason="TCL install error common.")
    def test_show_trace_sections_multiple(self):
        self.golfcube.register_section("show_test1", StrikeSection(distance_idx=5))
        self.golfcube.register_section("show_test2", StrikeSection(distance_idx=50))
        fig, ax = plt.subplots(1, 2)
        self.golfcube.sections["show_test2"].show_trace("r--")
        self.golfcube.sections["show_test1"].show_trace("g--", ax=ax[0])
        plt.close()

    @pytest.mark.skipif(sys.platform == "win32", reason="TCL install error common.")
    def test_show_trace_autoscale_true(self):
        """show_trace(autoscale=True) allows the axis limits to update."""
        self.golfcube.register_section("show_autoscale", StrikeSection(distance_idx=5))
        fig, ax = plt.subplots()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        self.golfcube.sections["show_autoscale"].show_trace(
            "r--", ax=ax, autoscale=True
        )
        # limits should have expanded beyond the original (0, 1) box
        assert ax.get_xlim()[1] > 1 or ax.get_ylim()[1] > 1
        plt.close()

    def test_registered_variables_section(self):
        self.golfcube.register_section("test1", StrikeSection(distance_idx=5))
        # create and register synthetic 3D variable
        new_variable = xr.zeros_like(self.golfcube["eta"])
        self.golfcube.register_variable("new_var", new_variable)

        assert np.all(self.golfcube.sections["test1"]["new_var"] == 0)


# test the core functionality common to all section types, for different
# Cubes and strat
class TestSectionFromDataCubeNoStratigraphy:
    @pytest.mark.parametrize(
        "getitem_method",
        [
            ("explicit", lambda sec: sec.__getitem__("velocity")),
            ("implicit", lambda sec: sec["velocity"]),
        ],
    )
    def test_nostrat_getitem(self, nostrat_cube, getitem_method):
        """Test both explicit __getitem__ and implicit [] access."""
        _, accessor_func = getitem_method
        s = accessor_func(nostrat_cube.sections["test"])
        assert isinstance(s, xr.core.dataarray.DataArray)

    def test_nostrat_getitem_bad_variable(self, nostrat_cube):
        with pytest.raises(AttributeError):
            nostrat_cube.sections["test"]["badvariablename"]
        sass = StrikeSection(distance_idx=5)
        with pytest.raises(AttributeError, match=r"No underlying data connected.*."):
            sass["velocity"]
        # make a good section, then switch to invalidcube inside section
        temp_golfcube_nostrat = DataCube(golf_path)
        temp_golfcube_nostrat.register_section("test", StrikeSection(distance_idx=5))
        temp_golfcube_nostrat.sections["test"]._underlying = "badvalue!"
        with pytest.raises(TypeError):
            _ = temp_golfcube_nostrat.sections["test"].__getitem__("velocity")
        with pytest.raises(TypeError):
            temp_golfcube_nostrat.sections["test"]["velocity"]

    def test_nostrat_not_knows_stratigraphy(self, nostrat_cube):
        assert (
            nostrat_cube.sections["test"]["velocity"].strat._knows_stratigraphy is False
        )
        assert (
            nostrat_cube.sections["test"]["velocity"].strat.knows_stratigraphy is False
        )

    def test_nostrat_nostratigraphyinfo(self, nostrat_cube):
        with pytest.raises(NoStratigraphyError):
            _ = nostrat_cube.sections["test"]["velocity"].strat.as_stratigraphy()
        with pytest.raises(NoStratigraphyError):
            _ = nostrat_cube.sections["test"]["velocity"].strat.as_preserved()

    def test_nostrat_SectionVariable_basic_math_comparisons(self, nostrat_cube):
        s1 = nostrat_cube.sections["test"]["velocity"]
        s2 = nostrat_cube.sections["test"]["depth"]
        s3 = np.absolute(nostrat_cube.sections["test"]["eta"])
        assert np.all(s1 + s1 == s1 * 2)
        assert not np.any((s2 - np.random.rand(*s2.shape)) == s2)
        assert np.all(s3 + s3 > s3)
        assert type(s3) is xr.core.dataarray.DataArray

    def test_nostrat_trace(self, nostrat_cube):
        assert isinstance(nostrat_cube.sections["test"].trace, np.ndarray)

    def test_nostrat_s(self, nostrat_cube):
        _s = nostrat_cube.sections["test"].s
        assert isinstance(_s, xr.core.dataarray.DataArray)
        assert np.all(_s.data[1:] > _s.data[:-1])  # monotonic increase

    def test_nostrat_z(self, nostrat_cube):
        _z = nostrat_cube.sections["test"].z
        assert isinstance(_z, xr.core.dataarray.DataArray)
        assert np.all(_z.data[1:] > _z.data[:-1])  # monotonic increase

    def test_nostrat_variables(self, nostrat_cube):
        _v = nostrat_cube.sections["test"].variables
        assert len(_v) > 0
        assert isinstance(_v, list)


@pytest.mark.skipif(sys.platform == "win32", reason="TCL install error common.")
class TestSectionFromDataCubeNoStratigraphyPlotting:
    """same as above class, but all "show" related tests"""

    def test_nostrat_show_shaded_spacetime(self, nostrat_cube):
        nostrat_cube.sections["test"].show("time", style="shaded", data="spacetime")

    def test_nostrat_show_shaded_spacetime_specific_ax(self, nostrat_cube):
        fig, ax = plt.subplots()
        nostrat_cube.sections["test"].show(
            "time", style="shaded", data="spacetime", ax=ax
        )

    def test_nostrat_show_shaded_spacetime_no_cube(self):
        sass = StrikeSection(distance_idx=5)
        with pytest.raises(AttributeError, match=r"No underlying data connected.*."):
            sass.show("time", style="shaded", data="spacetime")

    def test_nostrat_show_shaded_aspreserved(self, nostrat_cube):
        with pytest.raises(NoStratigraphyError):
            nostrat_cube.sections["test"].show("time", style="shaded", data="preserved")

    def test_nostrat_show_shaded_asstratigraphy(self, nostrat_cube):
        with pytest.raises(NoStratigraphyError):
            nostrat_cube.sections["test"].show(
                "time", style="shaded", data="stratigraphy"
            )

    def test_nostrat_show_lines_spacetime(self, nostrat_cube):
        nostrat_cube.sections["test"].show("time", style="lines", data="spacetime")

    def test_nostrat_show_lines_aspreserved(self, nostrat_cube):
        with pytest.raises(NoStratigraphyError):
            nostrat_cube.sections["test"].show("time", style="lines", data="preserved")

    def test_nostrat_show_lines_asstratigraphy(self, nostrat_cube):
        with pytest.raises(NoStratigraphyError):
            nostrat_cube.sections["test"].show(
                "time", style="lines", data="stratigraphy"
            )

    def test_nostrat_show_bad_style(self, nostrat_cube):
        with pytest.raises(ValueError, match=r'Bad style argument: "somethinginvalid"'):
            nostrat_cube.sections["test"].show(
                "time", style="somethinginvalid", data="spacetime", label=True
            )

    def test_nostrat_show_bad_variable(self, nostrat_cube):
        with pytest.raises(AttributeError):
            nostrat_cube.sections["test"].show("badvariablename")

    def test_nostrat_show_label_true(self, nostrat_cube):
        # no assertions, just functionality test
        nostrat_cube.sections["test"].show("time", label=True)

    def test_nostrat_show_label_given(self, nostrat_cube):
        # no assertions, just functionality test
        nostrat_cube.sections["test"].show("time", label="TESTLABEL!")


class TestSectionFromDataCubeWithStratigraphy:
    @pytest.mark.parametrize(
        "getitem_method",
        [
            ("explicit", lambda sec: sec.__getitem__("velocity")),
            ("implicit", lambda sec: sec["velocity"]),
        ],
    )
    def test_withstrat_getitem(self, withstrat_cube, getitem_method):
        """Test both explicit __getitem__ and implicit [] access."""
        _, accessor_func = getitem_method
        s = accessor_func(withstrat_cube.sections["test"])
        assert isinstance(s, xr.core.dataarray.DataArray)

    def test_withstrat_getitem_bad_variable(self, withstrat_cube):
        with pytest.raises(AttributeError):
            withstrat_cube.sections["test"]["badvariablename"]

    def test_withstrat_getitem_broken_cube(self, withstrat_cube):
        sass = StrikeSection(distance_idx=5)
        with pytest.raises(AttributeError, match=r"No underlying data connected.*."):
            sass["velocity"]
        # make a good section, then switch to invalidcube inside section
        temp_golfcube = DataCube(golf_path)
        temp_golfcube.register_section("test", StrikeSection(distance_idx=5))
        temp_golfcube.sections["test"]._underlying = "badvalue!"
        with pytest.raises(TypeError):
            _ = temp_golfcube.sections["test"].__getitem__("velocity")
        with pytest.raises(TypeError):
            temp_golfcube.sections["test"]["velocity"]

    def test_withstrat_knows_stratigraphy(self, withstrat_cube):
        assert (
            withstrat_cube.sections["test"]["velocity"].strat._knows_stratigraphy
            is True
        )
        assert (
            withstrat_cube.sections["test"]["velocity"].strat.knows_stratigraphy is True
        )

    def test_withstrat_trace(self, withstrat_cube):
        assert isinstance(withstrat_cube.sections["test"].trace, np.ndarray)

    def test_withstrat_s(self, withstrat_cube):
        _s = withstrat_cube.sections["test"].s
        assert isinstance(_s, xr.core.dataarray.DataArray)
        assert np.all(_s.data[1:] > _s.data[:-1])  # monotonic increase

    def test_withstrat_z(self, withstrat_cube):
        _z = withstrat_cube.sections["test"].z
        assert isinstance(_z, xr.core.dataarray.DataArray)
        assert np.all(_z.data[1:] > _z.data[:-1])  # monotonic increase

    def test_withstrat_variables(self, withstrat_cube):
        _v = withstrat_cube.sections["test"].variables
        assert len(_v) > 0
        assert isinstance(_v, list)

    def test_withstrat_registered_StrikeSection_attributes(self, withstrat_cube):
        assert np.all(withstrat_cube.sections["test"].trace_idx[:, 0] == 5)
        assert withstrat_cube.sections["test"].s.size == withstrat_cube.shape[2]
        assert len(withstrat_cube.sections["test"].variables) > 0
        assert withstrat_cube.sections["test"].distance_idx == 5

    def test_withstrat_SectionVariable_basic_math(self, withstrat_cube):
        s1 = withstrat_cube.sections["test"]["velocity"]
        assert np.all(s1 + s1 == s1 * 2)

    def test_withstrat_strat_attr_mesh_components(self, withstrat_cube):
        sa = withstrat_cube.sections["test"]["velocity"].strat.strat_attr
        assert "strata" in sa
        assert "psvd_idx" in sa
        assert "psvd_flld" in sa
        assert "x0" in sa
        assert "x1" in sa
        assert "s" in sa
        assert "s_sp" in sa
        assert "z_sp" in sa

    def test_withstrat_strat_attr_shapes(self, withstrat_cube):
        sa = withstrat_cube.sections["test"]["velocity"].strat.strat_attr
        assert sa["x0"].shape == (101, withstrat_cube.shape[2])
        assert sa["x1"].shape == (101, withstrat_cube.shape[2])
        assert sa["s"].shape == (withstrat_cube.shape[2],)
        assert sa["s_sp"].shape == sa["z_sp"].shape

    def test_withstrat_section_strata_property(self, withstrat_cube):
        """Section.strata returns a DataArray of stratal surfaces (happy path)."""
        strata = withstrat_cube.sections["test"].strata
        assert isinstance(strata, xr.core.dataarray.DataArray)
        # shape is (n_timesteps, n_along_section)
        assert strata.ndim == 2
        assert strata.shape[1] == withstrat_cube.shape[2]

    def test_withstrat_section_strat_attr_property(self, withstrat_cube):
        """Section.strat_attr returns a MeshStratigraphyAttributes object directly."""
        from sandplover.strat import MeshStratigraphyAttributes

        sa = withstrat_cube.sections["test"].strat_attr
        assert isinstance(sa, MeshStratigraphyAttributes)
        assert hasattr(sa, "strata")
        assert hasattr(sa, "psvd_idx")

    def test_nostrat_section_strata_raises(self, nostrat_cube):
        """Section.strata raises NoStratigraphyError when cube has no stratigraphy."""
        with pytest.raises(NoStratigraphyError):
            _ = nostrat_cube.sections["test"].strata

    def test_nostrat_section_strat_attr_raises(self, nostrat_cube):
        """Section.strat_attr raises NoStratigraphyError when cube has no stratigraphy."""
        with pytest.raises(NoStratigraphyError):
            _ = nostrat_cube.sections["test"].strat_attr


@pytest.mark.skipif(sys.platform == "win32", reason="TCL install error common.")
class TestSectionFromDataCubeWithStratigraphyPlotting:
    """same as above class, but all "show" related tests"""

    def test_withstrat_show_shaded_spacetime(self, withstrat_cube):
        withstrat_cube.sections["test"].show("time", style="shaded", data="spacetime")

    def test_withstrat_show_shaded_spacetime_specific_ax(self, withstrat_cube):
        fig, ax = plt.subplots()
        withstrat_cube.sections["test"].show(
            "time", style="shaded", data="spacetime", ax=ax
        )

    def test_withstrat_show_shaded_spacetime_no_cube(self):
        sass = StrikeSection(distance_idx=5)
        with pytest.raises(AttributeError, match=r"No underlying data connected.*."):
            sass.show("time", style="shaded", data="spacetime")

    def test_withstrat_show_shaded_aspreserved(self, withstrat_cube):
        withstrat_cube.sections["test"].show("time", style="shaded", data="preserved")

    def test_withstrat_show_shaded_asstratigraphy(self, withstrat_cube):
        withstrat_cube.sections["test"].show(
            "time", style="shaded", data="stratigraphy"
        )

    def test_withstrat_show_lines_spacetime(self, withstrat_cube):
        withstrat_cube.sections["test"].show("time", style="lines", data="spacetime")

    def test_withstrat_show_lines_aspreserved(self, withstrat_cube):
        withstrat_cube.sections["test"].show("time", style="lines", data="preserved")

    def test_withstrat_show_lines_asstratigraphy(self, withstrat_cube):
        withstrat_cube.sections["test"].show("time", style="lines", data="stratigraphy")

    def test_withstrat_show_bad_style(self, withstrat_cube):
        with pytest.raises(ValueError, match=r'Bad style argument: "somethinginvalid"'):
            withstrat_cube.sections["test"].show(
                "time", style="somethinginvalid", data="spacetime", label=True
            )

    def test_withstrat_show_bad_variable(self, withstrat_cube):
        with pytest.raises(AttributeError):
            withstrat_cube.sections["test"].show("badvariablename")

    def test_withstrat_show_label_true(self, withstrat_cube):
        # no assertions, just functionality test
        withstrat_cube.sections["test"].show("time", label=True)

    def test_withstrat_show_label_given(self, withstrat_cube):
        # no assertions, just functionality test
        withstrat_cube.sections["test"].show("time", label="TESTLABEL!")

    def test_withstrat_show_no_args_uses_first_variable(self, withstrat_cube):
        """show() with no positional args defaults to the first available variable."""
        # should not raise; uses variables[0] internally
        withstrat_cube.sections["test"].show()

    def test_withstrat_show_too_many_args_raises(self, withstrat_cube):
        with pytest.raises(ValueError, match=r"Zero or one positional argument"):
            withstrat_cube.sections["test"].show("time", "extra")


class TestSectionFromStratigraphyCube:
    @pytest.mark.parametrize(
        "getitem_method",
        [
            ("explicit", lambda sec: sec.__getitem__("velocity")),
            ("implicit", lambda sec: sec["velocity"]),
        ],
    )
    def test_strat_getitem(self, strat_cube_pair, getitem_method):
        """Test both explicit __getitem__ and implicit [] access on StratigraphyCube."""
        _, sc8cube = strat_cube_pair
        _, accessor_func = getitem_method
        s = accessor_func(sc8cube.sections["test"])
        assert isinstance(s, xr.core.dataarray.DataArray)

    def test_strat_getitem_bad_variable(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        with pytest.raises(AttributeError):
            sc8cube.sections["test"]["badvariablename"]

    def test_strat_getitem_broken_cube(self, strat_cube_pair):
        sass = StrikeSection(distance_idx=5)
        with pytest.raises(AttributeError, match=r"No underlying data connected.*."):
            sass["velocity"]
        # make a good section, then switch to invalidcube inside section
        temp_golfcube = DataCube(golf_path)
        temp_golfcube.register_section("test", StrikeSection(distance_idx=5))
        temp_golfcube.sections["test"]._underlying = "badvalue!"
        with pytest.raises(TypeError):
            _ = temp_golfcube.sections["test"].__getitem__("velocity")
        with pytest.raises(TypeError):
            temp_golfcube.sections["test"]["velocity"]

    def test_nonequal_sections(self, strat_cube_pair):
        golfcube, sc8cube = strat_cube_pair
        assert not golfcube.sections["test"] is sc8cube.sections["test"]

    def test_trace(self, strat_cube_pair):
        golfcube, sc8cube = strat_cube_pair
        assert isinstance(golfcube.sections["test"].trace, np.ndarray)
        assert isinstance(sc8cube.sections["test"].trace, np.ndarray)

    def test_idx_trace(self, strat_cube_pair):
        golfcube, sc8cube = strat_cube_pair
        assert isinstance(golfcube.sections["test"].trace_idx, np.ndarray)
        assert isinstance(sc8cube.sections["test"].trace_idx, np.ndarray)

    def test_s(self, strat_cube_pair):
        golfcube, sc8cube = strat_cube_pair
        assert isinstance(golfcube.sections["test"].s, xr.core.dataarray.DataArray)
        assert isinstance(sc8cube.sections["test"].s, xr.core.dataarray.DataArray)

    def test_z(self, strat_cube_pair):
        golfcube, sc8cube = strat_cube_pair
        assert isinstance(golfcube.sections["test"].z, xr.core.dataarray.DataArray)
        assert isinstance(sc8cube.sections["test"].z, xr.core.dataarray.DataArray)

    def test_variables(self, strat_cube_pair):
        golfcube, sc8cube = strat_cube_pair
        assert isinstance(golfcube.sections["test"].variables, list)
        assert isinstance(sc8cube.sections["test"].variables, list)


@pytest.mark.skipif(sys.platform == "win32", reason="TCL install error common.")
class TestSectionFromStratigraphyCube_SHOW:
    """same as above class, but all "show" related tests"""

    def test_strat_show_noargs(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        sc8cube.sections["test"].show("time")

    def test_strat_show_shaded_spacetime(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        with pytest.raises(AttributeError, match=r'No "spacetime" or "preserved"*.'):
            sc8cube.sections["test"].show("time", style="shaded", data="spacetime")

    def test_strat_show_shaded_spacetime_no_cube(self):
        sass = StrikeSection(distance_idx=5)
        with pytest.raises(AttributeError, match=r"No underlying data connected.*."):
            sass.show("time", style="shaded", data="spacetime")

    def test_strat_show_shaded_aspreserved(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        with pytest.raises(AttributeError, match=r'No "spacetime" or "preserved"*.'):
            sc8cube.sections["test"].show("time", style="shaded", data="preserved")

    def test_strat_show_shaded_asstratigraphy(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        sc8cube.sections["test"].show("time", style="shaded", data="stratigraphy")

    def test_strat_show_shaded_asstratigraphy_specific_ax(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        fig, ax = plt.subplots()
        sc8cube.sections["test"].show(
            "time", style="shaded", data="stratigraphy", ax=ax
        )

    def test_strat_show_lines_spacetime(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        with pytest.raises(AttributeError, match=r'No "spacetime" or "preserved"*.'):
            sc8cube.sections["test"].show("time", style="lines", data="spacetime")

    def test_strat_show_lines_aspreserved(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        with pytest.raises(AttributeError, match=r'No "spacetime" or "preserved"*.'):
            sc8cube.sections["test"].show("time", style="lines", data="preserved")

    def test_strat_show_lines_asstratigraphy(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        # reason='not yet decided best way to implement'
        with pytest.raises(NotImplementedError):
            sc8cube.sections["test"].show("time", style="lines", data="stratigraphy")

    def test_strat_show_bad_style(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        with pytest.raises(ValueError, match=r'Bad style argument: "somethinginvalid"'):
            sc8cube.sections["test"].show(
                "time", style="somethinginvalid", data="spacetime", label=True
            )

    def test_strat_show_bad_variable(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        with pytest.raises(AttributeError):
            sc8cube.sections["test"].show("badvariablename")

    def test_strat_show_label_true(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        # no assertions, just functionality test
        sc8cube.sections["test"].show("time", label=True)

    def test_strat_show_label_given(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        # no assertions, just functionality test
        sc8cube.sections["test"].show("time", label="TESTLABEL!")


class TestSectionVariableNoStratigraphy:
    def test_dsv_view_from(self, nostrat_dsv):
        _arr = nostrat_dsv + 5  # takes a view from
        assert not (_arr is nostrat_dsv)
        _arr2 = _arr - 5
        assert np.all(_arr2 == pytest.approx(nostrat_dsv.values, abs=1e-6))

    def test_dsv_knows_stratigraphy(self, nostrat_dsv):
        assert nostrat_dsv.strat._knows_stratigraphy is False
        assert nostrat_dsv.strat.knows_stratigraphy is False

    def test_dsv__check_knows_stratigraphy(self, nostrat_dsv):
        with pytest.raises(NoStratigraphyError):
            nostrat_dsv.strat._check_knows_stratigraphy()

    def test_dsv_as_preserved(self, nostrat_dsv):
        with pytest.raises(NoStratigraphyError):
            nostrat_dsv.strat.as_preserved()

    def test_dsv_as_stratigraphy(self, nostrat_dsv):
        with pytest.raises(NoStratigraphyError):
            nostrat_dsv.strat.as_stratigraphy()


class TestSectionVariableWithStratigraphy:
    def test_dsv_knows_stratigraphy(self, withstrat_dsv):
        assert withstrat_dsv.strat._knows_stratigraphy is True
        assert withstrat_dsv.strat.knows_stratigraphy is True

    def test_dsv__check_knows_stratigraphy(self, withstrat_dsv):
        assert withstrat_dsv.strat._check_knows_stratigraphy()

    def test_dsv_as_preserved(self, withstrat_dsv):
        _arr = withstrat_dsv.strat.as_preserved()
        assert _arr.shape == withstrat_dsv.shape
        assert isinstance(_arr, xr.core.dataarray.DataArray)

    def test_dsv_as_stratigraphy(self, withstrat_dsv):
        _arr = withstrat_dsv.strat.as_stratigraphy()
        assert _arr.shape == (
            np.max(withstrat_dsv.strat.strat_attr["z_sp"]) + 1,
            withstrat_dsv.shape[1],
        )


class TestSectionVariableStratigraphyCube:
    def test_ssv_view_from(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        stratcube_ssv = sc8cube.sections["test"]["velocity"]
        _arr = stratcube_ssv + 5  # takes a view from
        assert not (_arr is stratcube_ssv)
        assert np.all(np.isnan(_arr) == np.isnan(stratcube_ssv))
        _arr2 = _arr - 5
        assert np.all(
            _arr2.data[~np.isnan(_arr2)].flatten()
            == pytest.approx(stratcube_ssv.data[~np.isnan(stratcube_ssv)].flatten())
        )

    def test_ssv_knows_spacetime(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        stratcube_ssv = sc8cube.sections["test"]["velocity"]
        assert stratcube_ssv.strat._knows_spacetime is False
        assert stratcube_ssv.strat.knows_spacetime is False
        assert (
            stratcube_ssv.strat.knows_spacetime == stratcube_ssv.strat._knows_spacetime
        )

    def test_ssv__check_knows_spacetime(self, strat_cube_pair):
        _, sc8cube = strat_cube_pair
        stratcube_ssv = sc8cube.sections["test"]["velocity"]
        with pytest.raises(AttributeError, match=r'No "spacetime" or "preserved"*.'):
            stratcube_ssv.strat._check_knows_spacetime()


class TestDipSection:
    """Test the basic of the DipSection."""

    def test_DipSection_standalone_instantiation(self, golf_cube):
        sass = DipSection(golf_cube, distance_idx=120)
        assert sass.name == "dip"
        assert sass.distance_idx == 120
        with pytest.warns(UserWarning, match=r"`.x` is a deprecated .*"):
            assert sass.x == 120
        assert sass._underlying is golf_cube
        assert sass.trace.shape == (golf_cube.shape[1], 2)
        assert len(sass.variables) > 0
        sass = DipSection(golf_cube, distance_idx=12, name="named")
        assert sass.name == "named"
        with pytest.warns(UserWarning, match=r"`.x` is a deprecated .*"):
            assert sass.x == 12

    def test_DipSection_register_section_distance_idx(self, golf_cube):
        golf_cube.register_section("test", DipSection(distance_idx=150))
        assert golf_cube.sections["test"].name == "test"
        assert len(golf_cube.sections["test"].variables) > 0
        assert golf_cube.sections["test"]._underlying is golf_cube
        with pytest.warns(UserWarning, match=r"`.x` is a deprecated .*"):
            assert golf_cube.sections["test"].x == 150
        with pytest.warns(UserWarning, match=r"`.y` is a deprecated .*"):
            assert golf_cube.sections["test"].y == golf_cube.L
        # test that the name warning is raised when creating
        with pytest.warns(UserWarning, match=r"`name` argument supplied .*"):
            golf_cube.register_section(
                "testname", DipSection(distance_idx=150, name="TESTING")
            )
        assert golf_cube.sections["testname"].name == "TESTING"
        _sect = golf_cube.register_section(
            "test", DipSection(distance_idx=150), return_section=True
        )
        assert isinstance(_sect, DipSection)

    def test_DipSection_register_section_distance(self, golf_cube):
        golf_cube.register_section("test", DipSection(distance=4000))
        assert golf_cube.sections["test"].name == "test"
        assert golf_cube.sections["test"]._input_distance == 4000
        assert golf_cube.sections["test"]._input_distance_idx is None
        assert golf_cube.sections["test"]._input_length is None
        assert golf_cube.sections["test"]._distance_idx > 0
        assert (
            golf_cube.sections["test"].length
            == golf_cube.dim1_coords[-1] + golf_cube.dim1_coords[1]
        )
        assert golf_cube.sections["test"].distance == 4000
        assert len(golf_cube.sections["test"].variables) > 0
        assert golf_cube.sections["test"]._underlying is golf_cube
        with pytest.warns(UserWarning, match=r"`.x` is a deprecated .*"):
            assert (
                golf_cube.sections["test"].x == golf_cube.sections["test"]._distance_idx
            )
        golf_cube.register_section(
            "lengthtest", DipSection(distance=7000, length=(500, 2000))
        )
        assert golf_cube.sections["lengthtest"].name == "lengthtest"
        assert golf_cube.sections["lengthtest"]._input_distance == 7000
        assert golf_cube.sections["lengthtest"]._input_distance_idx is None
        assert golf_cube.sections["lengthtest"]._input_length == (500, 2000)
        assert golf_cube.sections["lengthtest"]._distance_idx > 0
        assert golf_cube.sections["lengthtest"].length == pytest.approx(1500, 50)
        assert golf_cube.sections["lengthtest"].distance == 7000

    def test_DipSection_register_section_notboth_distance_distance_idx(self, golf_cube):
        with pytest.raises(
            ValueError, match=r"Cannot specify both `distance` .*"
        ):  # noqa: E501
            golf_cube.register_section(
                "test", DipSection(distance=2000, distance_idx=2)
            )

    def test_DipSection_register_section_either_distance_distance_idx(self, golf_cube):
        with pytest.raises(ValueError, match=r"Must specify `distance` or .*"):
            golf_cube.register_section("test", DipSection())

    def test_DipSection_register_section_deprecated(self, golf_cube):
        with pytest.warns(UserWarning, match=r"Arguments `y` and `x` are .*"):
            golf_cube.register_section("warn", DipSection(x=5))
        # the section should still work though, so check on the attrs
        assert golf_cube.sections["warn"].name == "warn"
        assert golf_cube.sections["warn"]._input_distance is None
        assert golf_cube.sections["warn"]._input_distance_idx == 5
        assert golf_cube.sections["warn"]._input_length is None
        assert golf_cube.sections["warn"]._distance_idx == 5
        assert golf_cube.sections["warn"].length == (
            golf_cube.dim1_coords[-1] + golf_cube.dim1_coords[1]
        )
        assert golf_cube.sections["warn"].distance == golf_cube.dim2_coords[5]
        assert len(golf_cube.sections["warn"].variables) > 0
        assert golf_cube.sections["warn"]._underlying is golf_cube
        # test for the error with spec deprecated and new
        with pytest.raises(
            ValueError, match=r"Cannot specify `distance`, .*"
        ):  # noqa: E501
            golf_cube.register_section(
                "fail", DipSection(y=2, distance=2000, distance_idx=2)
            )

    def test_DipSection_register_section_length_limits(self, golf_cube):
        golf_cube.register_section(
            "tuple", DipSection(distance_idx=150, length=(10, 50))
        )
        golf_cube.register_section(
            "list", DipSection(distance_idx=150, length=(10, 40))
        )
        assert len(golf_cube.sections) == 2
        assert golf_cube.sections["tuple"]._dim1_idx.shape[0] == 41
        assert golf_cube.sections["list"]._dim1_idx.shape[0] == 31
        assert np.all(golf_cube.sections["list"]._dim2_idx == 150)
        assert np.all(golf_cube.sections["tuple"]._dim2_idx == 150)


class TestSectionsIntoMasks:
    def test_section_types(self, golf_elevation_mask):
        mcs = CircularSection(golf_elevation_mask, radius=500)
        _got = mcs["mask"]
        assert _got.ndim == 1
        assert np.all(np.logical_or(_got == 1, _got == 0))
        mrs = RadialSection(golf_elevation_mask, azimuth=50)
        _got = mrs["mask"]
        assert _got.ndim == 1
        assert np.all(np.logical_or(_got == 1, _got == 0))
        mss = StrikeSection(golf_elevation_mask, distance=500)
        _got = mss["mask"]
        assert _got.ndim == 1
        assert np.all(np.logical_or(_got == 1, _got == 0))

    @pytest.mark.skipif(sys.platform == "win32", reason="TCL install error common.")
    def test_show(self, golf_elevation_mask):
        mss = StrikeSection(golf_elevation_mask, distance=500)
        fig, ax = plt.subplots()
        mss.show("mask", ax=ax)
        plt.close()

    @pytest.mark.skipif(sys.platform == "win32", reason="TCL install error common.")
    def test_show_trace(self, golf_elevation_mask):
        mss = StrikeSection(golf_elevation_mask, distance=500)
        fig, ax = plt.subplots()
        mss.show_trace(ax=ax)
        plt.close()


class TestSectionsIntoPlans:
    def test_section_types(self, golf_planform):
        mcs = CircularSection(golf_planform, radius=500)
        _got = mcs["eta"]
        assert _got.ndim == 1
        assert np.all(np.isfinite(_got))
        mrs = RadialSection(golf_planform, azimuth=50)
        _got = mrs["eta"]
        assert _got.ndim == 1
        assert np.all(np.isfinite(_got))
        mss = StrikeSection(golf_planform, distance=500)
        _got = mss["eta"]
        assert _got.ndim == 1
        assert np.all(np.isfinite(_got))

    @pytest.mark.skipif(sys.platform == "win32", reason="TCL install error common.")
    def test_show(self, golf_planform):
        mss = StrikeSection(golf_planform, distance=500)
        fig, ax = plt.subplots()
        mss.show("eta", ax=ax)
        plt.close()

    @pytest.mark.skipif(sys.platform == "win32", reason="TCL install error common.")
    def test_show_trace(self, golf_planform):
        mss = StrikeSection(golf_planform, distance=500)
        fig, ax = plt.subplots()
        mss.show_trace(ax=ax)
        plt.close()


class TestSectionsIntoArrays:
    arr = np.random.uniform(size=(100, 200))

    def test_section_types(self):
        mcs = CircularSection(self.arr, radius=500)
        _got = mcs[None]
        assert _got.ndim == 1
        assert np.all(np.logical_or(_got <= 1, _got >= 0))
        mrs = RadialSection(self.arr, azimuth=50)
        _got = mrs[None]
        assert _got.ndim == 1
        assert np.all(np.logical_or(_got <= 1, _got >= 0))
        mss = StrikeSection(self.arr, distance=500)
        _got = mss[None]
        assert _got.ndim == 1
        assert np.all(np.logical_or(_got <= 1, _got >= 0))

    def test_section_into_xarray_dataarray(self):
        """connect() handles xr.DataArray input, using its named coordinates."""
        xarr = xr.DataArray(
            self.arr,
            dims=["dim1", "dim2"],
            coords={
                "dim1": np.arange(self.arr.shape[0], dtype=float),
                "dim2": np.arange(self.arr.shape[1], dtype=float),
            },
        )
        mss = StrikeSection(xarr, distance_idx=10)
        _got = mss[None]
        assert _got.ndim == 1
        assert _got.shape[0] == self.arr.shape[1]
        # coordinates should come from the DataArray, not plain arange fallback
        assert float(mss._underlying_dim1_coords[1]) == pytest.approx(1.0)

    @pytest.mark.skipif(sys.platform == "win32", reason="TCL install error common.")
    def test_show(self):
        mss = StrikeSection(self.arr, distance=500)
        fig, ax = plt.subplots()
        mss.show("mask", ax=ax)
        plt.close()

    @pytest.mark.skipif(sys.platform == "win32", reason="TCL install error common.")
    def test_show_trace(self):
        mss = StrikeSection(self.arr, distance=500)
        fig, ax = plt.subplots()
        mss.show_trace(ax=ax)
        plt.close()
