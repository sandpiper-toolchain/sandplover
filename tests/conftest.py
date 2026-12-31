import matplotlib

matplotlib.use("Agg", force=True)

import pytest  # noqa: E402

from sandplover.sample_data.sample_data import _get_golf_path  # noqa: E402
from sandplover.sample_data.sample_data import _get_golf_sandsuet_path  # noqa: E402
from sandplover.sample_data.sample_data import golf_sandsuet  # noqa: E402

# ---------------------------------------------------------------------------
# Shared golf fixtures
# ---------------------------------------------------------------------------
#
# The *golf* sample dataset backs tests across every module. These fixtures
# centralise it (each module previously redefined ``golf_path`` / ``golf_cube``)
# and make the read-only vs. mutable split explicit through scope:
#
#   * ``golf_path``, ``golf_readonly``, ``golf_eta_last``, ``golf_eta`` and
#     ``golf_time`` are session-scoped and must only ever be *read*.
#   * ``golf_cube`` is function-scoped: tests that register sections/planforms
#     or build stratigraphy on it mutate shared state and need a fresh cube.


@pytest.fixture(scope="session")
def golf_path():
    """Filesystem path to the *golf_sandsuet* sample dataset.

    Session-scoped because the path string is immutable and the underlying file
    is only ever read.

    This is the canonical *golf* dataset for the suite: the file carries the
    ``"auxdata"`` auxiliary group that the cube/planform/stratigraphy/section
    tests rely on. The legacy *golf* file (which carries a ``"meta"`` group
    instead) is available separately via :func:`golf_meta_path`.
    """
    return _get_golf_sandsuet_path()


@pytest.fixture(scope="session")
def golf_meta_path():
    """Filesystem path to the legacy *golf* sample dataset.

    Session-scoped read-only path. This older file carries a ``"meta"``
    auxiliary group (rather than the ``"auxdata"`` group in :func:`golf_path`);
    it is only needed by the few I/O tests that exercise the ``"meta"`` group.
    """
    return _get_golf_path()


@pytest.fixture(scope="session")
def golf_readonly(golf_path):
    """Session-scoped, read-only :class:`~sandplover.cube.DataCube`.

    Base for expensive read-only derived fixtures (opening-angle planforms,
    stratigraphy) so the dataset is loaded once per session. Tests that mutate a
    cube (register sections, build stratigraphy) must request :func:`golf_cube`.
    """
    return golf_sandsuet()


@pytest.fixture
def golf_cube(golf_path):
    """Fresh, function-scoped :class:`~sandplover.cube.DataCube`.

    Function-scoped because tests register sections and build stratigraphy on it,
    which mutates shared state (e.g. ``_knows_stratigraphy``).
    """
    return golf_sandsuet()


@pytest.fixture(scope="session")
def golf_eta_last(golf_readonly):
    """The final-timestep elevation slice (read-only)."""
    return golf_readonly["eta"][-1, :, :]


@pytest.fixture(scope="session")
def golf_eta(golf_readonly):
    """The ``eta`` variable from the golf dataset (read-only)."""
    return golf_readonly["eta"]


@pytest.fixture(scope="session")
def golf_time(golf_readonly):
    """The ``time`` coordinate from the golf dataset (read-only)."""
    return golf_readonly["time"]
