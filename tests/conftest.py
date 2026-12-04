import sys

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "skip_windows_tcl: skip tests that fail on Windows due to TCL install errors",
    )


def pytest_runtest_setup(item):
    if item.get_closest_marker("skip_windows_tcl") and sys.platform == "win32":
        pytest.skip("TCL install error common.")
