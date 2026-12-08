"""Make the project packages importable in tests; skip SCLC tests where SCLC is absent.

The archived release (GitHub's release tarball, deposited on Zenodo) leaves out the real
patient records `kgs/ttls/SCLC_patients.ttl` and `kgs/csvs/SCLC_patients.csv`
(`.gitattributes` export-ignore). A test module that reads either file is skipped as a
whole when they are missing, with the reason shown, rather than failing. In a git
checkout both files are present and nothing is skipped.
"""

import os
import sys

import pytest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_SCLC_FILES = [
    os.path.join(_PROJECT_ROOT, "kgs", "ttls", "SCLC_patients.ttl"),
    os.path.join(_PROJECT_ROOT, "kgs", "csvs", "SCLC_patients.csv"),
]


def pytest_collection_modifyitems(config, items):
    if all(os.path.exists(f) for f in _SCLC_FILES):
        return
    skip = pytest.mark.skip(
        reason="SCLC_patients data not included in this copy (see NOTICE)"
    )
    reads_sclc: dict[str, bool] = {}
    for item in items:
        path = str(item.fspath)
        if path not in reads_sclc:
            with open(path, encoding="utf-8") as fh:
                reads_sclc[path] = "SCLC_patients" in fh.read()
        if reads_sclc[path]:
            item.add_marker(skip)
