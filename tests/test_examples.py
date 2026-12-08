"""Run every script in examples/ (in a temporary copy) to check it still works.

These are slower than the unit tests; skip them with ``pytest -m "not examples"``.
"""

import shutil
import subprocess
import sys

import pytest
from conftest import EXAMPLES

SCRIPTS = sorted(EXAMPLES.glob("*/*.py"))


@pytest.mark.examples
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_example_runs(script, tmp_path):
    workdir = tmp_path / script.parent.name
    shutil.copytree(script.parent, workdir)
    result = subprocess.run(
        [sys.executable, script.name],
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert any(workdir.glob("*.vasp")) or (workdir / "POSCAR").exists()
