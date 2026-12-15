"""Tests for PEP 561 type stubs and public export consistency."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

import cftime


def test_pep561_stub_files_present() -> None:
    pkg_dir = Path(cftime.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()
    assert (pkg_dir / "_cftime.pyi").is_file()


def test_all_exports_resolvable() -> None:
    for name in cftime.__all__:
        assert hasattr(cftime, name), f"Missing exported attribute: {name}"


def test_mypy_typechecks_public_api(tmp_path: Path) -> None:
    pytest.importorskip("mypy")

    sample = tmp_path / "check_cftime_typing.py"
    sample.write_text(
        """
from datetime import datetime as py_datetime, timedelta
import numpy as np
import cftime

ver: str = cftime.__version__
dt: cftime.datetime = cftime.datetime(2024, 1, 15, 12, 30, calendar="noleap")
dt_noleap: cftime.DatetimeNoLeap = cftime.DatetimeNoLeap(2024, 2, 28)
dt2: cftime.datetime = dt + timedelta(days=5)
dt3: cftime.datetime = timedelta(days=1) + dt
diff: timedelta = dt2 - dt
shifted: cftime.datetime = dt2 - timedelta(hours=6)
replaced: cftime.datetime = dt.replace(day=20)
ord_int: int = dt.toordinal()
ord_frac: np.longdouble = dt.toordinal(fractional=True)
from_ord: cftime.datetime = cftime.datetime.fromordinal(ord_int, calendar="noleap")
parsed: cftime.datetime = cftime.datetime.strptime("2024-01-15", "%Y-%m-%d", calendar="360_day")
iso: str = dt.isoformat(sep="T", timespec="seconds")
tup: tuple[int, int, int, int, int, int, int] = cftime.to_tuple(dt)
leap: bool = cftime.is_leap_year(2024, "standard")
d_scalar: cftime.datetime = cftime.num2date(10.0, "days since 2000-01-01", calendar="noleap")
d_py: cftime.real_datetime = cftime.num2pydate(10.0, "days since 2000-01-01")
n_scalar = cftime.date2num(dt, "days since 2000-01-01", calendar="noleap")
n_arr = cftime.date2num([dt, dt_noleap], "days since 2000-01-01", calendar="noleap")
py_diff: timedelta = py_datetime(2024, 1, 20) - cftime.datetime(2024, 1, 15, calendar="proleptic_gregorian")
cmp_ok: bool = dt < dt2 and dt <= dt2 and dt != dt2
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", str(sample)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"mypy failed:\n{result.stdout}\n{result.stderr}"
