import os
import subprocess
import sys
import sysconfig
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np
import pytest

import cftime

FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
CALENDARS = ["standard", "proleptic_gregorian", "julian", "noleap", "360_day"]
UNITS = "hours since 1582-10-01 00:00:00"
FORMAT = "%Y-%m-%d %H:%M:%S"


@pytest.mark.skipif(not FREE_THREADED, reason="needs a free-threaded build")
def test_import_keeps_gil_disabled() -> None:
    # a fresh interpreter, as an earlier import of a module that didn't declare
    # free-threading support would have enabled the GIL already
    env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
    code = "import sys, cftime; print(sys._is_gil_enabled())"
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert result.stdout.strip() == "False"


def _workload(shared: list) -> list:
    results = []
    for calendar in CALENDARS:
        times = np.arange(0, 24 * 400, 7.5)
        dates = cftime.num2date(times, UNITS, calendar=calendar)
        results.append(cftime.date2num(dates, UNITS, calendar=calendar).tolist())
        results.append([d.strftime("%Y-%m-%d %H:%M") for d in dates[::50]])
        results.append([str(d + (d - dates[0])) for d in dates[::50]])
    # the cached dayofwk and dayofyr of dates shared between threads
    results.append([(d.dayofwk, d.dayofyr) for d in shared])
    results.append(
        [
            str(cftime.datetime.strptime(str(d), FORMAT, calendar=d.calendar))
            for d in shared
        ]
    )
    return results


def test_concurrent_use() -> None:
    def make_shared() -> list:
        return [
            cftime.datetime(2000, 1, 1, calendar=calendar) + timedelta(days=days)
            for calendar in CALENDARS
            for days in range(0, 1000, 13)
        ]

    expected = _workload(make_shared())

    n_threads = 8
    shared = make_shared()
    barrier = threading.Barrier(n_threads)

    def run() -> list:
        barrier.wait()
        return _workload(shared)

    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        futures = [executor.submit(run) for _ in range(n_threads)]
        results = [future.result() for future in futures]

    for result in results:
        assert result == expected
