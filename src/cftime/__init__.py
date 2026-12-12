from ._cftime import (datetime, real_datetime,
                      _parse_date, _dateparse, _datesplit, is_leap_year)
from ._cftime import num2date, date2num, date2index, time2index, num2pydate, to_tuple
from ._cftime import (microsec_units, millisec_units,
                     sec_units, hr_units, day_units, min_units,
                     UNIT_CONVERSION_FACTORS, CALENDARS)
from ._cftime import CFWarning
# these may be removed in a future release
from ._cftime import (DatetimeNoLeap, DatetimeAllLeap, Datetime360Day,
                     DatetimeJulian, DatetimeTAI,
                     DatetimeGregorian, DatetimeProlepticGregorian)

__all__ = [
    "CALENDARS",
    "CFWarning",
    "Datetime360Day",
    "DatetimeAllLeap",
    "DatetimeGregorian",
    "DatetimeJulian",
    "DatetimeNoLeap",
    "DatetimeProlepticGregorian",
    "DatetimeTAI",
    "UNIT_CONVERSION_FACTORS",
    "_dateparse",
    "_datesplit",
    "_parse_date",
    "date2index",
    "date2num",
    "datetime",
    "day_units",
    "hr_units",
    "is_leap_year",
    "microsec_units",
    "millisec_units",
    "min_units",
    "num2date",
    "num2pydate",
    "real_datetime",
    "sec_units",
    "time2index",
    "to_tuple",
]


def __getattr__(item: str) -> str:
    if item == "__version__":
        from importlib.metadata import version
        return version("cftime")
    
    raise AttributeError(f"module 'cftime' has no attribute {item!r}")
