from collections.abc import Sequence
from datetime import datetime as datetime_python, timedelta, tzinfo as _tzinfo
from re import Pattern
from time import struct_time
from typing import Any, Literal, Protocol, TypeAlias, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

microsec_units: list[str]
millisec_units: list[str]
sec_units: list[str]
min_units: list[str]
hr_units: list[str]
day_units: list[str]
month_units: list[str]
year_units: list[str]
CALENDARS: list[str]
UNIT_CONVERSION_FACTORS: dict[str, int]
DATE_TYPES: dict[str, type[datetime]]
ISO8601_REGEX: Pattern[str]
TIMEZONE_REGEX: Pattern[str]
MINYEAR: int
MAXYEAR: int
cfwarnmsg: str

_CalendarName: TypeAlias = (
    Literal[
        "standard",
        "gregorian",
        "proleptic_gregorian",
        "tai",
        "noleap",
        "365_day",
        "360_day",
        "julian",
        "all_leap",
        "366_day",
    ]
    | str
)
_SelectMode: TypeAlias = Literal["exact", "before", "after", "nearest"]
_Timespec: TypeAlias = Literal[
    "auto",
    "days",
    "hours",
    "minutes",
    "seconds",
    "milliseconds",
    "microseconds",
]
_DateLike: TypeAlias = datetime | datetime_python

class _NCTimeVariable(Protocol):
    units: str
    def __len__(self) -> int: ...
    def __getitem__(self, key: Any) -> Any: ...

class CFWarning(UserWarning): ...

class real_datetime(datetime_python):
    nanosecond: int
    @property
    def dayofwk(self) -> int: ...
    @property
    def dayofyr(self) -> int: ...
    @property
    def daysinmonth(self) -> int: ...

class datetime:
    @property
    def year(self) -> int: ...
    @property
    def month(self) -> int: ...
    @property
    def day(self) -> int: ...
    @property
    def hour(self) -> int: ...
    @property
    def minute(self) -> int: ...
    @property
    def second(self) -> int: ...
    @property
    def microsecond(self) -> int: ...
    @property
    def calendar(self) -> str: ...
    @property
    def has_year_zero(self) -> bool: ...
    @property
    def tzinfo(self) -> _tzinfo | None: ...
    @property
    def datetime_compatible(self) -> bool: ...
    @property
    def format(self) -> str: ...
    @property
    def dayofwk(self) -> int: ...
    @property
    def dayofyr(self) -> int: ...
    @property
    def daysinmonth(self) -> int: ...
    def __init__(
        self,
        year: int,
        month: int,
        day: int,
        hour: int = 0,
        minute: int = 0,
        second: int = 0,
        microsecond: int = 0,
        dayofwk: int = -1,
        dayofyr: int = -1,
        calendar: _CalendarName | None = "standard",
        has_year_zero: bool | None = None,
    ) -> None: ...
    def strftime(self, format: str | None = None) -> str: ...
    @staticmethod
    def strptime(
        datestring: str,
        format: str,
        calendar: _CalendarName = "standard",
        has_year_zero: bool | None = None,
    ) -> datetime: ...
    def __format__(self, format: str) -> str: ...
    def replace(
        self,
        *,
        year: int = ...,
        month: int = ...,
        day: int = ...,
        hour: int = ...,
        minute: int = ...,
        second: int = ...,
        microsecond: int = ...,
        has_year_zero: bool = ...,
        **kwargs: Any,
    ) -> datetime: ...
    def timetuple(self) -> struct_time: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def isoformat(self, sep: str = "T", timespec: _Timespec = "auto") -> str: ...
    def __hash__(self) -> int: ...
    def to_tuple(self) -> tuple[int, int, int, int, int, int, int]: ...
    def __lt__(self, other: _DateLike, /) -> bool: ...
    def __le__(self, other: _DateLike, /) -> bool: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __gt__(self, other: _DateLike, /) -> bool: ...
    def __ge__(self, other: _DateLike, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, ...]: ...
    @staticmethod
    def fromordinal(
        jday: int | float | np.floating[Any] | np.integer[Any],
        calendar: _CalendarName = "standard",
        has_year_zero: bool | None = None,
    ) -> datetime: ...
    @overload
    def toordinal(self, fractional: Literal[False] = False) -> int: ...
    @overload
    def toordinal(self, fractional: Literal[True]) -> np.longdouble: ...
    @overload
    def toordinal(self, fractional: bool = False) -> int | np.longdouble: ...
    def change_calendar(
        self,
        calendar: _CalendarName,
        has_year_zero: bool | None = None,
    ) -> datetime: ...
    def __add__(self, other: timedelta, /) -> datetime: ...
    def __radd__(self, other: timedelta, /) -> datetime: ...
    @overload
    def __sub__(self, other: _DateLike, /) -> timedelta: ...
    @overload
    def __sub__(self, other: timedelta, /) -> datetime: ...
    def __rsub__(self, other: _DateLike, /) -> timedelta: ...

class DatetimeNoLeap(datetime):
    def __init__(
        self,
        year: int,
        month: int,
        day: int,
        hour: int = 0,
        minute: int = 0,
        second: int = 0,
        microsecond: int = 0,
        dayofwk: int = -1,
        dayofyr: int = -1,
        has_year_zero: bool | None = None,
    ) -> None: ...

class DatetimeAllLeap(datetime):
    def __init__(
        self,
        year: int,
        month: int,
        day: int,
        hour: int = 0,
        minute: int = 0,
        second: int = 0,
        microsecond: int = 0,
        dayofwk: int = -1,
        dayofyr: int = -1,
        has_year_zero: bool | None = None,
    ) -> None: ...

class Datetime360Day(datetime):
    def __init__(
        self,
        year: int,
        month: int,
        day: int,
        hour: int = 0,
        minute: int = 0,
        second: int = 0,
        microsecond: int = 0,
        dayofwk: int = -1,
        dayofyr: int = -1,
        has_year_zero: bool | None = None,
    ) -> None: ...

class DatetimeJulian(datetime):
    def __init__(
        self,
        year: int,
        month: int,
        day: int,
        hour: int = 0,
        minute: int = 0,
        second: int = 0,
        microsecond: int = 0,
        dayofwk: int = -1,
        dayofyr: int = -1,
        has_year_zero: bool | None = None,
    ) -> None: ...

class DatetimeGregorian(datetime):
    def __init__(
        self,
        year: int,
        month: int,
        day: int,
        hour: int = 0,
        minute: int = 0,
        second: int = 0,
        microsecond: int = 0,
        dayofwk: int = -1,
        dayofyr: int = -1,
        has_year_zero: bool | None = None,
    ) -> None: ...

class DatetimeProlepticGregorian(datetime):
    def __init__(
        self,
        year: int,
        month: int,
        day: int,
        hour: int = 0,
        minute: int = 0,
        second: int = 0,
        microsecond: int = 0,
        dayofwk: int = -1,
        dayofyr: int = -1,
        has_year_zero: bool | None = None,
    ) -> None: ...

class DatetimeTAI(datetime):
    def __init__(
        self,
        year: int,
        month: int,
        day: int,
        hour: int = 0,
        minute: int = 0,
        second: int = 0,
        microsecond: int = 0,
        dayofwk: int = -1,
        dayofyr: int = -1,
        has_year_zero: bool | None = None,
    ) -> None: ...

def _datesplit(timestr: str) -> tuple[str, str]: ...
def _dateparse(
    timestr: str,
    calendar: _CalendarName,
    has_year_zero: bool | None = None,
) -> datetime: ...
def _parse_date(datestring: str) -> tuple[int, int, int, int, int, int, int, float]: ...
def _can_use_python_datetime(date: _DateLike, calendar: _CalendarName) -> bool: ...

@overload
def date2num(
    dates: _DateLike,
    units: str,
    calendar: _CalendarName | None = None,
    has_year_zero: bool | None = None,
    longdouble: bool = False,
) -> int | float | np.number[Any]: ...
@overload
def date2num(
    dates: Sequence[_DateLike] | NDArray[Any],
    units: str,
    calendar: _CalendarName | None = None,
    has_year_zero: bool | None = None,
    longdouble: bool = False,
) -> NDArray[Any]: ...

@overload
def num2date(
    times: int | float | np.number[Any],
    units: str,
    calendar: _CalendarName = "standard",
    only_use_cftime_datetimes: Literal[True] = True,
    only_use_python_datetimes: bool = False,
    has_year_zero: bool | None = None,
) -> datetime: ...
@overload
def num2date(
    times: int | float | np.number[Any],
    units: str,
    calendar: _CalendarName = "standard",
    *,
    only_use_cftime_datetimes: Literal[False],
    only_use_python_datetimes: Literal[True],
    has_year_zero: bool | None = None,
) -> real_datetime: ...
@overload
def num2date(
    times: int | float | np.number[Any],
    units: str,
    calendar: _CalendarName = "standard",
    only_use_cftime_datetimes: bool = True,
    only_use_python_datetimes: bool = False,
    has_year_zero: bool | None = None,
) -> datetime | real_datetime: ...
@overload
def num2date(
    times: ArrayLike,
    units: str,
    calendar: _CalendarName = "standard",
    only_use_cftime_datetimes: bool = True,
    only_use_python_datetimes: bool = False,
    has_year_zero: bool | None = None,
) -> Any: ...

@overload
def num2pydate(
    times: int | float | np.number[Any],
    units: str,
    calendar: _CalendarName = "standard",
) -> real_datetime: ...
@overload
def num2pydate(
    times: ArrayLike,
    units: str,
    calendar: _CalendarName = "standard",
) -> Any: ...

@overload
def date2index(
    dates: _DateLike,
    nctime: _NCTimeVariable,
    calendar: _CalendarName | None = None,
    select: _SelectMode = "exact",
    has_year_zero: bool | None = None,
) -> int | np.integer[Any]: ...
@overload
def date2index(
    dates: Sequence[_DateLike] | NDArray[Any],
    nctime: _NCTimeVariable,
    calendar: _CalendarName | None = None,
    select: _SelectMode = "exact",
    has_year_zero: bool | None = None,
) -> NDArray[np.intp]: ...

@overload
def time2index(
    times: int | float | np.number[Any],
    nctime: _NCTimeVariable,
    calendar: _CalendarName | None = None,
    select: _SelectMode = "exact",
) -> int | np.integer[Any]: ...
@overload
def time2index(
    times: Sequence[int | float | np.number[Any]] | NDArray[Any],
    nctime: _NCTimeVariable,
    calendar: _CalendarName | None = None,
    select: _SelectMode = "exact",
) -> NDArray[np.intp]: ...
@overload
def time2index(
    times: ArrayLike,
    nctime: _NCTimeVariable,
    calendar: _CalendarName | None = None,
    select: _SelectMode = "exact",
) -> int | np.integer[Any] | NDArray[np.intp]: ...

def to_tuple(dt: _DateLike) -> tuple[int, int, int, int, int, int, int]: ...
def is_leap_year(
    year: int,
    calendar: _CalendarName,
    has_year_zero: bool | None = None,
) -> bool: ...
def to_calendar_specific_datetime(
    dt: _DateLike,
    calendar: _CalendarName,
    use_python_datetime: bool,
    has_year_zero: bool | None = None,
) -> datetime | real_datetime: ...
def cast_to_int(
    num: Any,
    units: str | None = None,
    rounding_correction: bool = True,
) -> Any: ...
def upcast_times(num: Any) -> Any: ...
def scale_times(num: Any, factor: int) -> Any: ...
def decode_date_from_scalar(
    time_in_microseconds: Any,
    basedate: _DateLike,
) -> Any: ...
def decode_dates_from_array(
    times_in_microseconds: Any,
    basedate: _DateLike,
) -> NDArray[Any]: ...
