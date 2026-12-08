from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite

def stamp(value):
    ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if ts.utcoffset() is None:
        raise ValueError("timestamp must include an offset")
    return ts.astimezone(timezone.utc)


@dataclass(frozen=True)
class Bar:
    start: datetime
    end: datetime
    o: float
    h: float
    l: float
    c: float
    v: int


def decode(row):
    ts = stamp(row["t"])
    prices = [row[k] for k in ("o","h","l","c")]
    o,h,l,c = prices
    volume = row["v"]
    if (ts.second or ts.microsecond or
            not all(type(x) in (float,int) and isfinite(x) for x in prices) or
            not 0 < l <= min(o,c) <= max(o,c) <= h or
            type(volume) is not int or volume < 0):
        raise ValueError("invalid minute OHLCV")
    return Bar(ts, ts + timedelta(minutes=1), o,h,l,c,volume)
