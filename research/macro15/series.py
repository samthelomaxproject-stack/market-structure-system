"""Scheduled close times are the only availability clock."""
from bisect import bisect_right
from collections import defaultdict
from datetime import timedelta, timezone
from math import isfinite
from statistics import mean, pstdev
from zoneinfo import ZoneInfo

from data import Bar, stamp

NY = ZoneInfo("America/New_York")
MIN = timedelta(minutes=1)
MACRO = ("month", "week", "day", "240")
MICRO = ("1", "5", "15", "30", "60")


class Sessions(dict):
    def __init__(self):
        super().__init__()
        self.extended = {}


def session_calendar(rows):
    """Explicit exchange calendar, including holidays (omitted) and early closes."""
    result = Sessions()
    for row in rows:
        start, end = (stamp(row[k]).astimezone(NY) for k in ("open", "close"))
        if start.date() != end.date() or start >= end or start.date() in result:
            raise ValueError("invalid exchange session")
        pre = stamp(row["pre_open"]).astimezone(NY) if "pre_open" in row else start.replace(hour=4, minute=0)
        post = stamp(row["post_close"]).astimezone(NY) if "post_close" in row else end.replace(hour=20, minute=0)
        if not pre <= start < end <= post or pre.date() != post.date() or any(
                x.second or x.microsecond for x in (pre,start,end,post)):
            raise ValueError("invalid extended session")
        result[start.date()] = start, end
        result.extended[start.date()] = pre, post
    return result


def combine(rows, start, end):
    return Bar(start.astimezone(timezone.utc), end.astimezone(timezone.utc), rows[0].o, max(b.h for b in rows),
               min(b.l for b in rows), rows[-1].c, sum(b.v for b in rows))


def observed_sample(rows, expected):
    """Coverage of a nonempty observed-minute sample; never an eligibility test."""
    return dict(source_kind="reconstructed from observed minutes",
                observed_minutes=len(rows), scheduled_minutes=expected,
                missing_minutes=expected-len(rows), sparse=len(rows)<expected,
                first_source_start=rows[0].start.isoformat(),
                last_source_completed=rows[-1].end.isoformat())


def indicators(rows, band_period=20, band_stddev=2):
    if len(rows) < max(20, band_period):
        return None
    closes = [b.c for b in rows[-20:]]
    fast, middle, slow = (mean(closes[-n:]) for n in (5, 10, 20))
    band_closes = [b.c for b in rows[-band_period:]]
    center = mean(band_closes)
    width = band_stddev * pstdev(band_closes)
    trend = "bullish" if fast > middle > slow else (
        "bearish" if fast < middle < slow else "neutral")
    return dict(sma5=fast, sma10=middle, sma20=slow, lower=center-width,
                upper=center+width, trend=trend)


class Series:
    def __init__(self, rows, sessions):
        rows = sorted(rows, key=lambda b: b.start)
        if len({b.start for b in rows}) != len(rows):
            raise ValueError("duplicate minute bars")
        if any(not all(isfinite(x) for x in (b.o,b.h,b.l,b.c,b.v))
               or not 0 < b.l <= min(b.o,b.c) <= max(b.o,b.c) <= b.h
               or b.v < 0 or b.end-b.start != MIN
               or b.start.second or b.start.microsecond for b in rows):
            raise ValueError("invalid OHLCV")
        self.sessions = sessions
        self.days = sorted(sessions)
        self.regular, self.pre, self.post = defaultdict(list), defaultdict(list), defaultdict(list)
        self.outside_session = []
        for b in rows:
            t = b.start.astimezone(NY)
            bounds = sessions.get(t.date())
            if bounds is None:
                self.outside_session.append(b)
                continue
            start, end = bounds
            pre, post = sessions.extended[t.date()]
            if start <= t < end:
                self.regular[t.date()].append(b)
            elif pre <= t < start:
                self.pre[t.date()].append(b)
            elif end <= t < post:
                self.post[t.date()].append(b)
            else:
                self.outside_session.append(b)
        self.frames = defaultdict(list)
        self.native_frames = set()
        self.coverage = defaultdict(dict)
        self._offsets = {}
        for minutes in map(int, (*MICRO, "240")):
            before = {}
            ordinal = 0
            for day in self.days:
                before[day] = ordinal
                a, b = sessions[day]
                ordinal += (int((b-a)/MIN)+minutes-1)//minutes
            self._offsets[str(minutes)] = before
        groups = {name: defaultdict(list) for name in ("month", "week")}
        for day in self.days:
            start, end = sessions[day]
            rows = self.regular[day]
            for name, value in (("month", (day.year,day.month)),
                                ("week", tuple(day.isocalendar()[:2]))):
                groups[name][value].append(day)
            if not rows:
                continue
            self.append_observed("day", rows, start, end)
            for frame in (*MICRO, "240"):
                size = int(frame)
                buckets = defaultdict(list)
                for bar in rows:
                    slot = int((bar.start - start) / MIN) // size
                    buckets[slot].append(bar)
                for slot, items in sorted(buckets.items()):
                    left = start + MIN * (slot * size)
                    right = min(left+MIN*size,end)
                    self.append_observed(frame, items, left, right)
        for name, periods in groups.items():
            # Require a following calendar period to establish the final boundary.
            for days in list(periods.values())[:-1]:
                daily = [b for d in days for b in self.regular[d]]
                expected = sum((sessions[d][1]-sessions[d][0])/MIN for d in days)
                if days[0] != self.days[0] and daily:
                    self.append_observed(name, daily, sessions[days[0]][0],
                                         sessions[days[-1]][1], int(expected))
        self.ends = {k: [b.end for b in v] for k,v in self.frames.items()}

    def append_observed(self, frame, rows, start, end, expected=None):
        b = combine(rows, start, end)
        self.frames[frame].append(b)
        self.coverage[frame][b.start] = observed_sample(
            rows, int((end-start)/MIN) if expected is None else expected)

    def bar_coverage(self, frame, bar):
        if frame in self.native_frames:
            return {"source_kind": "provider-native daily" if frame == "day"
                    else "calendar aggregation of provider-native daily"}
        return self.coverage.get(frame, {}).get(bar.start, {})

    def missing_intervals(self, frame, rows):
        """Missing scheduled intraday buckets in an observed-bar SMA sample."""
        offsets = self._offsets.get(frame)
        if not offsets or not rows:
            return None
        def ordinal(b):
            day = b.start.astimezone(NY).date()
            opened, _ = self.sessions[day]
            return offsets[day] + (b.start-opened)//(int(frame)*MIN)
        return ordinal(rows[-1])-ordinal(rows[0])+1-len(rows)

    def closed(self, frame, at, limit=20):
        rows = self.frames.get(frame, [])
        n = bisect_right(self.ends.get(frame, []), at)
        return rows[max(0,n-limit):n]

    @staticmethod
    def count_window(rows, start, end, at):
        end = min(end, at)
        expected = max(0, int((end-start)/MIN))
        observed = sum(start <= b.start and b.end <= end for b in rows)
        return dict(expected=expected, observed=observed,
                    missing=max(0,expected-observed))

    def quality(self, start, end):
        counts = {k: dict(expected=0,observed=0,missing=0)
                  for k in ("premarket","regular","after_hours")}
        for day in self.days:
            opened, closed = self.sessions[day]
            pre, post = self.sessions.extended[day]
            for key, rows, left, right in (
                    ("premarket", self.pre[day], pre, opened),
                    ("regular", self.regular[day], opened, closed),
                    ("after_hours", self.post[day], closed, post)):
                v = self.count_window(rows,max(start,left),right,end)
                for field,num in v.items():
                    counts[key][field] += num
        return dict(**counts,outside_session=sum(
            start <= b.start and b.end <= end for b in self.outside_session))

    def premarket_status(self, at):
        day = at.astimezone(NY).date()
        if day not in self.sessions:
            return "no_session", []
        pre, _ = self.sessions.extended[day]
        opened, _ = self.sessions[day]
        rows = [b for b in self.pre[day] if b.end <= min(opened,at)]
        expected = int((opened-pre)/MIN)
        if not rows:
            return "missing", []
        if at < opened or len(rows) != expected:
            return "partial", rows
        return "complete", rows

    def levels(self, at):
        day = at.astimezone(NY).date()
        levels = {}
        status, pre = self.premarket_status(at)
        if status == "complete":
            levels.update(premarket_high=max(b.h for b in pre), premarket_low=min(b.l for b in pre))
        i = bisect_right(self.days, day) - 1
        if day in self.sessions:
            i -= 1
        if i >= 0 and len(self.regular[self.days[i]]) == int(
                (self.sessions[self.days[i]][1]-self.sessions[self.days[i]][0])/MIN):
            prior = self.regular[self.days[i]]
            hi, lo = max(b.h for b in prior), min(b.l for b in prior)
            pivot = (hi+lo+prior[-1].c)/3
            levels.update(previous_high=hi, previous_low=lo, previous_close=prior[-1].c, pivot=pivot,
                          pivot_s1=2*pivot-hi, pivot_r1=2*pivot-lo)
        for name in MACRO:
            values = indicators(self.closed(name, at))
            if values:
                levels[name+"_sma20"] = values["sma20"]
        return levels
