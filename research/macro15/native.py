from collections import defaultdict
from data import decode
from series import NY, combine
def native_history(rows, calendar, cutoff):
    daily = {}
    for row in rows:
        valid = decode(row)
        local = valid.start.astimezone(NY)
        d = local.date()
        if local.hour or local.minute or d not in calendar or d in daily:
            raise ValueError("unexpected or duplicate Alpaca daily date label")
        a,b = calendar[d]
        daily[d] = combine([valid],a,b)
    result = {"day":[b for _,b in sorted(daily.items()) if b.end <= cutoff]}
    for name in ("week","month"):
        periods=defaultdict(list)
        for d in sorted(calendar):
            key=tuple(d.isocalendar()[:2]) if name=="week" else (d.year,d.month)
            periods[key].append(d)
        result[name]=[]
        groups=list(periods.values())
        for days in groups[1:-1]:
            a,b=calendar[days[0]][0],calendar[days[-1]][1]
            if b <= cutoff and all(d in daily for d in days):
                result[name].append(combine([daily[d] for d in days],a,b))
    return result,daily
