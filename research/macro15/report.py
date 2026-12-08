import argparse,collections,json,hashlib,html
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
def chart_split(completed, selected):
 cutoff=datetime.fromisoformat(selected['at'])
 before=[x for x in completed if datetime.fromisoformat(x['at'])<cutoff and x['bucket']<selected['bucket']]
 later=[x for x in completed if datetime.fromisoformat(x['at'])>cutoff]
 return before+[selected],later

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--output',type=Path,required=True)
 D=ap.parse_args().output
 parts=[json.loads(p.read_text()) for p in sorted((D/'batches').glob('*.json'))]
 rows=[x for p in parts for x in p['rows']]
 cov=[x for p in parts for x in p['coverage']]
 assert len({(x[0],x[1]) for x in cov})==len(cov)
 assert len({(x['symbol'],x['day'],x['bucket'],x['state']) for x in rows})==len(rows)
 groups=collections.defaultdict(set)
 for r in rows:
  if r['status']=='supported':groups[(r['symbol'],r['day'],r['trend'])].add(r['bucket'])
 clusters=sum(sum(b-1 not in v for b in v) for v in groups.values())
 s=dict(symbols=len({x[0] for x in cov}),sessions=len(cov),observed=sum(x[2] for x in cov),scheduled=sum(x[3] for x in cov),
  missing_15m_slots=sum(x[3]//15-x[5] for x in cov),
  counts={state:dict(collections.Counter(x['status'] for x in rows if x['state']==state)) for state in ('completed','developing')},
  buckets_supported=sum(map(len,groups.values())),review_clusters=clusters,
  reasons=dict(collections.Counter(x['why'] for x in rows)))
 (D/'summary.json').write_text(json.dumps(s,indent=2,sort_keys=True)+'\n')
 pick={};used=set()
 def cls(x):
  if x['status']=='supported':
   return x['trend']+' / '+('band' if 'band' in x['why'] else 'level')
  if x['status']=='uncertain':return x['why']
  return x['why']
 def key(r):return hashlib.sha256(f"{r['symbol']}|{r['at']}|{r['state']}".encode()).hexdigest()
 for r in sorted(rows,key=key):
  k=cls(r)
  if r['symbol'] in used or r['symbol'] in {'AVGO','MA'} or len(pick.get(k,[]))>=2:continue
  pick.setdefault(k,[]).append(r);used.add(r['symbol'])
 samples=[r for k in sorted(pick) for r in pick[k]]
 lookup=collections.defaultdict(list)
 for r in rows:
  if r['symbol'] in used and r['state']=='completed':lookup[r['symbol'],r['day']].append(r)
 H=lambda x:html.escape(str(x))
 ET=ZoneInfo('America/New_York')
 def clock(s):return datetime.fromisoformat(s).astimezone(ET).strftime('%H:%M')
 parts=[]
 for r in samples:
  rr=sorted(lookup[r['symbol'],r['day']],key=lambda x:x['bucket'])
  before,after=chart_split(rr,r)
  def svg(seq):
   if not seq:return '<p>No later completed bars retained.</p>'
   val=[x['ohlc'][k] for x in seq for k in ('high','low')]
   lo=min(val);hi=max(val)
   y=lambda p:168-142*(p-lo)/max(hi-lo,.01)
   width=max(110,85+29*max(x['bucket'] for x in seq))
   z=f'<svg viewBox="0 0 {width} 208"><text x="0" y="26">{hi:.2f}</text><text x="0" y="170">{lo:.2f}</text>'
   for x in seq:
    c=x['ohlc'];i=55+29*x['bucket'];col='#22876a' if c['close']>=c['open'] else '#bf4444'
    z+=f'<path d="M{i} {y(c["high"])}V{y(c["low"])}" stroke="{col}"/><rect x="{i-5}" width="10" y="{min(y(c["open"]),y(c["close"]))}" height="{max(1,abs(y(c["open"])-y(c["close"])))}" fill="{col}"/>'
    if x is r:z+=f'<path d="M{i} 15V180" stroke="#b17513" stroke-dasharray="2 4"/>'
    if x is seq[0] or x is seq[-1] or x['bucket']%6==0:z+=f'<text x="{i-18}" y="197">{clock(x["at"])}</text>'
   return z+'</svg>'
  parts.append(f'<section><h2>{r["symbol"]} · {r["day"]} · {clock(r["at"])} ET ({r["state"]})</h2><p>{H(r["status"])} · {H(r["why"])}. {r["observed"]}/{r["elapsed"]} elapsed minutes observed.</p>{svg(before)}<p>Macro 5/10/20: {H([(f, x["trend"], [round(x["sma"+str(n)],3) for n in (5,10,20)]) if x else (f,"unavailable") for f,x in r["context"].items()])}</p><p>Current 15m SMA/bands: {H(r["indicator_15"])}. Prior candle and bands: {H(r["previous"])}. Structural references: {H(r["levels"])}</p><details><summary>Later price — not used in decision</summary>{svg(after)}</details></section>')
 (D/'owner-review.html').write_text('<!doctype html><meta charset=utf-8><title>Macro + 15m review</title><style>body{font:15px system-ui;max-width:950px;margin:24px}svg{width:100%;background:#f7f9fb}section{border-bottom:1px solid #ddd;margin-bottom:24px}</style><h1>Macro trend + 15-minute price action</h1><p>Named regular-session Alpaca IEX charts, Eastern availability times. Empty buckets remain blank. Amber denotes the evaluated candle. Prototype results are not owner labels.</p>'+''.join(parts))
 (D/'samples.json').write_text(json.dumps(samples,indent=2,sort_keys=True)+'\n')
 print(json.dumps(s,indent=2));print(len(samples),'charts')

if __name__=='__main__':main()
