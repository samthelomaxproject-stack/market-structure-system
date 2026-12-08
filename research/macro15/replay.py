import argparse,csv,json,hashlib,html,collections
from datetime import date,timedelta,datetime
from pathlib import Path
from series import Series,session_calendar,indicators,combine,MIN,NY
from native import native_history
from data import decode
from model import classify,FRAMES
days=[date(2026,11,30)+timedelta(days=i) for i in range(5)]
def write(p,x):p.write_text(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n')
def work(name):
 raw=(P/name).read_bytes(); digest=hashlib.sha256(raw).hexdigest()
 p=json.loads(raw)
 assert all(p[k]['source']=='alpaca' and p[k]['feed']=='iex' and p[k]['adjustment']=='raw' for k in ('minute','daily'))
 assert all(digest==manifest[s]['raw_sha256'] for s in groups[name])
 ss=type(cal)();ss.update({d:cal[d] for d in cal if date(2026,10,15)<=d<=days[-1]});ss.extended={d:cal.extended[d] for d in ss}
 rows=[];coverage=[]
 for s in sorted(groups[name]):
  v=Series([decode(b) for b in p['rows'][s]],ss)
  native,_=native_history(p['macro'][s],cal,cal[days[-1]][1])
  for f in ('day','week'):v.frames[f]=native[f];v.ends[f]=[x.end for x in native[f]]
  cache={}
  def reading(f,t):
   seq=v.closed(f,t)
   key=(f,seq[-1].end if seq else None)
   if key not in cache:cache[key]=indicators(seq)
   return cache[key]
  for d in days:
   op,cl=ss[d]; bs=v.regular[d]; pre=v.pre[d]; buckets=collections.defaultdict(list)
   for b in bs:buckets[(b.start-op)//(15*MIN)].append(b)
   coverage.append([s,str(d),len(bs),int((cl-op)/MIN),len(pre),len(buckets)])
   last=[x for x in ss if x<d]; prev=v.regular[max(last)] if last else []
   refs=[]
   for lab,bars in [('premarket observed',pre),('prior session observed',prev)]:
    if bars:refs.extend([(lab+' high',max(b.h for b in bars)),(lab+' low',min(b.l for b in bars))])
   for i,items in sorted(buckets.items()):
    start=op+15*i*MIN; end=min(start+15*MIN,cl); before=v.closed('15',start)
    pbar=before[-1] if before and before[-1].start>=op and before[-1].end==start else None
    pind=reading('15',start) if pbar else None
    previous=dict(close=pbar.c,high=pbar.h,low=pbar.l,**(pind or {})) if pbar else None
    checkpoints=[('completed',end,items)]
    partial=[b for b in items if b.end<end]
    if partial:checkpoints.insert(0,('developing',partial[-1].end,partial))
    for state,at,obs in checkpoints:
     b=combine(obs,start,end)
     # Macro references as known at the start of this 15m candle. They
     # cannot silently change after observing its close.
     macro={f:reading(f,start) for f in FRAMES}
     ls=refs+[(f+' '+k,x[k]) for f,x in macro.items() if x for k in ('sma5','sma10','sma20')]
     c=dict(open=b.o,high=b.h,low=b.l,close=b.c)
     status,why,anchor=classify(macro,previous,c,ls)
     sign=macro[anchor]['trend'] if anchor else None
     rows.append(dict(symbol=s,day=str(d),bucket=i,state=state,at=at.isoformat(),status=status,why=why,anchor=anchor,trend=sign,
                      ohlc=c,observed=len(obs),elapsed=int((at-start)/MIN),scheduled=int((end-start)/MIN),
                      previous=previous,context=macro,levels=ls,indicator_15=indicators(before[-19:]+[b])))
 out=D/'batches'/name;tmp=out.with_suffix('.tmp');write(tmp,dict(source_sha=digest,coverage=coverage,rows=rows));tmp.replace(out)
 print(name,len(coverage),len(rows),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=1);ap.add_argument('--batch')
 ap.add_argument('--archive',type=Path,required=True)
 ap.add_argument('--manifest',type=Path,required=True)
 ap.add_argument('--output',type=Path,required=True)
 a=ap.parse_args()
 P,D=a.archive,a.output
 manifest=json.loads(a.manifest.read_text())['completed']
 cal=session_calendar(json.loads((P/'calendar.json').read_text()))
 groups=collections.defaultdict(list)
 for s,x in manifest.items():groups[x['batch']].append(s)
 D.mkdir(parents=True,exist_ok=True)
 (D/'batches').mkdir(exist_ok=True)
 for n in ([a.batch] if a.batch else [n for n in sorted(groups) if not (D/'batches'/n).exists()][:a.limit]):work(n)
