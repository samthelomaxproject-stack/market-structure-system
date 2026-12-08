"""Offline research: macro trend plus observed 15m price, no reversal signals."""
FRAMES=('240','day','week')
def classify(macro, prior, current, levels=(), contiguous=True):
 direction={v['trend'] for v in macro.values() if v and v['trend']!='neutral'}
 if len(direction)!=1:return 'uncertain','Macro unavailable, mixed, or conflicting',None
 trend=next(iter(direction)); anchor=next(f for f in FRAMES if macro.get(f) and macro[f]['trend']==trend)
 if not prior or not current or not contiguous:return 'uncertain','No observed adjacent 15m comparison at this cutoff',anchor
 q=1 if trend=='bearish' else -1
 if q*(current['close']-prior['close'])<=0:return 'unsupported','No adverse close displacement',anchor
 edge=prior['high' if q==1 else 'low']
 if q*(current['close']-edge)<=0:return 'unsupported','Adverse move remains inside previous observed 15m range',anchor
 band=prior.get('upper' if q==1 else 'lower')
 if band is not None and q*(prior['close']-band)<=0<q*(current['close']-band):
  return 'supported','Adverse close left prior range and crossed prior 15m band',anchor
 for name,value in levels:
  if q*(prior['close']-value)<=0<q*(current['close']-value):
   return 'supported','Adverse close left prior range and crossed '+name,anchor
 if band is None and not levels:return 'uncertain','Adverse range break, but no usable band or structural context',anchor
 return 'unsupported','Adverse range break without fresh contextual corroboration in this prototype',anchor
