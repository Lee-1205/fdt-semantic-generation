from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=read('scores');d=read('summary')
assert d['shared']['shape']==[1024,192] and d['equal_history']==18 and d['missing']==131 and d['both_arcs']==94
for key,n,old,new in [('dev',665,332,334),('transfer',530,251,254),('cross',1176,1164,1168),('fresh',1134,1102,1107),('new',1120,1099,1120),('names',1152,1021,1152),('challenge',1986,1611,1662),('temporal',576,298,298)]:
    a,b=[s[key][arm+'_canonical']['scores']['total']for arm in ('base','filtered')]
    assert a['correct']==old and b['correct']==new and old+b['gain']-b['loss']==new
    assert b['strict']==s[key]['filtered_counter']['scores']['total']['swapped']
    assert b['total']==n==a['total'] and b['loss']==0
    assert sum(b[k]for k in ['absent','wrong_role','attachment','sequence','lexical'])+new==n
    assert b['extra']==b['predicted']-n+b['absent']
x=s['challenge']['filtered_canonical']
assert x['pairs']['reverse']==dict(total=144,both=144)
assert x['scores']['chain']['all_events']==4 and x['scores']['adverb']['correct']==48
assert x['scores']['controls']['extra']==0 and s['challenge']['trusted_canonical']['scores']['controls']['extra']==26
assert [s['temporal'][p+'_canonical']['scores']['controls']['fp_rows']for p in ('base','filtered')]==[174,91]
print('Verified',len(pins),'files and 8 panels including role exchanges, controls and numerical checks')
