import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
assert __debug__
def read(k):return json.loads((root/(k+'.json')).read_bytes())
pins=read('hashes')
for k,v in pins.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
t,s,r=read('results'),read('final'),read('restore')
assert r['bank']['new']==174 and r['bank']['active']==710
assert t['context']['scores']['supported']['hits']['signed']==4068
assert t['context']['diagnostic']['balanced']['all']['both']==46
totals=[0]*8
for panel in ('dev','transfer'):
    w=t['order'][panel]['separate']
    q=s[panel]['strict']
    assert w['exact']+q['gained']-q['lost']==q['correct']==r[panel]['before']['correct']
    for k,x in r[panel].items():
        assert w['total']==w['no_center']+w['wrong_roles']+x['roles']
        assert x['roles']==x['correct']+x['abstain_true_roles']+x['wrong_word_true_roles']
        assert x['emitted']+x['abstain']==w['pred']
        assert abs(x['f1']-2*x['correct']/(x['emitted']+w['total']))<1e-8
    x=r[panel]['normal']
    data=[w['total'],w['roles'],w['exact'],q['correct'],r[panel]['tag']['correct'],x['correct'],x['emitted'],x['long']]
    totals=[a+b for a,b in zip(totals,data)]
assert totals==[1195,715,576,597,611,615,1056,77]
assert t['swap']['all']['both'][1:4]==[27,44,15]
assert s['swap']==r['swap']['before'] and r['swap']['normal']['both']==18
print('Verified',len(pins),'files, role and realization totals',totals)
