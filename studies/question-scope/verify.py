from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=read('scores');c=read('gated');d=read('details');q=read('names')
def total(key,arm):return c[key][arm]['scores']['total']
for key,n,old,new,open_ in [('dev',665,331,332,332),('transfer',530,251,251,248),('new',1120,651,1099,917),('cross',1176,1138,1164,1166),('fresh',1134,1057,1102,1119)]:
    a,b=total(key,'base_old'),total(key,'gated_canonical')
    assert a['correct']==old and b['correct']==new and old+b['gain']-b['loss']==new
    assert s[key]['fuzzy_order']['scores']['total']['correct']==open_
    assert b['strict']==total(key,'gated_counter')['swapped']
    assert b['total']==n==a['total'] and b['loss']==0
    assert sum(b[k]for k in ['absent','wrong_role','attachment','sequence','lexical'])+new==n
    assert b['extra_predictions']==b['predicted']-n+b['absent']
    assert sum(k['gain']-k['loss']for k in d['changes'][key].values())==new-old
assert d['boundary']['gated']==dict(nonempty=12,rows=12,identical=12)
assert c['new']['gated_canonical']['scores']['chain']['all_events']==4
assert c['new']['gated_canonical']['pairs']['reverse']==dict(total=48,both=43)
for k,v,p in [('base',289,131),('gated',1021,320),('neutral',1064,327)]:
    a=q[k]['panels'];w=q[k]['by_index']
    assert len(w)==18 and sum(w)==v==a['all']['correct'] and sum(w[12:])==p==a['reserved_names']['correct']
    assert a['positive']['correct']+a['negative']['correct']==v
it=q['intervention']
assert it['shared']+it['loss']==1021 and it['shared']+it['gain']==1064
assert it['gain']-it['loss']==43
print('Verified',len(pins),'files and event totals, role swaps, name substitution and matched effects')
