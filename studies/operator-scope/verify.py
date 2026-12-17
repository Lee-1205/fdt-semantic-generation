from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=read('scores');d=read('diagnosis');g=read('family');trace=read('trace');a=read('ablation')
assert trace['shape']==[1024,192] and trace['links']==14097*24
u,v=trace['trace']
assert u['inverted']==v['output'] and v['inverted']==u['output'] and u['previous']==v['previous']
assert u['role']==v['role'] and u['lexical']==v['lexical'] and u['union']==68
for r in (u,v):
    assert ' '.join(r['values'][i]for i in r['order'])==r['output']
assert d['pair']['old_scope']['same_out']==282 and d['pair']['current_scope']['cross_exact']==285
assert sum(v['permuted_rows']for v in d['permutation'].values())==2308
assert all(v.get('relation_delta',0)==v.get('exchange_delta',0)==0 for v in d['permutation'].values())
for key,n,old,new in [('dev',665,334,334),('transfer',530,254,256),('cross',1176,1168,1170),('fresh',1134,1107,1113),('new',1120,1120,1120),('names',1152,1152,1152),('challenge',1986,1662,1986),('temporal',576,298,298),('scope',1744,859,1728)]:
    first=s[key]['prior']['scores']['total'];mid=s[key]['relation']['scores']['total']
    ref=g[key]['scope']['scores']['total'];last=g[key]['final']['scores']['total']
    assert first['correct']==old and mid['correct']==ref['correct']==old+mid['gain']-mid['loss']
    assert new==last['correct']==ref['correct']+last['gain']-last['loss']
    assert last['strict']==g[key]['exchange']['scores']['total']['swapped']
    assert last['total']==n==first['total'] and last['loss']==mid['loss']==0
    assert sum(last[k]for k in ['absent','wrong_role','attachment','sequence','lexical'])+new==n
    assert last['extra']==last['predicted']-n+last['absent']
assert g['scope']['final']['pairs']['scope']==dict(total=288,both=285)
assert g['scope']['final']['scores']['chain']['all_events']==3
assert a['fixed']['candidates']==13336 and a['fixed']['scores']['first_half_family']['held']==6855
assert a['maps']['held']['family']==6856 and a['maps']['held']['shuffled']==0
print('Verified',len(pins),'files and',len(g),'panels, numerical trace, role and operator controls')
