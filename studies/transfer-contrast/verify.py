"""Offline checks of the archived aggregates and published scripts."""
from pathlib import Path
import json,hashlib
assert __debug__
root=Path(__file__).resolve().parent
m=json.loads((root/'results.json').read_bytes())
assert len(m['code'])==17
for name,h in m['code'].items():
    assert Path(name).name==name
    b=(root/name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==h,name
    if name.endswith('.py'):compile(b,name,'exec')
assert sum(m['steps'].values())==m['updates']==1008
assert all(x==252 for x in m['steps'].values())
assert len(m['states'])==12 and m['gap']<9e-6
x=m['metrics']
assert all((x[k]['total'],x[k]['new'],x[k]['pairs'])==(1118,142,47) for k in m['steps'])
assert [(x[k]['correct'],x[k]['novel'],x[k]['both'])for k in ('backoff','basic','paired','uniform_basic','uniform_paired')]==[(739,31,0),(573,23,2),(529,21,2),(555,19,4),(543,27,2)]
assert x['paired']['stimuli']['far']==0 and m['separation']['packet']['smaller']==16
delta=m['paired_changes']['paired__basic']['web']
assert delta['gain']-delta['loss']==529-573
assert abs(delta['pp']-(529-573)/1118*100)<1e-8
d=m['decoder']
r=d['results']
assert sum(d['calls'].values())==8596
assert sum(row['tokens']for row in m['splits'].values())==r['web_base']['tokens']==61223
assert sum(row['sentences']for row in m['splits'].values())==3341
for key,row in r.items():
    base=r[key.split('_')[0]+'_base']['errors']
    assert row['errors']==base-row['fixed']+row['added']
    if key.startswith('web_'):
        assert row['errors']==sum(u[key[4:]]for u in d['split_errors'].values())
assert [r[key]['errors']for key in ('web_base','web_correct','web_rotated','web_mix','long_base','long_correct','long_scoped')]==[10,2,12,88,192,192,0]
assert [(d['swap']['swap_word_'+k]['donor_token'],d['swap']['swap_word_'+k]['donor_category'])for k in ['prior','context','both']]==[(0,8),(64,10),(64,15)]
print("Verified 17 scripts, four fitted classifiers, aggregate scores and memory interventions.")
