"""Offline integrity and aggregate checks, Python 3.10+."""
import hashlib,json
from pathlib import Path
assert __debug__
p=Path(__file__).resolve().parent
m=json.loads((p/'results.json').read_bytes())
for name,h in m['code'].items():
    b=(p/name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==h,name
    if name.endswith('.py'):compile(b,name,'exec')
assert m['updates']==m['raw_token_errors']==0
assert m['tokens']==75920 and m['rows']==sum(v['rows'] for v in m['panels'].values())==1952
assert sum(m['audit']['calls'].values())==1714
for k,v in m['panels'].items():
    assert v['rows']==2*v['pairs']==4*v['quartets']==sum(v['patterns'].values())
    for row in m['metrics'].values():
        a=row[k]
        assert 4*a['all_four']<=2*a['both']<=a['joint']<=min(a['binding'],a['whole'])<=v['rows']
        if 'families' in a:
            assert [sum(u)for u in zip(*a['families'].values())]==[v['rows'],a['binding'],a['joint']]
for k,t in m['transfer'].items():
    assert t['identity']==sum(m['geometry'][i][k]['order_identity']for i in 'BCD')==51
    assert t['correct']==sum(m['geometry'][i][k]['train_center_correct']for i in 'BCD')
assert [m['transfer'][k]['correct']for k in ['routing','prior','context']]==[26,20,25]
s=m['metrics']
assert [s[k+'_usage']['D']['joint']for k in ['873_position','873_interaction','874_full']]==[64,62,128]
assert [s['874_full_'+k]['D']['both']for k in ['usage','mixed','inverse']]==[64,8,0]
assert [s[k+'_usage']['B']['joint']for k in ['874_full','875_ordered','875_same']]==[490,480,512]
assert s['874_full_usage']['C']['binding']==96 and s['874_full_usage']['C']['active']==0
assert s['874_full_usage']['B']['families']['distant']==[64,14,14]
assert m['wrong_selected_ids']['874_full']['distant']=={'14194':50}
print('Verified',len(m['code']),'sources, category counts and role results. No model calls.')
