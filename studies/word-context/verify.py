"""Offline aggregate and integrity checks. Does not invoke the model."""
import hashlib,json
from pathlib import Path
assert __debug__
p=Path(__file__).resolve().parent
m=json.loads((p/'results.json').read_bytes())
assert len(m['code'])==12
for name,h in m['code'].items():
    b=(p/name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==h,name
    if name.endswith('.py'):compile(b,name,'exec')
s=m['summary']
assert m['counts']['web']==1118 and m['counts']['new']==129
assert m['counts']['cold']+m['counts']['warm']==129
assert sum(m['trained_per_pair'])==m['pairs']==47
for k,v in m['plans'].items():
    assert v['updates']==sum(u['updates']for u in v['arms'].values())==2040
    assert v['base_updates']==0 and v['rows']==4*10*2436
    assert sum(v['calls'].values())==2264
    for arm in v['arms']:
        for n in [255,510]:
            a=m['checkpoints'][arm+'_'+str(n)]
            assert a['steps']==n and a['rows']==2436*(n//51)
            assert a['answers']==9204*(n//51)
            assert max(a['max_gaps'].values())<1e-4
        z=m['changes'][arm]
        assert s[arm+'_510_kp']['web']+z['fix']-z['harm']==s[arm+'_510']['web']
for key,x in s.items():
    assert x['new']==x['cold']+x['warm']
    assert x['known']+x['new']+x['unseen_verb']==x['web']
    assert 2*x['pairs']<=x['correct_in_pairs']<=94
    for k,n in m['counts'].items():assert 0<=x[k]<=n
for diff,c in m['contrasts'].items():
    left,right=diff.split('__')
    for k,v in c.items():
        assert s[left][k]-s[right][k]==v['gain']-v['loss']
assert m['changes']['frequency']['nonzero']==302 and m['changes']['diffuse']['nonzero']==1118
assert [s[k]['new']for k in ['diffuse_255','diffuse_510','backoff']]==[31,22,29]
assert [s[k]['pairs']for k in ['diffuse_510','diffuse_aux_510','backoff']]==[2,4,0]
assert round(m['geometry']['diffuse']['word']['auc'],4)==.4981
print('Verified',len(m['code']),'sources,',len(m['checkpoints']),'snapshot summaries and all aggregate comparisons.')
