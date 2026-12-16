"""Check this source package and its aggregate tables without a GPU or private data."""
import json,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
d=json.loads((p/'results.json').read_bytes())
if not __debug__:raise RuntimeError("Run without -O")
assert len(d['code'])==14
for name,sha in d['code'].items():
    b=(p/name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==sha
    if name.endswith('.py'):compile(b,name,'exec')
assert d['updates']==504 and d['rows']==34440
r=d['controlled']
for arm in r:
    assert sum(x['n']for x in r[arm].values())==d['original']==1896
    for k,x in r[arm].items():
        assert 0<=x['sentence']<=x['n'] and 0<=x['word']<=x['sites']
        assert 0<=x['causal_flip']<=x['word']
        if k=='distractor':assert x['word']==x['agree']+x['conflict']
assert [(r[k]['frame']['word'],r[k]['distractor']['conflict'])for k in ['factor','uniform','first','last']]==[(94,0),(49,24),(84,42),(84,0)]
assert r['factor']['frame']['donor_both']==92 and r['factor']['distractor']['bind_curtain_order']==96
m=d['natural']
assert [(m[k]['correct'],m[k]['novel'],m[k]['both'])for k in ['factor','uniform','backoff']]==[(604,27,1),(598,25,2),(739,31,0)]
for k in ['uniform','backoff']:
    for u,v in [('correct','web'),('novel','novel')]:
        b=m['factor']['paired_delta'][k][v]
        assert b['gain']-b['loss']==m['factor'][u]-m[k][u]
print("Verified 14 source files, score tables, intervention counts and paired differences.")
