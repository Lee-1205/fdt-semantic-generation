import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
assert __debug__
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins=json.loads((root/'hashes.json').read_bytes())
for k,v in pins.items():assert sha(root/k)==v
x=json.loads((root/'results.json').read_bytes())
s=x['summary'];t=x['calibration']
assert s['metrics']['seed_normal']==t['metrics']['V901']
assert t['dev_choice']==[1.,.25,.25]
for key in ['count','V901']:
    for what,c in [('web','correct'),('new','novel'),('sc','correct')]:
        d=t['deltas'][key][what]
        a,b=[t['metrics'][v]for v in ['calibrated',key]]
        if what=='sc':a,b=a['sc'],b['sc']
        assert a[c]-b[c]==d['gain']-d['loss']
for key,r in x['context_tests'].items():
    assert r['words']==x['compression']['metrics'][key]['words']
    for name in ['context','centroid','membership']:
        assert abs(r['train_'+name][0]-r['shuffle_'+name][0]-r['paired_'+name][0])<1.e-7
assert x['compression']['error']<1e-6
print('Verified source hashes and aggregate consistency',len(pins))
