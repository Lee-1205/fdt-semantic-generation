"""Check aggregate identities and release integrity. Requires only Python 3.10+."""
from pathlib import Path
import json, hashlib
p=Path(__file__).resolve().parent
s=json.loads((p/'bpe.json').read_bytes())
for k,v in s['code'].items():
    assert hashlib.sha256((p/k).read_bytes()).hexdigest()==v
assert s['encoder']['784']['updates']==392 and s['encoder']['784']['tokens']==898384
assert s['syntax']['checked']==[3314,24928,526]
assert s['syntax']['both1']==[3317,24927,524]
assert s['tasks']['804']['balanced']['dev']==2366
assert s['tasks']['804']['prior']['dev']==2619
assert s['tasks']['813']['paired']['both']==8
assert s['tasks']['810']['isolated']['both']==0
for group in s['tasks'].values():
    for name,z in group.items():
        assert z['majority']+z['minority']==z['known']
        assert z['known']+z['dev_novel']==z['dev']<=3562
        assert 0<=z['strict']<=95 and 0<=z['both']<=z['different']<=111
for k in ('802','804','810','813'):
    assert len(s['states'][k])==16 and s['updates'][k]==4*336
assert s['routes']['802']['semantic']['top']>.99 and s['routes']['804']['balanced']['top']<.013
assert abs(s['loss']['observed']-s['loss']['uniform'])<2e-5
print('PASS: source hashes and aggregate identities. Does not replay training.')
