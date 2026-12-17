import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
assert __debug__
pins=json.loads((root/'hashes.json').read_bytes())
for k,v in pins.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
z=json.loads((root/'results.json').read_bytes())
a=z['979']
assert sum(a[k] for k in ['retained','future','holdout_overlap','length','no_author','duplicate','excluded'])==a['received']
assert z['982']['all']['used']==z['985']['ctrl']['used']==z['988']['matched']
assert sum(v['n'] for v in z['support'].values())==28187
assert z['984']['corpus']['all']==z['987']['corpus']['all']==z['990']['corpus']['all']
assert z['974']['VV_switch']['local']['both']==7
for panel,v in z['984T'].items():
    for name in ('local','raw','all'):
        assert v[name]==z['987T'][panel][name]==z['990T'][panel][name]
        assert sum(v[name]['errors'].values())==v[name]['n']*2
assert z['check']['all_owners']==20 and z['check']['updates']==0
assert z['check']['support_max_abs']<2e-7
for i in range(1,10):
    for j in range(1,10):
        p=[i/11,(11-i)/22,(11-i)/22]
        q=[j/11,(11-j)/33,2*(11-j)/33]
        scale=(p[1]+p[2])/(q[1]+q[2])
        r=[p[0],q[1]*scale,q[2]*scale]
        assert abs(sum(r)-1)<1.e-12 and r[0]==p[0]
print('Verified',len(pins),'files, sample counts, controls and mass accounting')
