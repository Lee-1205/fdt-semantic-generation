from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=read('scores')
assert s['training']['updates']==3864 and s['training']['rows']==246744
assert sum(s['training']['calls'].values())==4320
arms=['base','partial','null','routed']
assert [s['web'][k]['total']['final_same']for k in arms]==[588,573,574,588]
for k in arms:
    a=s['web'][k]['total']
    assert a['all']==1195==sum(a[x]for x in ['miss','bound','order','word','adjunct','final_same'])
assert s['routing']['wins']-s['routing']['losses']==15
assert s['geometry']['usage']['residual']['active']==1024
assert s['geometry']['families']['residual'][0]['n']==104979
assert s['direction']['post_both'][0]['n']==8535
print('Verified',len(pins),'files and aggregate results')
