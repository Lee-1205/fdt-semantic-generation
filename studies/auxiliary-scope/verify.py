from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=read('scores')
def total(ver,k):return sum(x[ver]['metrics'][k]for x in s['web'].values())
assert total('1320','old_same')==552 and total('1320','old_norm')==572
assert total('1336','final_same')==total('1336','expanded_norm')==588
assert sum(x['1336']['summary']['all']for x in s['web'].values())==1195
for k,t in zip(['late','early','joint','local'],[59,61,70,68]):
    p=s['pairs'][k]['summary']
    assert p['strict']==t and p['n']==121
f=s['authored']['1339_fresh']
assert f['group']['long']['ok']==f['pair']['same_in_context']==512
assert f['pair']['reverse']==128 and f['pair']['switch']==32
c=s['intervention']
assert c['actor_match']==1068 and c['quantity_match']==340 and c['erased_empty']==1408
assert s['anchors']['active']==1024
print('Verified',len(pins),'files and aggregate results')
