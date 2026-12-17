from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=read('scores')
def total(k):return sum(row[k]for row in s['web'].values())
assert total('total')==1195 and total('with_adj')==197
no=total('core')-total('core_with')
assert no==477 and no+total('strict_better')-total('strict_worse')==total('strict_accepted')==542
assert total('strict_accepted')+total('out_joint')-total('out_base')==552
assert total('host_joint')==total('host_base')+total('host_gain_joint')-total('host_loss_joint')==124
for row in s['semantic'].values():
    for key,v in row.items():
        if key=='n':continue
        assert 0<=v['hit']==row['coverage']['hit']+v['gain']-v['loss']<=row['n']
for key,n in [('1273_fresh',952),('1275_joint',1280),('1280_after',1744)]:
    t=s['synthetic'][key]
    assert sum(v['n']for v in t['sets'].values())==n and not t['unexpected']
    for v in t['sets'].values():
        assert v['n']==v['heads']==v['tail']==v['core']==v['full']==v['reversal']
        assert v['changed']==v['transfer']
assert s['synthetic']['1280_after']['tests']['repeat_match']==20
print('Verified',len(pins),'files and aggregate results')
