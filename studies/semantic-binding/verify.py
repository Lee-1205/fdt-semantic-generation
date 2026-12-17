from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=read('scores')
assert s['baseline']==dict(total=768,heads=723,core=723,candidates=0)
for arm,n in [('old',552),('post',552),('context_real_gate',553),('context_zero_gate',553),('raw',546),('accept',550)]:
    assert sum(v[arm]['pass_all']for v in s['web'].values())==n
    for v in s['web'].values():
        f=v[arm]
        assert f['pass_all']==v['old']['pass_all']+f['gains']-f['losses']
for arm,n,m in [('extended',768,768),('future',1032,1280),('repair',1280,1280),('novel',1536,1536)]:
    v=s['paired'][arm]
    assert v['counts']['total']==m and v['counts']['resolved']==n
    assert v['groups']['both_resolved']*2==n
    if n==m:assert v['groups']['both_resolved_same']*2==m
b=s['boundary']
assert b['yes_plain']==b['no_plain']==b['pairs_after']==128 and b['pairs_before']==0
for key,x in zip(['1304_time','1306_time','1309_time','1312_time','1312_ahead','1314_time','1314_ahead'],[1,512,449,511,507,512,512]):
    t=s['temporal'][key]
    assert t['full']==x and t['n']==512
    if x==512:assert t['changed']==t['cycle_ok'] and t['all_four']==128
print('Verified',len(pins),'files and aggregate results')
