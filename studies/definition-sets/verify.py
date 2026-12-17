import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
assert __debug__
pins=json.loads((root/'hashes.json').read_bytes())
for k,v in pins.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
z=json.loads((root/'results.json').read_bytes())

a=z['controlled']['v937']
assert a['all']['both']==z['isolated']['verified']==1792
assert a['transfer']['direct']==226 and a['transfer']['both']==sum(z['combos'].values())==448
assert all(v['changed']==v['correct_change']>0 and v['expected']==1792 for v in z['isolated']['swap'].values())
assert z['natural']['no_prior']==4600 and z['extended']['no_prior']==0
assert z['graph']['groups']==8023 and z['form']['old']+z['form']['derived']==z['form']['covered']
assert z['gpu']['rows']==2*6*32660*3 and z['gpu']['updates']==2*6*128
assert z['contrast']['score']['all']['n']==8535 and z['contrast']['score']['all']['words']==583
assert abs(z['extended']['score']['all']['metrics']['post'][0]-z['natural']['score']['all']['metrics']['post'][0]-z['form_gain'][0])<1.e-8
print('Verified public sources and aggregate consistency',len(pins))
