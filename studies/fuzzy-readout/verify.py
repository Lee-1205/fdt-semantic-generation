import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
assert __debug__
pins=json.loads((root/'hashes.json').read_bytes())
for k,v in pins.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
s=json.loads((root/'results.json').read_bytes())
assert s['train']['used']==48797 and s['train']['n_output']==1662
assert s['evaluation']['all']['n']==28375
for key,row in s['evaluation'].items():
    if key=='donor':continue
    for method,r in row['compared_to'].items():
        assert row['hits']['joint']-row['hits'][method]==r['win']-r['loss']
        assert abs(100*(r['win']-r['loss'])/row['n']-r['delta_pp'])<1e-6
for row in s['direction'].values():
    assert abs((row['right']+.5*row['tie'])/row['n']-row['average'])<1e-6
assert s['direction']['all']['top_both']==s['evaluation']['donor']['exact_direction']==11
a,b=s['demo'].values()
assert a['p']==b['p']and not(set(a['c'])&set(b['c']))
assert a['predictions']['joint']==a['reference']!=b['reference']==b['predictions']['joint']
print('Verified',len(pins),'files and controlled results')
