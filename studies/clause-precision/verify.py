from pathlib import Path
import json,hashlib
here=Path(__file__).resolve().parent
pins=json.loads((here/'hashes.json').read_bytes())
assert __debug__ and all(hashlib.sha256((here/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=json.loads((here/'scores.json').read_bytes())
assert s['fit']['train_docs']==454 and s['fit']['out_of_fold']['true']==111
for n,tp,fp,loss in [('dev',7,7,1),('transfer',8,3,0),('probe',3,7,0)]:
    a=s[n]['after'];b=s[n]['before']
    assert (a['true'],a['false'],b['true']-a['true'])==(tp,fp,loss)
    assert a['verbalized']==b['verbalized'] and s[n]['lost_readable']==0
assert sum(r['after']for r in s['retention'].values())==768
print('Verified',len(pins),'files and retention counts.')
