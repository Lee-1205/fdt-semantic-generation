import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
assert __debug__
pins=json.loads((root/'hashes.json').read_bytes())
for k,v in pins.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
s=json.loads((root/'results.json').read_bytes())
t=s['train']
assert t['seeds'][0]==t['seeds'][1] and t['updates']==1536 and t['rows']==196608 and sum(t['calls'].values())==1620
assert s['pairs']['cut']['syntax']['both']==171 and s['foldcase']['cut']['syntax']==235
for key in ('reverse','scope','number','thing','day','predicate'):
    assert s['pairs']['cut']['edit_'+key]['both']==256
rows=s['stream']['1051']['scores']
for k,v in s['new'].items():assert v==sum(r.get(k,0)for key,r in rows.items()if not key.startswith('former_'))
n=s['new']
assert n['correct']==n['docs']==420 and n['frame']==n['events']==n['exact']==n['eos']==3128
assert n['fp']==n['fn']==sum(s['new_shifts'].values())==182
assert s['open']=={'yes':120,'no':24}
for key in ('attempt','promise','plan','want','possibility'):
    assert s['status_challenge'][key]['near']==s['status_challenge'][key]['yes']==24
print('Verified',len(pins),'files and controlled results')
