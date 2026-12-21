"""Check public package integrity and recompute aggregate consistency only."""
from pathlib import Path
import hashlib
import json

base = Path(__file__).resolve().parent
assert __debug__
files = json.loads((base/'hashes.json').read_bytes())
for name, h in files.items():
    assert Path(name).name == name
    b = (base/name).read_bytes()
    assert hashlib.sha256(b).hexdigest() == h
    if name.endswith('.py'):
        compile(b,name,'exec')
s = json.loads((base/'scores.json').read_bytes())['TRANSFER_ROLES']
assert s['cpu']['completed']==20 and s['cpu']['all_gone'] and s['cpu']['neural_updates']==0
for k in ['main','extra']:
    x=s[k]
    assert x['restored']==x['negated']==x['rows']==x['implicit']+x['swap']
    assert x['swap']==x['full'] and sum(x['styles'].values())==x['rows']
counts=s['extra']['natural']
for k in ['initial','expanded','final']:
    assert sum(counts[k].values())==2107
assert sum(counts['generated_by_verb'].values())==counts['final']['exact']
a=s['gave']
assert [i+j for i,j in zip(a['goods'],a['events'])]==a['correct']
assert sum(a['sizes'])==103 and a['correct']==[84,77,65,74]
z=s['identical']
assert z['pairs']==1019 and z['all']['groups']==73 and z['all']['spellings']==72
assert sum(z['general_n'])==6509 and max(z['replay'])<2e-6
for u,v,b in zip(*z['general_acc'],z['general_balanced']):
    assert abs((u+v)*.5-b)<1e-9
for panel in ('all','more'):
    rank,both,balanced,margin,same=z[panel]['group_mean']
    assert rank[0]==.5 and both[0]==0
    for j in [7,8,9]:
        assert abs(rank[2]-rank[j])<1e-8 and abs(margin[2]-margin[j])<1e-6
    assert all(0<=h<=1-a+1.e-8 for h,a in zip(both,same))
print('Transfer roles and word senses verified',len(files),'files covered')
