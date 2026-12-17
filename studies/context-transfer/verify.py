import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
assert __debug__
pins=json.loads((root/'hashes.json').read_bytes())
for k,v in pins.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
z=json.loads((root/'results.json').read_bytes())

assert z['995']['train']==z['996']['rows']==10193431
assert z['996']['updates']==z['996']['calls']['train']==2489
assert z['1010']['updates']==z['1010']['calls']['train']==3456
assert z['1010']['rows']==2*24*z['1009']['train']
assert z['1009']['held']+z['1009']['train']==z['1009']['eligible']
assert sum(z['1007']['fresh']['normal'][:4])==19
assert z['1008']['augmented']['at_least_one_collision']==348
a=z['1015']
for key,v in a['arms'].items():
    assert v['seen']['applied'][1]+v['held']['applied'][1]+a['excluded']==a['source']
    assert sum(s[0]for s in v['bins'])==v['held']['pure'][0]
    assert sum(s[1]for s in v['bins'])==v['held']['pure'][1]
    assert sum(v[k]['no_candidate']for k in ('seen','held'))==a['missing']
    if key in ('graph','joint'):
        assert z['1011'][key]['held']==v['held']['pure']
        assert v['fresh'][0]==z['1011'][key]['fresh_guided']['normal']
print('Verified',len(pins),'files, coverage, split totals and output controls')
