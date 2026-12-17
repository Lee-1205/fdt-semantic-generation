import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
assert __debug__
pins=json.loads((root/'hashes.json').read_bytes())
for k,v in pins.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
z=json.loads((root/'results.json').read_bytes())
assert z['tree']['leaves']==sum(z['tree']['stop'].values())==z['detail']['leaves']
assert z['word']['leaves']>=2*z['word']['types']
assert z['word_test']['all']['queries']==z['detail']['triples']['leaf']['n']
assert z['word_test']['covered']['queries']<=z['word_test']['all']['queries']
a=z['boundary']['all']
assert a['isolated']-a['joined']==a['lost']-a['gained']
for i,e in z['events'].items():
    for u in e.values():
        assert u['fixed']-u['lost']==u['total']['both']-u['total']['base']
        for k,v in u['total'].items():assert v==sum(m[k]for m in u['panel'].values())
        if i=='920':assert all(u['total'][k]==u['n'] for k in ['both','invert','reverse','negate'])
print('Verified public sources and aggregate consistency',len(pins))
