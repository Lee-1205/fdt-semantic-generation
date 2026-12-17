import json,hashlib,itertools
from pathlib import Path
root=Path(__file__).resolve().parent
assert __debug__
pins=json.loads((root/'hashes.json').read_bytes())
for k,v in pins.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
z=json.loads((root/'results.json').read_bytes())
assert z['946c']['contrast']['all']['words']==583
assert z['948']['all']['n']==8535
assert z['947b']['partitioned']==6115
assert z['957']['analysis']['scoped']['span_count']==z['957']['analysis']['random']['span_count']==384
assert z['957']['analysis']['scoped']['records']['no_prior']['strict_two']==z['960']['switch']['p0']['both']==2
for panel in ('repeat','switch'):
    assert z['960'][panel]['p100']['repeated_winner']==0
    assert z['963'][panel]['raw']==z['960'][panel]['p0']
# Exact integer check. Twice the centered logit of paired uses is a-b or b-a.
vectors=list(itertools.product(range(-2,3),repeat=3))
for a,b in itertools.product(vectors,repeat=2):
    u=[x-y for x,y in zip(a,b)]
    v=[y-x for x,y in zip(a,b)]
    if u.count(max(u))==v.count(max(v))==1:
        assert u.index(max(u))!=v.index(max(v))
print('Verified public sources, aggregates and paired logit check', len(pins),len(vectors)**2)
